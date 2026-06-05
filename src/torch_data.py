"""Pipeline de dados do PathMNIST 224x224 com torchvision.transforms (Etapa 2).

Cobre os requisitos da Etapa 2:
  - Pré-processamento com torchvision.transforms: conversão de canais (RGB),
    ToTensor e normalização com as estatísticas da ImageNet (mean/std) — o
    mesmo pré-processamento esperado pelos backbones pré-treinados da Etapa 3.
  - DataLoaders com batch_size, num_workers e shuffle justificados para o
    hardware (RTX 4070 8 GB de VRAM, 16 GB de RAM, Windows).

Memória (IMPORTANTE): o `pathmnist_224.npz` do medmnist é COMPRIMIDO
(ZIP_DEFLATED). Por isso `mmap_mode='r'` do medmnist NÃO funciona de fato — o
NumPy precisa descomprimir o array inteiro para a RAM (o treino ocupa ~13,5 GB),
o que é inviável em 16 GB de RAM. Solução: `prepare_native_mmap()` extrai cada
split para um `.npy` avulso (sem compressão) UMA vez; esses `.npy` podem ser
memory-mapped DE VERDADE (`np.load(mmap_mode='r')` -> np.memmap), mantendo a RAM
baixa (lê uma imagem por vez do disco). É esse o caminho recomendado p/ Etapa 3.

Fallbacks automáticos (em ordem de preferência quando prefer_native=True):
  1) `.npy` extraídos (memmap real, RAM baixa)  -> melhor
  2) `pathmnist_224.npz` nativo (carrega ~13,5 GB na RAM)  -> funciona, mas pesado
  3) 28x28 redimensionado p/ 224 (Resize)  -> sempre disponível, p/ desenvolvimento
"""

import os
import shutil
import time
import zipfile

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from .data import DATA_ROOT, NUM_CLASSES

# Estatísticas da ImageNet (padrão dos modelos pré-treinados do torchvision).
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def _to_rgb(img):
    """Garante 3 canais (RGB). Função de módulo (não-lambda) para ser
    'picklável' pelos workers do DataLoader no Windows (start method 'spawn')."""
    return img.convert("RGB")


def has_native_224(root=DATA_ROOT):
    """True se o arquivo nativo 224x224 (npz comprimido) já foi baixado."""
    return os.path.exists(os.path.join(root, "pathmnist_224.npz"))


def _mmap_paths(root=DATA_ROOT):
    """Caminhos dos .npy avulsos (extraídos) por split: (imagens, rótulos)."""
    return {s: (os.path.join(root, f"pathmnist_224_{s}_images.npy"),
                os.path.join(root, f"pathmnist_224_{s}_labels.npy"))
            for s in ("train", "val", "test")}


def has_mmap_224(root=DATA_ROOT):
    """True se os .npy avulsos (memory-mapeáveis) já foram extraídos."""
    return all(os.path.exists(p)
               for pair in _mmap_paths(root).values() for p in pair)


def prepare_native_mmap(root=DATA_ROOT, verbose=True):
    """Extrai os membros do `pathmnist_224.npz` (comprimido) para `.npy` avulsos.

    Os `.npy` resultantes NÃO têm compressão e podem ser memory-mapped de
    verdade (RAM baixa). A extração é por streaming (descomprime em blocos),
    então o pico de RAM é de poucas dezenas de MB — não os 13,5 GB do array.
    Idempotente: pula o que já existe. Requer ~16 GB de disco a mais.
    """
    npz = os.path.join(root, "pathmnist_224.npz")
    if not os.path.exists(npz):
        raise FileNotFoundError(f"{npz} não encontrado (baixe o 224 primeiro).")
    paths = _mmap_paths(root)
    with zipfile.ZipFile(npz) as z:
        for split, (img_out, lab_out) in paths.items():
            for member, out in ((f"{split}_images.npy", img_out),
                                (f"{split}_labels.npy", lab_out)):
                if os.path.exists(out):
                    continue
                tmp = out + ".tmp"
                t0 = time.time()
                with z.open(member) as src, open(tmp, "wb") as dst:
                    shutil.copyfileobj(src, dst, length=64 * 1024 * 1024)
                os.replace(tmp, out)              # atômico só ao concluir
                if verbose:
                    gb = os.path.getsize(out) / 1e9
                    print(f"  {member:20s} -> {os.path.basename(out)} "
                          f"({gb:.2f} GB, {time.time() - t0:.1f}s)")
    return paths


class PathMNIST224Mmap(Dataset):
    """PathMNIST 224 lendo imagens via memmap (.npy avulso) — RAM baixa.

    `self.imgs` é um np.memmap (fica no disco); cada `__getitem__` copia apenas
    UMA imagem para a RAM. Os rótulos são pequenos e ficam em memória.
    Compatível com o medmnist: retorna (img_transformada, rótulo_shape_(1,)).
    """

    def __init__(self, split, transform=None, root=DATA_ROOT):
        img_path, lab_path = _mmap_paths(root)[split]
        self.imgs = np.load(img_path, mmap_mode="r")     # np.memmap (disco)
        self.labels = np.load(lab_path)                   # pequeno, em RAM
        self.transform = transform

    def __len__(self):
        return self.imgs.shape[0]

    def __getitem__(self, idx):
        img = Image.fromarray(np.asarray(self.imgs[idx]))  # copia 1 imagem
        if self.transform is not None:
            img = self.transform(img)
        return img, np.asarray(self.labels[idx]).astype(np.int64)


def build_transforms(train=False, augment=False, source_size=224,
                     normalize=True, strong=False):
    """Cria o pipeline de transforms.

    Parâmetros
    ----------
    train : se True e augment=True, aplica augmentation no treino.
    augment : liga/desliga a augmentation.
    source_size : tamanho nativo das imagens de origem (224 = nativo;
        28 = fallback, exige Resize para 224).
    normalize : se True, aplica a normalização ImageNet; se False, mantém os
        pixels em [0,1].
    strong : se True (Etapa 5), usa augmentation **forte** mas com critério
        histológico — flips H+V e rotações são seguros (H&E é invariante a
        rotação/espelhamento); o color jitter é **leve** porque a cor H&E
        (rosa/roxo) é informativa; um RandomResizedCrop dá invariância de escala.
    """
    ops = [transforms.Lambda(_to_rgb)]                        # garante 3 canais
    if source_size != 224:
        ops.append(transforms.Resize(224))                    # fallback 28 -> 224
    if train and augment:
        if strong:
            ops += [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomApply(
                    [transforms.RandomRotation(20, fill=255)], p=0.3),
                transforms.ColorJitter(brightness=0.1, contrast=0.1,
                                       saturation=0.1, hue=0.02),
                transforms.RandomResizedCrop(224, scale=(0.8, 1.0),
                                             ratio=(0.9, 1.1), antialias=True),
            ]
        else:
            ops.append(transforms.RandomHorizontalFlip(p=0.5))
    ops.append(transforms.ToTensor())                         # [0,1], CxHxW
    if normalize:
        ops.append(transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD))
    return transforms.Compose(ops)


def build_dataset(split, train=False, augment=False, root=DATA_ROOT,
                  prefer_native=True, normalize=True, strong=False):
    """Cria um Dataset do PathMNIST com o pré-processamento aplicado.

    `strong=True` ativa a augmentation forte da Etapa 5 (ver build_transforms).

    Ordem de preferência (quando prefer_native=True):
      1) `.npy` extraídos -> memmap real, RAM baixa (recomendado p/ Etapa 3);
      2) `pathmnist_224.npz` nativo -> carrega ~13,5 GB na RAM (pesado);
      3) 28x28 + Resize(224) -> fallback de desenvolvimento.
    """
    # 1) Caminho preferido: .npy avulsos memory-mapeáveis (RAM baixa).
    if prefer_native and has_mmap_224(root):
        tf = build_transforms(train=train, augment=augment, source_size=224,
                              normalize=normalize, strong=strong)
        ds = PathMNIST224Mmap(split, transform=tf, root=root)
        ds._using_native_224 = True
        ds._using_mmap = True
        return ds

    # 2) e 3) via medmnist: 224 nativo (npz, RAM alta) ou 28->224 (fallback).
    from medmnist import PathMNIST

    use_native = prefer_native and has_native_224(root)
    source_size = 224 if use_native else 28
    tf = build_transforms(train=train, augment=augment, source_size=source_size,
                          normalize=normalize, strong=strong)
    # Para o 224 nativo (arquivo já presente), download=False evita re-verificar
    # o MD5 do arquivo de ~12,6 GB a cada criação de dataset (lento). Para o
    # fallback 28 (pequeno), manter download=True é barato e seguro.
    kwargs = dict(split=split, size=source_size, root=root, transform=tf,
                  download=not use_native)
    if use_native:
        kwargs["mmap_mode"] = "r"          # (npz comprimido: nao economiza RAM)
    ds = PathMNIST(**kwargs)
    ds._using_native_224 = use_native      # rótulo informativo
    ds._using_mmap = False
    return ds


def build_dataloaders(batch_size=64, num_workers=2, augment_train=False,
                      root=DATA_ROOT, prefer_native=True, pin_memory=None,
                      normalize=True):
    """Cria os DataLoaders de treino/validação/teste.

    Escolhas e justificativas (RTX 4070 8 GB / 16 GB RAM / Windows):
      - batch_size=64: bom equilíbrio para treinar backbones 224 (ResNet50 etc.)
        dentro de 8 GB de VRAM na Etapa 3; pode subir para imagens menores.
      - shuffle=True só no treino (quebra correlação entre amostras); False em
        validação/teste para avaliação determinística.
      - num_workers: paraleliza a leitura/transform em CPU enquanto a GPU treina.
        No Windows o multiprocessing usa 'spawn'; em notebooks às vezes é mais
        estável usar num_workers=0. Em scripts, 2-4 costuma ser bom.
      - pin_memory=True com GPU: acelera a cópia Host->Device.
    """
    if pin_memory is None:
        pin_memory = torch.cuda.is_available()

    train_ds = build_dataset("train", train=True, augment=augment_train,
                             root=root, prefer_native=prefer_native,
                             normalize=normalize)
    val_ds = build_dataset("val", root=root, prefer_native=prefer_native,
                           normalize=normalize)
    test_ds = build_dataset("test", root=root, prefer_native=prefer_native,
                            normalize=normalize)

    common = dict(batch_size=batch_size, num_workers=num_workers,
                  pin_memory=pin_memory, persistent_workers=num_workers > 0)
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=True, **common)
    val_loader = DataLoader(val_ds, shuffle=False, **common)
    test_loader = DataLoader(test_ds, shuffle=False, **common)
    return train_loader, val_loader, test_loader


def denormalize(img_tensor):
    """Desfaz a normalização ImageNet para visualizar a imagem (volta a [0,1])."""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (img_tensor.cpu() * std + mean).clamp(0, 1)


def measure_throughput(loader, n_batches=20):
    """Mede a vazão do DataLoader (imagens/s) para justificar num_workers."""
    t0 = time.time()
    seen = 0
    for i, (xb, _) in enumerate(loader):
        seen += xb.shape[0]
        if i + 1 >= n_batches:
            break
    dt = time.time() - t0
    return seen / dt if dt > 0 else float("nan"), seen, dt
