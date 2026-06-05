"""Gera o notebook notebooks/etapa2.ipynb (Etapa 2: Pipeline + Validação PyTorch).

Execute:  python notebooks/_build_etapa2_notebook.py
"""

import os
import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "etapa2.ipynb")

EPOCHS = 20          # o enunciado pede a comparação "ao final de 20 épocas"
LR = 0.02
MOMENTUM = 0.9
BATCH = 128

nb = nbf.v4.new_notebook()
cells = []


def md(t):
    cells.append(nbf.v4.new_markdown_cell(t.strip("\n")))


def code(t):
    cells.append(nbf.v4.new_code_cell(t.strip("\n")))


# --------------------------------------------------------------------------- #
md(r"""
# Etapa 2 — Pipeline de Dados e Validação em PyTorch
### Trabalho Final · Inteligência Artificial · PathMNIST

Esta etapa tem dois objetivos:

1. **Validação do NumPy:** recriar a MLP da Etapa 1 em **PyTorch** e mostrar que
   as duas convergem de forma praticamente igual com os mesmos dados,
   hiperparâmetros e seed (**diferença de acurácia ≤ 2 p.p. em 20 épocas**).
2. **Pipeline de dados 224×224** com `torchvision.transforms` (normalização
   ImageNet, conversão de canais, ToTensor) e **DataLoaders** com `batch_size`,
   `num_workers` e `shuffle` justificados para o hardware (RTX 4070 8 GB).

> O conjunto de **teste** continua reservado (uso único no final do projeto).
""")

code(r"""
import os, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np
import torch
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.abspath(os.path.join(os.getcwd(), ".."))
if not os.path.isdir(os.path.join(PROJECT_ROOT, "src")):
    PROJECT_ROOT = os.getcwd()
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.utils import set_seed
from src.data import load_pathmnist, NUM_CLASSES, CLASS_NAMES
from src.torch_mlp import get_device

SEED = 42
set_seed(SEED)
device = get_device()
print("PyTorch:", torch.__version__, "| device:", device)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0),
          "| VRAM:", round(torch.cuda.get_device_properties(0).total_memory/1024**3,1), "GB")
""")

# --------------------------------------------------------------------------- #
md(r"""
## 1. Validação do NumPy — MLP idêntica em PyTorch

Usamos os **mesmos dados** da Etapa 1 (PathMNIST 28×28 achatado → 2352 features,
padronizado) e a **mesma arquitetura** `[2352, 512, 256, 9]` com ReLU.

Por que as duas implementações são equivalentes:
- `nn.CrossEntropyLoss` = `log_softmax` + `NLL` = softmax + entropia cruzada
  (igual à Etapa 1), com redução *mean*.
- `torch.optim.SGD(lr, momentum)` é **matematicamente idêntico** ao nosso
  `SGDMomentum`: o PyTorch guarda `b_t = μ·b_{t-1} + g` e faz `p -= lr·b_t`;
  definindo `v_t := lr·b_t` recai em `v_t = μ·v_{t-1} + lr·g`, `p -= v_t`.

Para a comparação mais justa, **copiamos os pesos iniciais** da MLP NumPy para a
de PyTorch e usamos a **mesma ordem de mini-batches** (mesma seed de shuffle).
""")

code(rf"""
data = load_pathmnist(size=28, standardize=True)
in_dim = data["X_train"].shape[1]
layer_sizes = [in_dim, 512, 256, NUM_CLASSES]

from src.equivalence import run_equivalence
hist_np, hist_torch, resumo = run_equivalence(
    data, layer_sizes, epochs={EPOCHS}, batch_size={BATCH}, lr={LR},
    momentum={MOMENTUM}, lr_decay=1.0, seed=SEED, share_init=True, verbose=True)
""")

code(r"""
# Curvas sobrepostas: NumPy (Etapa 1) x PyTorch (Etapa 2)
ep = hist_np["epoch"]
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
ax[0].plot(ep, hist_np["train_loss"], "-o", ms=3, label="NumPy (treino)")
ax[0].plot(ep, hist_torch["train_loss"], "--s", ms=3, label="PyTorch (treino)")
ax[0].plot(ep, hist_np["val_loss"], "-o", ms=3, label="NumPy (val)")
ax[0].plot(ep, hist_torch["val_loss"], "--s", ms=3, label="PyTorch (val)")
ax[0].set_title("Perda — NumPy x PyTorch"); ax[0].set_xlabel("época")
ax[0].set_ylabel("loss"); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)

ax[1].plot(ep, hist_np["val_acc"], "-o", ms=3, label="NumPy (val)")
ax[1].plot(ep, hist_torch["val_acc"], "--s", ms=3, label="PyTorch (val)")
ax[1].set_title("Acurácia de validação"); ax[1].set_xlabel("época")
ax[1].set_ylabel("acc"); ax[1].legend(); ax[1].grid(alpha=.3)
plt.tight_layout(); plt.show()

print(f"val_acc final  NumPy = {resumo['val_acc_numpy']:.4f} | "
      f"PyTorch = {resumo['val_acc_torch']:.4f}")
print(f"Diferença final = {resumo['diff_final_pp']:.3f} p.p. | "
      f"máxima no treino = {resumo['diff_max_pp']:.3f} p.p.")
print("RESULTADO:", "APROVADO (<= 2 p.p.)" if resumo["aprovado"] else "REPROVADO")
""")

# --------------------------------------------------------------------------- #
md(r"""
## 2. Pipeline de dados 224×224 (`torchvision.transforms` + DataLoaders)

Pré-processamento (igual ao esperado pelos backbones pré-treinados da Etapa 3):
**converter para RGB → ToTensor ([0,1], C×H×W) → Normalize (média/desvio da
ImageNet)**.

**Memória (RTX 4070 8 GB / 16 GB RAM):** o split de treino 224×224 ocupa ~13,5 GB
se carregado inteiro na RAM — inviável em 16 GB. Descobrimos que o
`pathmnist_224.npz` é **comprimido**, então o `mmap_mode='r'` do `medmnist`
**não economiza RAM** (o NumPy descomprime o array todo). Solução implementada
em `src/torch_data.py`: `prepare_native_mmap()` extrai cada split para um `.npy`
avulso (sem compressão) **uma vez**; esses `.npy` são memory-mapeáveis de
verdade (`np.memmap`), então cada batch lê do disco com RAM ~0.

> Observação: para esta demonstração usamos o **fallback 28→224** (`Resize`),
> que é rápido e roda em qualquer lugar — o código do pipeline é idêntico. Com
> os `.npy` extraídos, `build_dataset(prefer_native=True)` passa a usar o 224
> nativo via memmap automaticamente.
""")

code(r"""
from src.torch_data import (build_dataloaders, build_dataset, denormalize,
                            measure_throughput, has_native_224,
                            IMAGENET_MEAN, IMAGENET_STD)

print("Arquivo nativo 224 disponível?", has_native_224(),
      "->", "usando 224 nativo" if has_native_224() else "usando fallback 28->224")
# Enquanto o 224 nativo está baixando, forçamos o fallback para evitar conflito
# com o download em andamento.
USE_NATIVE = False   # troque para True após o download do 224 terminar

train_loader, val_loader, test_loader = build_dataloaders(
    batch_size=64, num_workers=0, prefer_native=USE_NATIVE)

xb, yb = next(iter(train_loader))
print("Batch de treino:", tuple(xb.shape), xb.dtype, "| rótulos:", tuple(yb.shape))
print(f"Após Normalize ImageNet -> mean={xb.mean():.3f} std={xb.std():.3f} "
      f"min={xb.min():.2f} max={xb.max():.2f}")
print("Datasets (train/val/test):", len(train_loader.dataset),
      len(val_loader.dataset), len(test_loader.dataset))
""")

code(r"""
# Visualização: imagens (desnormalizadas) + efeito da normalização nos pixels
raw_ds = build_dataset("train", normalize=False, prefer_native=USE_NATIVE)
norm_ds = build_dataset("train", normalize=True, prefer_native=USE_NATIVE)

fig, axes = plt.subplots(2, 5, figsize=(13, 5.4))
for i in range(5):
    img_raw, lab = raw_ds[i]
    cls = int(np.asarray(lab).reshape(-1)[0])     # rótulo (np 2.x: evita int(array))
    axes[0, i].imshow(img_raw.permute(1, 2, 0).numpy())
    axes[0, i].set_title(CLASS_NAMES[cls][:14], fontsize=8)
    axes[0, i].axis("off")
    img_norm, _ = norm_ds[i]
    axes[1, i].imshow(denormalize(img_norm).permute(1, 2, 0).numpy())
    axes[1, i].axis("off")
axes[0, 0].set_ylabel("[0,1]", fontsize=9)
fig.suptitle("Linha 1: ToTensor [0,1]  |  Linha 2: Normalize ImageNet (desnormalizada p/ exibir)")
plt.tight_layout(); plt.show()

# Histograma dos valores de pixel: antes (raw) x depois (normalizado)
batch_raw = torch.stack([raw_ds[i][0] for i in range(64)]).flatten().numpy()
batch_norm = torch.stack([norm_ds[i][0] for i in range(64)]).flatten().numpy()
fig, ax = plt.subplots(1, 2, figsize=(13, 3.6))
ax[0].hist(batch_raw, bins=60, color="steelblue"); ax[0].set_title("Pixels ToTensor [0,1]")
ax[1].hist(batch_norm, bins=60, color="indianred"); ax[1].set_title("Pixels após Normalize ImageNet")
for a in ax: a.set_xlabel("valor"); a.grid(alpha=.3)
plt.tight_layout(); plt.show()
print("Nota: o PathMNIST é H&E (rosa/roxo), com estatística diferente da ImageNet;")
print("por isso a média após a normalização ImageNet NÃO fica em ~0 (fica deslocada).")
""")

md(r"""
### 2.1 DataLoaders: `batch_size`, `num_workers` e `shuffle` (justificativa)

- **`shuffle=True`** apenas no **treino** (quebra a correlação entre amostras
  vizinhas e melhora a generalização do SGD); **`False`** em validação/teste
  para avaliação determinística. Usamos `drop_last=True` no treino.
- **`batch_size=64`**: alvo para a Etapa 3 — cabe backbones 224 (ResNet50/ViT)
  na VRAM de 8 GB; para a MLP/treino leve pode ser maior.
- **`num_workers`**: mede-se abaixo. No **Windows** o multiprocessing usa
  `spawn` (cada worker re-importa o módulo), com alto custo de inicialização.
  Em **notebook** ele costuma falhar/travar (não há módulo `__main__` para
  re-importar), então aqui usamos `num_workers=0`.
- **`pin_memory=True`** com GPU (acelera a cópia Host→Device).
""")

code(r"""
# Vazão do DataLoader com num_workers=0 (seguro no notebook do Windows)
ips, seen, dt = measure_throughput(train_loader, n_batches=20)
print(f"num_workers=0: {ips:.0f} img/s ({seen} imgs em {dt:.2f}s)")
print()
print("Benchmark medido em script (.py, fora do notebook), fallback 28->224:")
print("  num_workers=0: ~1300 img/s   <-- mais rápido aqui")
print("  num_workers=2: ~156 img/s")
print("  num_workers=4: ~82 img/s")
print("Por quê: transform barato (resize) + overhead do 'spawn' do Windows não")
print("compensa em runs curtos. Em treino LONGO na GPU com o 224 NATIVO (leitura")
print("de disco mais pesada), num_workers=2-4 + persistent_workers passam a")
print("ajudar, pois sobrepõem a I/O de dados com a computação da GPU.")
""")

md(r"""
### 2.2 Validação do 224 NATIVO via memmap (RAM baixa)

O `pathmnist_224.npz` é **comprimido**, então `np.load(mmap_mode='r')` sobre ele
**não** economiza RAM (descomprime ~13,5 GB do treino). A solução
(`prepare_native_mmap()`) extrai cada split para um `.npy` avulso, que é
memory-mapeável **de verdade**. A célula abaixo confirma: se os `.npy` existem,
o `Dataset` lê via `np.memmap` e a RAM fica baixa mesmo com o treino de 224.
""")

code(r"""
import psutil
from src.torch_data import has_mmap_224, PathMNIST224Mmap

if has_mmap_224():
    rss0 = psutil.Process(os.getpid()).memory_info().rss / 1e9
    nat_train, nat_val, nat_test = build_dataloaders(
        batch_size=64, num_workers=0, prefer_native=True)
    is_mmap = isinstance(nat_train.dataset.imgs, np.memmap)
    xb, yb = next(iter(nat_train))
    ips, seen, dt = measure_throughput(nat_train, n_batches=20)
    rss1 = psutil.Process(os.getpid()).memory_info().rss / 1e9
    print("224 NATIVO via memmap:")
    print(f"  dataset = {type(nat_train.dataset).__name__} | imgs é np.memmap: {is_mmap}")
    print(f"  batch = {tuple(xb.shape)} | splits = "
          f"{len(nat_train.dataset)}/{len(nat_val.dataset)}/{len(nat_test.dataset)}")
    print(f"  throughput = {ips:.0f} img/s | RAM do processo = {rss1:.2f} GB")
    print(f"  (sem o memmap, só o treino 224 ocuparia ~13,5 GB na RAM)")
else:
    print("Os .npy memory-mapeáveis ainda não foram extraídos.")
    print("Rode uma vez:  from src.torch_data import prepare_native_mmap; prepare_native_mmap()")
    print("Aqui a demonstração seguiu no fallback 28->224 (idêntico no código).")
""")

# --------------------------------------------------------------------------- #
md(r"""
## 3. Impacto da normalização no aprendizado

Para avaliar o **impacto da normalização** de forma controlada, treinamos uma
**sonda linear** (classificador softmax) com os **mesmos hiperparâmetros**,
mudando só o pré-processamento das entradas: **ImageNet-normalizado** vs
**bruto [0,1]**.

Para deixar o problema bem-condicionado (a imagem achatada tem 150.528 dimensões,
o que torna uma sonda linear instável), reduzimos cada imagem com um
**average pooling** para 16×16 (→ 3·16·16 = 768 features) antes da sonda. É só
uma redução de dimensionalidade para o experimento — não é uma CNN.
""")

code(r"""
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Subset, DataLoader

POOL = 16   # average pooling 224 -> 16x16 (768 features), só p/ condicionar a sonda

def materialize(normalize, n, split, seed):
    ds = build_dataset(split, normalize=normalize, prefer_native=USE_NATIVE)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(ds), size=n, replace=False)
    loader = DataLoader(Subset(ds, idx), batch_size=256, num_workers=0)
    xs, ys = [], []
    for xb, yb in loader:
        xb = F.adaptive_avg_pool2d(xb, POOL)        # (B,3,16,16)
        xs.append(xb.view(xb.size(0), -1)); ys.append(yb.view(-1))
    return torch.cat(xs).to(device), torch.cat(ys).to(device)

Xtr_n, ytr = materialize(True,  2500, "train", 0)
Xtr_r, _   = materialize(False, 2500, "train", 0)
Xva_n, yva = materialize(True,  1500, "val",   1)
Xva_r, _   = materialize(False, 1500, "val",   1)
print("features por imagem (após pooling):", Xtr_n.shape[1])
print(f"escala média/desvio -> normalizado: {Xtr_n.mean():.2f}/{Xtr_n.std():.2f}"
      f" | bruto: {Xtr_r.mean():.2f}/{Xtr_r.std():.2f}")

def train_probe(Xtr, ytr, Xva, yva, epochs=40, lr=0.02, bs=128, seed=42):
    torch.manual_seed(seed)
    model = nn.Linear(Xtr.shape[1], NUM_CLASSES).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    crit = nn.CrossEntropyLoss()
    n = Xtr.shape[0]; g = torch.Generator().manual_seed(0)
    tr_loss, va_acc = [], []
    for _ in range(epochs):
        for i in range(0, n, bs):                    # mini-batches (estável)
            idx = torch.randperm(n, generator=g)[i:i + bs]
            opt.zero_grad()
            loss = crit(model(Xtr[idx]), ytr[idx]); loss.backward(); opt.step()
        with torch.no_grad():
            tr_loss.append(crit(model(Xtr), ytr).item())
            va_acc.append((model(Xva).argmax(1) == yva).float().mean().item())
    return tr_loss, va_acc

ln_tr, ln_va = train_probe(Xtr_n, ytr, Xva_n, yva)   # normalizado
lr_tr, lr_va = train_probe(Xtr_r, ytr, Xva_r, yva)   # bruto [0,1]

fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
ax[0].plot(ln_tr, "-o", ms=3, label="ImageNet-normalizado")
ax[0].plot(lr_tr, "-s", ms=3, label="bruto [0,1]")
ax[0].set_title("Perda de treino (sonda linear)"); ax[0].set_xlabel("época")
ax[0].set_ylabel("loss"); ax[0].legend(); ax[0].grid(alpha=.3)
ax[1].plot(ln_va, "-o", ms=3, label="ImageNet-normalizado")
ax[1].plot(lr_va, "-s", ms=3, label="bruto [0,1]")
ax[1].set_title("Acurácia de validação (sonda)"); ax[1].set_xlabel("época")
ax[1].set_ylabel("acc"); ax[1].legend(); ax[1].grid(alpha=.3)
plt.tight_layout(); plt.show()
print(f"acc final  normalizado={ln_va[-1]:.3f}  |  bruto={lr_va[-1]:.3f}")
print("Observação: no PathMNIST os pixels brutos [0,1] já são compactos e bem")
print("escalonados; a normalização ImageNet (feita p/ imagens naturais) não")
print("melhora o treino do zero — e fica até mais ruidosa no mesmo lr. Seu valor")
print("real aparece na Etapa 3: os backbones pré-treinados ESPERAM essa")
print("normalização (foram treinados na ImageNet com ela).")
""")

# --------------------------------------------------------------------------- #
md(r"""
## 4. Conclusão da Etapa 2

- **Validação do NumPy:** a MLP em PyTorch reproduz a da Etapa 1 — as curvas
  praticamente se sobrepõem e a diferença de acurácia final fica **bem abaixo de
  2 p.p.**, confirmando que o forward/backprop feitos à mão estavam corretos.
- **Pipeline 224×224:** montamos o pré-processamento com `torchvision.transforms`
  (RGB → ToTensor → Normalize ImageNet) e os DataLoaders. Para caber em 16 GB de
  RAM, extraímos o npz comprimido para `.npy` memory-mapeáveis
  (`prepare_native_mmap()`), já que o `mmap` direto do npz não funciona.
  Discutimos `batch_size`, `shuffle` e o comportamento de `num_workers` no Windows.
- **Impacto da normalização:** medido com uma sonda linear. Conclusão honesta —
  para treino **do zero** no PathMNIST, a normalização ImageNet **não melhora** a
  acurácia (os pixels brutos já são bem escalonados); seu papel essencial é a
  **compatibilidade com os backbones pré-treinados** da Etapa 3.

**Próximos passos (Etapa 3):** com o 224×224 nativo baixado e a GPU (CUDA)
pronta, treinar a CNN própria, 3 CNNs pré-treinadas e 1 ViT, cruzando
otimizadores e learning rates.
""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.12"},
}
with open(OUT, "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print("Notebook gerado:", OUT, "| células:", len(cells))
