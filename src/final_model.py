"""Etapa 5 — Desafio Final: modelo final + avaliacao UNICA no teste.

Fase 1 (treino, validacao): treina o modelo final (ResNet50) com a "receita de
maxima performance" — augmentation forte (com criterio histologico), label
smoothing, weight decay, dropout na cabeca e schedule cosseno com warmup.

Fase 2 (teste, UMA vez): carrega o modelo final ja escolhido pela validacao e o
avalia no conjunto de TESTE exatamente uma vez (opcionalmente com TTA). Os
resultados (predicoes, rotulos, metricas) sao salvos em disco; o notebook de
analise apenas LE esses arquivos — assim o teste e tocado uma unica vez, aqui.

Regra metodologica: NENHUMA funcao de treino/selecao le o split de teste; so a
`final_test_evaluation` o faz, no final, com o modelo congelado.

Entrada de linha de comando:
    python -m src.final_model            # treino real (~2.5 h) + teste 1x
    python -m src.final_model --dry      # validacao rapida (subconjuntos)
"""

import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from .engine import evaluate, get_device, train_model
from .torch_data import build_dataset
from .transfer import build_pretrained
from .utils import set_seed

CKPT_DIR = "checkpoints"
FINAL_CKPT = os.path.join(CKPT_DIR, "etapa5_final.pt")
EPOCH_LOG = os.path.join(CKPT_DIR, "etapa5_log.csv")
TEST_RESULTS = os.path.join(CKPT_DIR, "etapa5_test_results.npz")

# Configuracao da receita final (decidida: ResNet50, orcamento ~2.5 h)
FINAL_MODEL = "resnet50"
HEAD_DROPOUT = 0.2          # regularizacao extra na cabeca


def _subset(ds, n, seed):
    if not n:
        return ds
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(ds), min(n, len(ds)), replace=False)
    return Subset(ds, idx.tolist())


def make_train_val_loaders(batch_size=64, num_workers=0, train_subset=None,
                           val_subset=None, seed=42):
    """Treino com augmentation FORTE; validacao sem augmentation."""
    train_ds = build_dataset("train", train=True, augment=True, strong=True,
                             prefer_native=True)
    val_ds = build_dataset("val", prefer_native=True)
    train_ds = _subset(train_ds, train_subset, seed)
    val_ds = _subset(val_ds, val_subset, seed + 1)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False,
                            num_workers=num_workers, pin_memory=True)
    return train_loader, val_loader


def make_test_loader(batch_size=128, num_workers=0, subset=None, seed=42):
    """Loader do TESTE (sem augmentation, sem shuffle)."""
    test_ds = build_dataset("test", prefer_native=True)
    test_ds = _subset(test_ds, subset, seed)
    return DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                      num_workers=num_workers, pin_memory=True)


# ------------------------------------------------------------------ #
# Fase 1 — treino do modelo final (validacao)
# ------------------------------------------------------------------ #
def train_final(epochs=20, lr=1e-4, weight_decay=5e-4, label_smoothing=0.1,
                mixup_alpha=0.2, batch_size=64, seed=42, device=None,
                train_subset=None, val_subset=None, verbose=True):
    set_seed(seed)
    device = device or get_device()
    model = build_pretrained(FINAL_MODEL, mode="finetune", dropout=HEAD_DROPOUT)
    train_loader, val_loader = make_train_val_loaders(
        batch_size, train_subset=train_subset, val_subset=val_subset, seed=seed)
    if verbose:
        print(f"[Etapa 5] Treino final: {FINAL_MODEL} | augment forte + MixUp("
              f"a={mixup_alpha}) + label_smoothing={label_smoothing} + "
              f"cosine_warmup | {epochs} epocas | lr={lr} wd={weight_decay}")
    history, resumo = train_model(
        model, train_loader, val_loader, epochs=epochs, optimizer="adamw",
        lr=lr, weight_decay=weight_decay, label_smoothing=label_smoothing,
        mixup_alpha=mixup_alpha, scheduler="cosine_warmup", device=device,
        ckpt_path=FINAL_CKPT, csv_path=EPOCH_LOG, label="etapa5_final",
        verbose=verbose)
    return model, history, resumo


# ------------------------------------------------------------------ #
# Fase 2 — avaliacao UNICA no teste (com TTA opcional)
# ------------------------------------------------------------------ #
@torch.no_grad()
def evaluate_tta(model, loader, device, amp=True):
    """TTA: media das probabilidades sobre original + flips H/V/HV (4 vistas).

    Como H&E e invariante a espelhamento, os flips sao aumentos validos em teste.
    """
    model.eval()
    use_amp = amp and device.type == "cuda"
    views = [lambda z: z,
             lambda z: torch.flip(z, dims=[3]),       # horizontal
             lambda z: torch.flip(z, dims=[2]),       # vertical
             lambda z: torch.flip(z, dims=[2, 3])]    # ambos
    preds, labels = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.view(-1)
        probs = None
        for v in views:
            with torch.autocast(device_type="cuda", enabled=use_amp):
                logits = model(v(x))
            p = torch.softmax(logits.float(), dim=1)
            probs = p if probs is None else probs + p
        preds.append(probs.argmax(1).cpu())
        labels.append(y)
    preds = torch.cat(preds).numpy()
    labels = torch.cat(labels).numpy()
    return float((preds == labels).mean()), preds, labels


def final_test_evaluation(ckpt=FINAL_CKPT, tta=True, device=None, subset=None,
                          save=True, verbose=True):
    """AVALIACAO UNICA NO TESTE. Carrega o modelo final congelado e avalia.

    Salva (preds, labels, preds_tta) em TEST_RESULTS para o notebook apenas LER.
    """
    device = device or get_device()
    model = build_pretrained(FINAL_MODEL, mode="finetune",
                             dropout=HEAD_DROPOUT).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    test_loader = make_test_loader(subset=subset)

    if verbose:
        print(f"[Etapa 5] >>> AVALIACAO UNICA NO TESTE ({len(test_loader.dataset)} "
              f"imagens) <<<")
    _, acc, (preds, labels) = evaluate(model, test_loader, device, amp=True,
                                       return_preds=True)
    out = {"test_acc": float(acc), "preds": preds, "labels": labels}
    if verbose:
        print(f"  acuracia no teste (sem TTA): {acc:.4f}")
    if tta:
        acc_tta, preds_tta, _ = evaluate_tta(model, test_loader, device)
        out["test_acc_tta"] = float(acc_tta)
        out["preds_tta"] = preds_tta
        if verbose:
            print(f"  acuracia no teste (com TTA): {acc_tta:.4f}")
    if save:
        np.savez(TEST_RESULTS, **out)
        if verbose:
            print(f"  resultados salvos em {TEST_RESULTS}")
    return out


# ------------------------------------------------------------------ #
def main():
    import argparse
    import warnings
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser(description="Etapa 5 — modelo final + teste")
    parser.add_argument("--dry", action="store_true",
                        help="validacao rapida (subconjuntos, 1 epoca)")
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()
    device = get_device()
    t0 = time.time()
    print(f"ETAPA 5 — {'DRY-RUN' if args.dry else 'EXECUCAO REAL'} | {device}")

    if args.dry:
        train_final(epochs=1, batch_size=32, train_subset=256, val_subset=256,
                    device=device)
        final_test_evaluation(tta=True, subset=256, save=False, device=device)
        print("\nDRY-RUN OK")
    else:
        train_final(epochs=args.epochs, device=device)
        # Fase 2: teste, UMA vez, no modelo final congelado.
        final_test_evaluation(tta=True, device=device)
        print("\nETAPA 5 — CONCLUIDA")
    print(f"tempo total: {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
