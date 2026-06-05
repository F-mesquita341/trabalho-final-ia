"""Orquestrador dos experimentos da Etapa 3 (CNNs, ViT, transfer learning).

Roda os dois blocos exigidos pelo enunciado e registra tudo em CSV:

  1. **Estudo otimizador x learning rate** (CNN autoral): SGD vs AdamW, cada um
     com lr in {1e-2, 1e-3, 1e-4}. Identifica a melhor configuração.
  2. **Comparação de modelos**: CNN autoral (do zero) + 3 CNNs pré-treinadas +
     1 ViT, cada pré-treinado em *feature extraction* e *fine-tuning*. Registra
     acurácia de validação, tempo de treino e VRAM de pico (CNN x ViT).

Saídas (em checkpoints/):
  - etapa3_resultados.csv : uma linha por experimento (resumo).
  - etapa3_log.csv        : uma linha por época (curvas).
  - etapa3_<label>.pt     : melhor checkpoint de cada experimento.

Regra metodológica: tudo é avaliado no split de VALIDAÇÃO. O split de TESTE só
será usado na Etapa 5, sobre o modelo final.
"""

import csv
import os

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from .cnn import build_cnn
from .engine import get_device, train_feature_extraction, train_model
from .torch_data import build_dataset
from .transfer import FAMILY, build_pretrained
from .utils import set_seed

CKPT_DIR = "checkpoints"
REGISTRY = os.path.join(CKPT_DIR, "etapa3_resultados.csv")
EPOCH_LOG = os.path.join(CKPT_DIR, "etapa3_log.csv")

_FIELDS = ["model", "family", "mode", "optimizer", "lr", "epochs",
           "best_val_acc", "best_epoch", "final_val_acc", "total_time_s",
           "peak_vram_mb", "n_params", "n_trainable", "label"]

# 3 CNNs (famílias distintas) + 1 ViT, conforme o enunciado.
DEFAULT_PRETRAINED = ("resnet50", "efficientnet_b0", "mobilenet_v3_large",
                      "vit_b_16")


def make_loaders(batch_size=64, num_workers=0, augment_train=True,
                 val_batch=256, train_subset=None, val_subset=None, seed=42):
    """(train_loader, val_loader) sobre o 224 nativo (memmap).

    train_subset/val_subset: se definidos (int), amostra esse nº de exemplos
    (sem reposição, seed fixa) — usado no screening de otimizador x lr.
    """
    train_ds = build_dataset("train", train=True, augment=augment_train,
                             prefer_native=True)
    val_ds = build_dataset("val", prefer_native=True)
    if train_subset:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(train_ds), min(train_subset, len(train_ds)),
                         replace=False)
        train_ds = Subset(train_ds, idx.tolist())
    if val_subset:
        rng = np.random.default_rng(seed + 1)
        idx = rng.choice(len(val_ds), min(val_subset, len(val_ds)),
                         replace=False)
        val_ds = Subset(val_ds, idx.tolist())
    pw = num_workers > 0
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True,
                              persistent_workers=pw)
    val_loader = DataLoader(val_ds, batch_size=val_batch, shuffle=False,
                            num_workers=num_workers, pin_memory=True,
                            persistent_workers=pw)
    return train_loader, val_loader


def _count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def _append_registry(row):
    new = not os.path.exists(REGISTRY)
    with open(REGISTRY, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=_FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def _row(resumo, model, family, mode, optimizer, lr, n_params, n_trainable):
    return {
        "model": model, "family": family, "mode": mode,
        "optimizer": optimizer, "lr": lr, "epochs": resumo["epochs"],
        "best_val_acc": round(resumo["best_val_acc"], 4),
        "best_epoch": resumo["best_epoch"],
        "final_val_acc": round(resumo["final_val_acc"], 4),
        "total_time_s": round(resumo["total_time_s"], 1),
        "peak_vram_mb": round(resumo["peak_vram_mb"], 0),
        "n_params": n_params, "n_trainable": n_trainable,
        "label": resumo["label"],
    }


# ------------------------------------------------------------------ #
# 1) Estudo otimizador x learning rate (na CNN autoral)
# ------------------------------------------------------------------ #
def run_optimizer_study(epochs=5, lrs=(1e-2, 1e-3, 1e-4),
                        optimizers=("sgd", "adamw"), batch_size=64,
                        num_workers=0, seed=42, device=None, verbose=True,
                        train_subset=25000, val_subset=5000):
    device = device or get_device()
    train_loader, val_loader = make_loaders(batch_size, num_workers,
                                            train_subset=train_subset,
                                            val_subset=val_subset, seed=seed)
    results = []
    print("\n" + "=" * 70)
    print("BLOCO 1 — Estudo otimizador x learning rate (CNN autoral)")
    print(f"  (screening em subconjunto: {train_subset} treino / {val_subset} val)")
    print("=" * 70)
    for opt in optimizers:
        for lr in lrs:
            set_seed(seed)
            model = build_cnn()
            n_params, n_trainable = _count_params(model)
            label = f"cnn_{opt}_lr{lr:.0e}"
            ckpt = os.path.join(CKPT_DIR, f"etapa3_{label}.pt")
            print(f"\n>> {label}")
            _, resumo = train_model(
                model, train_loader, val_loader, epochs=epochs, optimizer=opt,
                lr=lr, device=device, csv_path=EPOCH_LOG, ckpt_path=ckpt,
                label=label, scheduler="cosine", verbose=verbose)
            row = _row(resumo, "cnn_autoral", "CNN autoral", "do_zero",
                       opt, lr, n_params, n_trainable)
            _append_registry(row)
            results.append(row)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
    best = max(results, key=lambda r: r["best_val_acc"])
    print(f"\n>> Melhor config: {best['optimizer']} lr={best['lr']:.0e} "
          f"-> val_acc={best['best_val_acc']:.4f}")
    return results, best


# ------------------------------------------------------------------ #
# 2) Comparação de modelos (CNN autoral + 3 CNNs + 1 ViT; FE e FT)
# ------------------------------------------------------------------ #
def run_model_comparison(pretrained=DEFAULT_PRETRAINED, epochs_ft=6,
                         epochs_fe=20, cnn_epochs=18, cnn_opt="adamw",
                         cnn_lr=1e-3, lr_ft=1e-4, lr_fe=1e-3, batch_size=64,
                         vit_batch=32, num_workers=0, seed=42, device=None,
                         do_cnn=True, verbose=True, train_subset=None,
                         val_subset=None):
    device = device or get_device()
    results = []
    print("\n" + "=" * 70)
    print("BLOCO 2 — Comparação de modelos (FE e FT)")
    print("=" * 70)

    def _loaders(bs, augment):
        return make_loaders(bs, num_workers, augment_train=augment,
                            train_subset=train_subset, val_subset=val_subset,
                            seed=seed)

    # CNN autoral final (treino do zero, melhor config do estudo)
    if do_cnn:
        train_loader, val_loader = _loaders(batch_size, True)
        set_seed(seed)
        model = build_cnn()
        n_params, n_trainable = _count_params(model)
        label = "cnn_autoral_final"
        print(f"\n>> {label} ({cnn_opt} lr={cnn_lr:.0e}, {cnn_epochs} épocas)")
        _, resumo = train_model(
            model, train_loader, val_loader, epochs=cnn_epochs,
            optimizer=cnn_opt, lr=cnn_lr, device=device, csv_path=EPOCH_LOG,
            ckpt_path=os.path.join(CKPT_DIR, "etapa3_cnn_autoral.pt"),
            label=label, scheduler="cosine", verbose=verbose)
        _append_registry(_row(resumo, "cnn_autoral", "CNN autoral", "do_zero",
                              cnn_opt, cnn_lr, n_params, n_trainable))
        results.append(resumo)
        del model, train_loader, val_loader
        if device.type == "cuda":
            torch.cuda.empty_cache()

    for name in pretrained:
        bs = vit_batch if name.startswith(("vit", "swin")) else batch_size
        family = FAMILY[name]

        # --- Feature extraction (features pré-computadas) ---
        # sem augmentation (features computadas uma vez)
        fe_train, fe_val = _loaders(bs, False)
        set_seed(seed)
        m = build_pretrained(name, mode="feature_extraction")
        n_params, n_trainable = _count_params(m)
        label = f"{name}_fe"
        print(f"\n>> {label} (feature extraction, {epochs_fe} épocas)")
        _, resumo = train_feature_extraction(
            m, fe_train, fe_val, epochs=epochs_fe, optimizer="adamw", lr=lr_fe,
            device=device, csv_path=EPOCH_LOG,
            ckpt_path=os.path.join(CKPT_DIR, f"etapa3_{label}.pt"),
            label=label, verbose=verbose)
        _append_registry(_row(resumo, name, family, "feature_extraction",
                              "adamw", lr_fe, n_params, n_trainable))
        results.append(resumo)
        del m, fe_train, fe_val
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # --- Fine-tuning (rede inteira) ---
        ft_train, ft_val = _loaders(bs, True)
        set_seed(seed)
        m = build_pretrained(name, mode="finetune")
        n_params, n_trainable = _count_params(m)
        label = f"{name}_ft"
        print(f"\n>> {label} (fine-tuning, {epochs_ft} épocas, bs={bs})")
        _, resumo = train_model(
            m, ft_train, ft_val, epochs=epochs_ft, optimizer="adamw", lr=lr_ft,
            weight_decay=1e-4, device=device, csv_path=EPOCH_LOG,
            ckpt_path=os.path.join(CKPT_DIR, f"etapa3_{label}.pt"),
            label=label, scheduler="cosine", verbose=verbose)
        _append_registry(_row(resumo, name, family, "fine_tuning", "adamw",
                              lr_ft, n_params, n_trainable))
        results.append(resumo)
        del m, ft_train, ft_val
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return results


# ------------------------------------------------------------------ #
# Ponto de entrada: roda toda a Etapa 3 (Bloco 1 + Bloco 2).
#   python -m src.experiments          # execução real (~3-4 h na RTX 4070)
#   python -m src.experiments --dry    # validação rápida (subconjuntos)
# ------------------------------------------------------------------ #
def main():
    import argparse
    import warnings
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser(description="Experimentos da Etapa 3")
    parser.add_argument("--dry", action="store_true",
                        help="validação rápida em subconjuntos (smoke)")
    args = parser.parse_args()
    device = get_device()
    print(f"ETAPA 3 — {'DRY-RUN' if args.dry else 'EXECUCAO REAL'} | {device}")

    if args.dry:
        _, best = run_optimizer_study(epochs=1, optimizers=("adamw",),
                                      lrs=(1e-3,), train_subset=256,
                                      val_subset=256, device=device)
        run_model_comparison(pretrained=("mobilenet_v3_large", "vit_b_16"),
                             epochs_ft=1, epochs_fe=1, cnn_epochs=1,
                             cnn_opt=best["optimizer"], cnn_lr=best["lr"],
                             train_subset=256, val_subset=256, device=device)
    else:
        # Bloco 1: screening otimizador x lr (subconjunto de 25k)
        _, best = run_optimizer_study(epochs=5, train_subset=25000,
                                      val_subset=5000, device=device)
        # Bloco 2: comparação completa, usando a melhor config na CNN final
        run_model_comparison(epochs_ft=4, epochs_fe=20, cnn_epochs=12,
                             cnn_opt=best["optimizer"], cnn_lr=best["lr"],
                             lr_ft=1e-4, lr_fe=1e-3, device=device)
    print("\nETAPA 3 — CONCLUIDA")


if __name__ == "__main__":
    main()
