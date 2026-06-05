"""Motor de treino para os modelos de imagem da Etapa 3.

Um único loop de treino, usado por TODOS os modelos (CNN autoral, CNNs
pré-treinadas e ViT), com:

  - **AMP (mixed precision)**: `torch.autocast` + `GradScaler`, essencial para
    caber na VRAM de 8 GB da RTX 4070 e acelerar o treino.
  - **Checkpoint do melhor modelo** (por acurácia de validação).
  - **Log por época em CSV** (loss/acc de treino e validação, lr, tempo, VRAM).
  - **Medição de VRAM de pico** (`torch.cuda.max_memory_allocated`) e tempo —
    para a comparação CNNs x ViT exigida no enunciado.

Para *feature extraction*, `extract_features` roda o backbone congelado UMA vez
e devolve as features; depois treina-se só a cabeça (rápido) com o mesmo loop.
"""

import csv
import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from .torch_mlp import get_device


def make_optimizer(params, kind="adamw", lr=1e-3, momentum=0.9,
                   weight_decay=1e-4):
    """Cria o otimizador (estudo do enunciado: SGD vs AdamW)."""
    kind = kind.lower()
    if kind == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    if kind == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=momentum,
                               weight_decay=weight_decay)
    if kind == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    raise ValueError(f"otimizador desconhecido: {kind}")


@torch.no_grad()
def evaluate(model, loader, device, amp=True, return_preds=False):
    """(loss_média, acurácia) no loader; opcionalmente (preds, labels)."""
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    total_loss, correct, n = 0.0, 0, 0
    all_preds, all_labels = [], []
    use_amp = amp and device.type == "cuda"
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.view(-1).to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", enabled=use_amp):
            logits = model(x)
            loss = criterion(logits, y)
        total_loss += loss.item()
        preds = logits.argmax(1)
        correct += (preds == y).sum().item()
        n += y.numel()
        if return_preds:
            all_preds.append(preds.cpu())
            all_labels.append(y.cpu())
    loss_avg, acc = total_loss / n, correct / n
    if return_preds:
        return loss_avg, acc, (torch.cat(all_preds).numpy(),
                               torch.cat(all_labels).numpy())
    return loss_avg, acc


def _log_csv(csv_path, row, header):
    new = not os.path.exists(csv_path)
    with open(csv_path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(header)
        w.writerow(row)


def train_model(model, train_loader, val_loader, *, epochs=5, optimizer="adamw",
                lr=1e-3, momentum=0.9, weight_decay=1e-4, device=None, amp=True,
                ckpt_path=None, csv_path=None, label="run", scheduler="none",
                label_smoothing=0.0, mixup_alpha=0.0, max_train_batches=None,
                verbose=True):
    """Treina `model` e devolve (history, resumo).

    history: dict de listas por época. resumo: melhores métricas + tempo + VRAM.
    `max_train_batches` limita os batches por época (para smoke tests rápidos).
    `label_smoothing` (Etapa 5) suaviza os rótulos -> regularização.
    `mixup_alpha` (Etapa 5) > 0 ativa o MixUp: mistura pares de imagens e
        rótulos (lam ~ Beta(a,a)); é "histology-safe" (mistura no espaço de
        rótulos, sem distorcer a geometria do tecido) e regulariza o treino.
    `scheduler`: 'none' | 'cosine' | 'cosine_warmup' (warmup linear + cosseno).
    """
    device = device or get_device()
    model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = make_optimizer(params, optimizer, lr, momentum, weight_decay)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    use_amp = amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    sched = None
    if scheduler == "cosine":
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    elif scheduler == "cosine_warmup":
        warm = max(1, round(0.1 * epochs))            # ~10% das épocas de warmup
        s1 = torch.optim.lr_scheduler.LinearLR(
            opt, start_factor=0.1, total_iters=warm)
        s2 = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(1, epochs - warm))
        sched = torch.optim.lr_scheduler.SequentialLR(
            opt, [s1, s2], milestones=[warm])

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    history = {k: [] for k in ("epoch", "train_loss", "train_acc",
                               "val_loss", "val_acc", "lr", "time_s")}
    best_acc, best_epoch = 0.0, 0
    header = ["label", "epoch", "train_loss", "train_acc", "val_loss",
              "val_acc", "lr", "time_s", "peak_vram_mb"]

    if verbose:
        n_train = len(params)
        print(f"[{label}] device={device} | opt={optimizer} lr={lr} | "
              f"epocas={epochs} | tensores treináveis={n_train}")

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        run_loss, run_correct, seen = 0.0, 0, 0
        for i, (x, y) in enumerate(train_loader):
            x = x.to(device, non_blocking=True)
            y = y.view(-1).to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)

            if mixup_alpha > 0:                      # MixUp (Etapa 5)
                lam = float(np.random.beta(mixup_alpha, mixup_alpha))
                perm = torch.randperm(x.size(0), device=device)
                x = lam * x + (1.0 - lam) * x[perm]
                y_a, y_b = y, y[perm]
                with torch.autocast(device_type="cuda", enabled=use_amp):
                    logits = model(x)
                    loss = (lam * criterion(logits, y_a)
                            + (1.0 - lam) * criterion(logits, y_b))
                preds = logits.argmax(1)
                batch_correct = (lam * (preds == y_a).float().sum()
                                 + (1 - lam) * (preds == y_b).float().sum()).item()
            else:
                with torch.autocast(device_type="cuda", enabled=use_amp):
                    logits = model(x)
                    loss = criterion(logits, y)
                batch_correct = (logits.argmax(1) == y).sum().item()

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

            run_loss += loss.item() * x.size(0)
            run_correct += batch_correct
            seen += x.size(0)
            if max_train_batches and (i + 1) >= max_train_batches:
                break

        if sched is not None:
            sched.step()

        train_loss = run_loss / seen
        train_acc = run_correct / seen
        val_loss, val_acc = evaluate(model, val_loader, device, amp=amp)
        dt = time.time() - t0
        cur_lr = opt.param_groups[0]["lr"]
        peak_vram = (torch.cuda.max_memory_allocated(device) / 1e6
                     if device.type == "cuda" else 0.0)

        for k, v in zip(history, [epoch, train_loss, train_acc, val_loss,
                                  val_acc, cur_lr, dt]):
            history[k].append(v)
        if csv_path:
            _log_csv(csv_path, [label, epoch, f"{train_loss:.4f}",
                                f"{train_acc:.4f}", f"{val_loss:.4f}",
                                f"{val_acc:.4f}", f"{cur_lr:.2e}",
                                f"{dt:.1f}", f"{peak_vram:.0f}"], header)

        if val_acc > best_acc:
            best_acc, best_epoch = val_acc, epoch
            if ckpt_path:
                torch.save(model.state_dict(), ckpt_path)

        if verbose:
            print(f"  ep {epoch:02d}/{epochs} | train acc={train_acc:.4f} "
                  f"loss={train_loss:.4f} | val acc={val_acc:.4f} "
                  f"loss={val_loss:.4f} | {dt:.1f}s | VRAM {peak_vram:.0f} MB")

    resumo = {
        "label": label, "best_val_acc": best_acc, "best_epoch": best_epoch,
        "final_val_acc": history["val_acc"][-1],
        "total_time_s": float(np.sum(history["time_s"])),
        "peak_vram_mb": (torch.cuda.max_memory_allocated(device) / 1e6
                         if device.type == "cuda" else 0.0),
        "epochs": epochs, "optimizer": optimizer, "lr": lr,
    }
    if verbose:
        print(f"[{label}] melhor val_acc={best_acc:.4f} (época {best_epoch}) | "
              f"tempo total={resumo['total_time_s']:.1f}s | "
              f"VRAM pico={resumo['peak_vram_mb']:.0f} MB")
    return history, resumo


@torch.no_grad()
def extract_features(backbone, loader, device, amp=True, verbose=True):
    """Roda o backbone (congelado) uma vez e devolve (features, labels) em CPU.

    Permite treinar a cabeça de *feature extraction* muito rápido (sem reprocessar
    o backbone a cada época).
    """
    backbone.eval().to(device)
    use_amp = amp and device.type == "cuda"
    feats, labels = [], []
    t0 = time.time()
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", enabled=use_amp):
            f = backbone(x)
        feats.append(f.float().cpu())
        labels.append(y.view(-1).cpu())
    feats = torch.cat(feats)
    labels = torch.cat(labels)
    if verbose:
        print(f"  features extraídas: {tuple(feats.shape)} em "
              f"{time.time() - t0:.1f}s")
    return feats, labels


def train_feature_extraction(model, train_loader, val_loader, *, epochs=15,
                             optimizer="adamw", lr=1e-3, weight_decay=1e-4,
                             device=None, amp=True, batch_size=512,
                             ckpt_path=None, csv_path=None, label="featext",
                             verbose=True):
    """Feature extraction eficiente: pré-computa features e treina só a cabeça.

    Devolve (history, resumo) — incluindo o tempo de extração no total.
    """
    device = device or get_device()
    t0 = time.time()
    if verbose:
        print(f"[{label}] extraindo features (treino)...")
    f_tr, y_tr = extract_features(model.backbone, train_loader, device, amp,
                                  verbose)
    if verbose:
        print(f"[{label}] extraindo features (validação)...")
    f_va, y_va = extract_features(model.backbone, val_loader, device, amp,
                                  verbose)
    extract_time = time.time() - t0

    feat_train = DataLoader(TensorDataset(f_tr, y_tr), batch_size=batch_size,
                            shuffle=True)
    feat_val = DataLoader(TensorDataset(f_va, y_va), batch_size=1024,
                          shuffle=False)
    # Treina apenas a cabeça (sobre as features em CPU->GPU; é minúsculo).
    history, resumo = train_model(
        model.head, feat_train, feat_val, epochs=epochs, optimizer=optimizer,
        lr=lr, weight_decay=weight_decay, device=device, amp=amp,
        ckpt_path=ckpt_path, csv_path=csv_path, label=label, verbose=verbose)
    resumo["extract_time_s"] = extract_time
    resumo["total_time_s"] += extract_time
    if verbose:
        print(f"[{label}] (extração {extract_time:.1f}s incluída no total)")
    return history, resumo
