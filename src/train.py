"""Loop de treinamento da MLP (Etapa 1).

Treina por mini-batches usando SGD com Momentum (implementado em
optimizers.py), avaliando a cada epoca no conjunto de VALIDACAO (a divisao
oficial e respeitada; o TESTE nao e tocado aqui).

Pode ser usado de duas formas:
  - importado no notebook:   from src.train import train, evaluate
  - via linha de comando:     python -m src.train --epochs 25
"""

import argparse
import csv
import os
import time

import numpy as np

from .data import (DATA_ROOT, NUM_CLASSES, load_pathmnist, one_hot)
from .mlp import MLP
from .optimizers import SGDMomentum
from .utils import accuracy, set_seed

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "checkpoints")


def iterate_minibatches(X, y, batch_size, rng, shuffle=True):
    """Gera mini-batches (X_b, y_b). Embaralha a ordem a cada epoca."""
    n = X.shape[0]
    idx = np.arange(n)
    if shuffle:
        rng.shuffle(idx)
    for start in range(0, n, batch_size):
        sel = idx[start:start + batch_size]
        yield X[sel], y[sel]


def evaluate(model, X, y, batch_size=2048):
    """Retorna (loss_media, acuracia) de um conjunto, em lotes."""
    total_loss = 0.0
    n = X.shape[0]
    y_oh_full = one_hot(y, NUM_CLASSES)
    for start in range(0, n, batch_size):
        xb = X[start:start + batch_size]
        yb = y_oh_full[start:start + batch_size]
        probs, _ = model.forward(xb)
        total_loss += model.loss(probs, yb) * xb.shape[0]
    preds = model.predict(X, batch_size)
    return total_loss / n, accuracy(y, preds)


def train(model, data, epochs=25, batch_size=128, lr=0.05, momentum=0.9,
          lr_decay=1.0, seed=42, log_csv=None, save_best=None, verbose=True):
    """Treina a MLP e retorna o historico de metricas por epoca.

    data : dicionario retornado por src.data.load_pathmnist().
    lr_decay : fator multiplicativo aplicado a taxa de aprendizado ao FINAL de
        cada epoca (1.0 = constante). Um decaimento suave (ex.: 0.92) estabiliza
        a fase final do treino, evitando que o Momentum "estoure" perto do
        minimo. O otimizador em si continua sendo o SGD com Momentum puro.
    """
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]

    optimizer = SGDMomentum(model.parameters(), lr=lr, momentum=momentum)
    rng = np.random.default_rng(seed)

    history = {"epoch": [], "train_loss": [], "train_acc": [],
               "val_loss": [], "val_acc": [], "time_s": []}
    best_val_acc = -1.0

    if verbose:
        print(f"Treino: {X_train.shape[0]} amostras | batch={batch_size} | "
              f"lr={lr} | momentum={momentum} | epocas={epochs}")
        print(f"Arquitetura: {model.layer_sizes} | ativacao oculta: "
              f"{model.hidden_name}\n")

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        run_loss, run_correct, seen = 0.0, 0, 0

        for xb, yb in iterate_minibatches(X_train, y_train, batch_size, rng):
            yb_oh = one_hot(yb, NUM_CLASSES)
            probs, cache = model.forward(xb)                 # forward
            loss = model.loss(probs, yb_oh)                  # perda
            grads = model.backward(cache, yb_oh)             # backprop
            optimizer.step(model.parameters(), grads)        # SGD + Momentum

            run_loss += loss * xb.shape[0]
            run_correct += int(np.sum(np.argmax(probs, axis=1) == yb))
            seen += xb.shape[0]

        train_loss = run_loss / seen
        train_acc = run_correct / seen
        val_loss, val_acc = evaluate(model, X_val, y_val)
        dt = time.time() - t0

        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["time_s"].append(dt)

        if verbose:
            print(f"Epoca {epoch:02d}/{epochs} | "
                  f"train_loss={train_loss:.4f} acc={train_acc:.4f} | "
                  f"val_loss={val_loss:.4f} acc={val_acc:.4f} | {dt:.1f}s")

        # Decaimento suave da taxa de aprendizado (no-op se lr_decay == 1.0).
        optimizer.lr *= lr_decay

        if save_best and val_acc > best_val_acc:
            best_val_acc = val_acc
            os.makedirs(os.path.dirname(save_best), exist_ok=True)
            extra = {}
            if data.get("mean") is not None:
                extra["mean"] = data["mean"]
                extra["std"] = data["std"]
            model.save(save_best, extra=extra)

    if log_csv:
        _write_history_csv(history, log_csv)
        if verbose:
            print(f"\nLog de treino salvo em: {log_csv}")

    return history


def _write_history_csv(history, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    keys = ["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "time_s"]
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(keys)
        for row in zip(*[history[k] for k in keys]):
            writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description="Treino da MLP (Etapa 1).")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.02)
    parser.add_argument("--lr-decay", type=float, default=0.97,
                        help="decaimento da lr por epoca (1.0 = constante)")
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--hidden", type=str, default="512,256",
                        help="tamanhos das camadas ocultas, ex.: 512,256")
    parser.add_argument("--activation", type=str, default="relu",
                        choices=["relu", "sigmoid", "tanh"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    data = load_pathmnist(size=28, standardize=True)
    in_dim = data["X_train"].shape[1]
    hidden = [int(h) for h in args.hidden.split(",") if h]
    layer_sizes = [in_dim] + hidden + [NUM_CLASSES]

    model = MLP(layer_sizes, hidden_activation=args.activation, seed=args.seed)

    log_csv = os.path.join(CHECKPOINT_DIR, "etapa1_treino_log.csv")
    save_best = os.path.join(CHECKPOINT_DIR, "etapa1_mlp_best.npz")
    history = train(model, data, epochs=args.epochs, batch_size=args.batch_size,
                    lr=args.lr, lr_decay=args.lr_decay, momentum=args.momentum,
                    seed=args.seed, log_csv=log_csv, save_best=save_best)

    # Avaliacao final (validacao). O TESTE so deve ser usado uma unica vez,
    # ao final do projeto (ver Secao 4.5 do enunciado) -- nao o usamos aqui.
    val_loss, val_acc = evaluate(model, data["X_val"], data["y_val"])
    best_idx = int(np.argmax(history["val_acc"]))
    print(f"\nMelhor val_acc: {history['val_acc'][best_idx]:.4f} "
          f"(epoca {history['epoch'][best_idx]})")
    print(f"val_acc final: {val_acc:.4f} | val_loss final: {val_loss:.4f}")


if __name__ == "__main__":
    main()
