"""Comparação de equivalência NumPy x PyTorch (Etapa 2 - validação do NumPy).

Treina a MLP da Etapa 1 (NumPy) e a MLP idêntica em PyTorch com os MESMOS
dados, hiperparâmetros e seed, e mede a diferença de acurácia ao final.
Meta do enunciado: diferença ≤ 2 pontos percentuais em 20 épocas.

Com `share_init=True` os pesos iniciais são copiados do modelo NumPy para o de
PyTorch e a ordem dos mini-batches é a mesma (mesma seed de shuffle); assim as
curvas praticamente se sobrepõem — a forma mais forte de validar a implementação
manual. Com `share_init=False`, cada framework inicializa com sua própria semente
(comparação mais "solta", mas ainda dentro de 2 p.p.).
"""

import numpy as np

from .mlp import MLP
from .train import train as train_numpy
from .torch_mlp import TorchMLP, get_device, train_torch


def run_equivalence(data, layer_sizes, epochs=20, batch_size=128, lr=0.02,
                    momentum=0.9, lr_decay=1.0, seed=42, hidden="relu",
                    share_init=True, verbose=True):
    """Roda as duas implementações e retorna (hist_np, hist_torch, resumo)."""
    # --- NumPy (Etapa 1) ---
    np_model = MLP(layer_sizes, hidden_activation=hidden, seed=seed)

    # --- PyTorch (Etapa 2), copiando os pesos iniciais do NumPy ---
    device = get_device()
    torch_model = TorchMLP(layer_sizes, hidden_activation=hidden)
    if share_init:
        torch_model.load_numpy_weights(np_model)   # antes de treinar o np_model

    if verbose:
        print(f"Equivalência | arquitetura={layer_sizes} | epocas={epochs} | "
              f"lr={lr} momentum={momentum} | share_init={share_init} | "
              f"device={device}\n")
        print(">> Treinando MLP NumPy (Etapa 1)...")
    hist_np = train_numpy(np_model, data, epochs=epochs, batch_size=batch_size,
                          lr=lr, momentum=momentum, lr_decay=lr_decay,
                          seed=seed, verbose=False)

    if verbose:
        print(">> Treinando MLP PyTorch (Etapa 2)...")
    hist_t = train_torch(torch_model, data, epochs=epochs, batch_size=batch_size,
                         lr=lr, momentum=momentum, lr_decay=lr_decay,
                         seed=seed, device=device, verbose=False)

    diff_pp = abs(hist_np["val_acc"][-1] - hist_t["val_acc"][-1]) * 100.0
    max_diff_pp = max(abs(a - b) for a, b in
                      zip(hist_np["val_acc"], hist_t["val_acc"])) * 100.0
    resumo = {
        "val_acc_numpy": hist_np["val_acc"][-1],
        "val_acc_torch": hist_t["val_acc"][-1],
        "diff_final_pp": diff_pp,
        "diff_max_pp": max_diff_pp,
        "aprovado": diff_pp <= 2.0,
    }
    if verbose:
        print(f"\nval_acc final  NumPy = {resumo['val_acc_numpy']:.4f} | "
              f"PyTorch = {resumo['val_acc_torch']:.4f}")
        print(f"Diferença final = {diff_pp:.3f} p.p. | "
              f"máx. ao longo do treino = {max_diff_pp:.3f} p.p. -> "
              f"{'APROVADO (<= 2 p.p.)' if resumo['aprovado'] else 'REPROVADO'}")
    return hist_np, hist_t, resumo
