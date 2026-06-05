"""Utilidades: sementes (reprodutibilidade) e metricas (Etapa 1)."""

import os
import random

import numpy as np


def set_seed(seed=42):
    """Fixa as sementes para tornar os experimentos reprodutiveis.

    Cobre o `random` da stdlib, o NumPy e -- se o PyTorch estiver instalado --
    tambem o torch (CPU e CUDA). A Etapa 1 e 100% NumPy (o import de torch e
    ignorado se ausente); das Etapas 2-3 em diante, o seed do torch garante
    inicializacao de pesos, dropout e shuffle reprodutiveis.

    Observacao: para determinismo bit-a-bit na GPU seria preciso ainda
    `torch.backends.cudnn.deterministic = True` (e desligar o benchmark), o que
    desativa o autotuning do cuDNN e deixa o treino mais lento -- por isso NAO e
    forcado aqui; fixar as sementes ja torna os experimentos reprodutiveis na
    pratica para os fins deste trabalho.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
    return seed


def accuracy(y_true, y_pred):
    """Acuracia simples: fracao de acertos."""
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    return float(np.mean(y_true == y_pred))


def confusion_matrix(y_true, y_pred, num_classes):
    """Matriz de confusao (linhas = verdadeiro, colunas = previsto)."""
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm
