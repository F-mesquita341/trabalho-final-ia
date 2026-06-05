"""Carregamento do PathMNIST achatado (flatten) para a Etapa 1.

Conforme a DICA do enunciado, a Etapa 1 trabalha com as imagens em baixa
resolucao (28x28) e *achatadas* em vetores, pois o objetivo aqui e
matematico/algoritmico, nao de performance. As versoes 224x224 ficam para a
Etapa 2 em diante.

O PathMNIST e RGB (3 canais), entao cada imagem 28x28x3 vira um vetor de
28*28*3 = 2352 dimensoes (mantemos os 3 canais, sem converter para cinza,
para nao descartar informacao de cor relevante na histologia H&E).

A divisao oficial treino/validacao/teste e respeitada (NAO remisturamos os
conjuntos), como exige a Secao 3.2 do enunciado.
"""

import os

import numpy as np
from medmnist import INFO, PathMNIST

# Raiz do projeto e pasta de dados (independente de onde o script/notebook roda).
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_ROOT = os.path.join(PROJECT_ROOT, "data")

INFO_PATH = INFO["pathmnist"]
NUM_CLASSES = len(INFO_PATH["label"])          # 9
CLASS_NAMES = [INFO_PATH["label"][str(i)] for i in range(NUM_CLASSES)]


def load_split(split, size=28, root=DATA_ROOT, download=True):
    """Carrega um split achatado e em escala [0, 1].

    Retorna (X, y):
        X : float32 (N, 2352)  -- imagens achatadas, divididas por 255
        y : int64   (N,)       -- rotulos inteiros 0..8
    """
    ds = PathMNIST(split=split, size=size, download=download, root=root)
    X = ds.imgs.astype(np.float32).reshape(ds.imgs.shape[0], -1) / 255.0
    y = ds.labels.reshape(-1).astype(np.int64)
    return X, y


def compute_standardizer(X):
    """Calcula media e desvio-padrao por feature no conjunto de TREINO."""
    mean = X.mean(axis=0)
    std = X.std(axis=0) + 1e-8          # evita divisao por zero
    return mean.astype(np.float32), std.astype(np.float32)


def apply_standardizer(X, mean, std):
    """Aplica a padronizacao (z-score) usando estatisticas do treino."""
    return ((X - mean) / std).astype(np.float32)


def one_hot(y, num_classes=NUM_CLASSES):
    """Converte rotulos inteiros (N,) em one-hot (N, C)."""
    y = np.asarray(y).reshape(-1)
    oh = np.zeros((y.shape[0], num_classes), dtype=np.float32)
    oh[np.arange(y.shape[0]), y] = 1.0
    return oh


def load_pathmnist(size=28, standardize=True, root=DATA_ROOT, download=True):
    """Carrega os tres splits oficiais ja prontos para a MLP.

    A padronizacao usa as estatisticas do TREINO em todos os splits (sem
    vazamento de informacao de validacao/teste).

    Retorna um dicionario com as chaves:
        X_train, y_train, X_val, y_val, X_test, y_test, mean, std
    """
    X_train, y_train = load_split("train", size, root, download)
    X_val, y_val = load_split("val", size, root, download)
    X_test, y_test = load_split("test", size, root, download)

    mean = std = None
    if standardize:
        mean, std = compute_standardizer(X_train)
        X_train = apply_standardizer(X_train, mean, std)
        X_val = apply_standardizer(X_val, mean, std)
        X_test = apply_standardizer(X_test, mean, std)

    return {
        "X_train": X_train, "y_train": y_train,
        "X_val": X_val, "y_val": y_val,
        "X_test": X_test, "y_test": y_test,
        "mean": mean, "std": std,
    }
