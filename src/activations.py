"""Funcoes de ativacao e suas derivadas (Etapa 1).

Cada ativacao e implementada junto com sua derivada. A derivada e sempre
expressa em funcao de `z` (a pre-ativacao, antes da nao-linearidade), pois e
nesse formato que ela e usada na regra da cadeia durante o backpropagation.

Todas as funcoes operam sobre arrays NumPy de forma vetorizada (elemento a
elemento), preservando o shape de entrada.
"""

import numpy as np


# --------------------------------------------------------------------------- #
# ReLU
# --------------------------------------------------------------------------- #
def relu(z):
    """ReLU: max(0, z)."""
    return np.maximum(0.0, z)


def relu_deriv(z):
    """Derivada da ReLU: 1 se z > 0, caso contrario 0."""
    return (z > 0).astype(z.dtype)


# --------------------------------------------------------------------------- #
# Sigmoid (implementacao numericamente estavel)
# --------------------------------------------------------------------------- #
def sigmoid(z):
    """Sigmoid logistica: 1 / (1 + e^-z).

    Para evitar overflow de exp() com entradas muito negativas, usamos uma
    formulacao por ramos (positivo/negativo) matematicamente equivalente.
    """
    out = np.empty_like(z, dtype=np.result_type(z.dtype, np.float32))
    pos = z >= 0
    neg = ~pos
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    exp_z = np.exp(z[neg])
    out[neg] = exp_z / (1.0 + exp_z)
    return out


def sigmoid_deriv(z):
    """Derivada da sigmoid: s(z) * (1 - s(z))."""
    s = sigmoid(z)
    return s * (1.0 - s)


# --------------------------------------------------------------------------- #
# Tanh
# --------------------------------------------------------------------------- #
def tanh(z):
    """Tangente hiperbolica."""
    return np.tanh(z)


def tanh_deriv(z):
    """Derivada da tanh: 1 - tanh(z)^2."""
    return 1.0 - np.tanh(z) ** 2


# Registro: nome -> (funcao, derivada). Usado pela MLP para escolher a ativacao
# das camadas ocultas de forma configuravel.
ACTIVATIONS = {
    "relu": (relu, relu_deriv),
    "sigmoid": (sigmoid, sigmoid_deriv),
    "tanh": (tanh, tanh_deriv),
}
