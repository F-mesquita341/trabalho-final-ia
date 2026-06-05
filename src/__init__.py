"""Etapa 1 - Redes Neurais do Zero com NumPy.

Pacote com a implementacao de uma MLP (Multi-Layer Perceptron) construida
exclusivamente com NumPy, conforme exigido na Etapa 1 do Trabalho Final.

Modulos:
    activations     -> funcoes de ativacao (ReLU, Sigmoid, Tanh) e derivadas
    losses          -> softmax estavel + entropia cruzada
    optimizers      -> SGD com Momentum implementado do zero
    mlp             -> a rede MLP (forward / backpropagation)
    data            -> carregamento do PathMNIST achatado (flatten)
    gradient_check  -> validacao numerica do gradiente analitico
    utils           -> sementes (seeds) e metricas
"""

from .mlp import MLP
from .optimizers import SGDMomentum

__all__ = ["MLP", "SGDMomentum"]
