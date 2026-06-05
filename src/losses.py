"""Softmax estavel e Entropia Cruzada (Etapa 1).

A camada de saida da rede usa Softmax para produzir uma distribuicao de
probabilidade sobre as 9 classes, e a funcao de perda e a Entropia Cruzada.

Ponto exigido pelo enunciado: o calculo do Softmax deve ser numericamente
estavel, deslocando os logits pelo seu maximo antes de aplicar exp().
"""

import numpy as np


def softmax(logits):
    """Softmax numericamente estavel, aplicado por linha (axis=1).

    Subtrair o maximo de cada linha antes do exp() nao altera o resultado
    matematico (pois e equivalente a multiplicar numerador e denominador por
    e^{-max}), mas evita overflow quando os logits sao grandes.
    """
    z = logits - np.max(logits, axis=1, keepdims=True)
    exp_z = np.exp(z)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


def cross_entropy(probs, y_onehot, eps=1e-12):
    """Entropia cruzada media sobre o batch.

    Parametros
    ----------
    probs : array (N, C) com probabilidades (saida do softmax).
    y_onehot : array (N, C) com os rotulos em one-hot.
    eps : pequena constante para evitar log(0).
    """
    n = probs.shape[0]
    log_likelihood = -np.sum(y_onehot * np.log(probs + eps), axis=1)
    return float(np.sum(log_likelihood) / n)


def softmax_cross_entropy_grad(probs, y_onehot):
    """Gradiente da (Softmax + Entropia Cruzada) em relacao aos logits.

    Resultado classico e elegante: (softmax - y) / N. Ao combinar as duas
    operacoes, o jacobiano do softmax se cancela com a derivada do log,
    resultando nesta expressao simples e numericamente estavel.
    """
    n = probs.shape[0]
    return (probs - y_onehot) / n
