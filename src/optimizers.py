"""Otimizador SGD com Momentum implementado do zero (Etapa 1).

Regra de atualizacao exigida pelo enunciado (acumulo de velocidade):

    v_t = beta * v_{t-1} + eta * grad
    W   = W - v_t

onde:
    beta (momentum) -> fator de acumulo da velocidade (tipicamente 0.9)
    eta  (lr)       -> taxa de aprendizado
    grad            -> gradiente do parametro
    v_t             -> "velocidade" (media exponencial dos gradientes)

A velocidade `v` da inercia ao movimento: direcoes consistentes entre
iteracoes sao amplificadas, enquanto oscilacoes sao amortecidas.
"""

import numpy as np


class SGDMomentum:
    """Stochastic Gradient Descent com Momentum.

    Mantem um buffer de velocidade por parametro. O metodo `step` atualiza os
    parametros *in-place*, ou seja, modifica diretamente os arrays passados
    (que sao os mesmos objetos guardados dentro da MLP).
    """

    def __init__(self, params, lr=0.01, momentum=0.9):
        self.lr = lr
        self.momentum = momentum
        # Um buffer de velocidade (zerado) para cada parametro.
        self.velocities = [np.zeros_like(p) for p in params]

    def step(self, params, grads):
        """Aplica um passo de atualizacao.

        params e grads devem estar na MESMA ordem (ver MLP.parameters() e
        MLP.backward()).
        """
        for i, (p, g) in enumerate(zip(params, grads)):
            # v_t = beta * v_{t-1} + eta * grad
            self.velocities[i] = self.momentum * self.velocities[i] + self.lr * g
            # W = W - v_t   (atualizacao in-place: p -= v_t)
            p -= self.velocities[i]

    def zero_velocity(self):
        """Reseta a velocidade acumulada (util para reiniciar o treino)."""
        for v in self.velocities:
            v.fill(0.0)
