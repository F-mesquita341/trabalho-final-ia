"""MLP (Multi-Layer Perceptron) do zero com NumPy (Etapa 1).

Implementa forward propagation e backpropagation em formato matricial
(batches), com:
  - arquitetura flexivel (qualquer numero de camadas / neuronios);
  - ativacao configuravel nas camadas ocultas (ReLU, Sigmoid ou Tanh);
  - Softmax na camada de saida;
  - Entropia Cruzada como funcao de perda.

Convencoes de shape (N = tamanho do batch):
    X            : (N, d_entrada)
    W[i]         : (tamanho[i], tamanho[i+1])
    b[i]         : (1, tamanho[i+1])
    z[i] = a[i-1] @ W[i] + b[i]
    a[i] = ativacao(z[i])   (ou softmax na ultima camada)
"""

import numpy as np

from .activations import ACTIVATIONS
from .losses import softmax, cross_entropy


class MLP:
    def __init__(self, layer_sizes, hidden_activation="relu", seed=42,
                 dtype=np.float32):
        """Cria a rede.

        Parametros
        ----------
        layer_sizes : lista com os tamanhos de cada camada, da entrada a saida.
            Ex.: [2352, 512, 256, 9] -> entrada de 2352, duas ocultas, saida 9.
        hidden_activation : "relu", "sigmoid" ou "tanh".
        seed : semente para a inicializacao dos pesos (reprodutibilidade).
        dtype : np.float32 (treino, mais rapido) ou np.float64 (grad. check).
        """
        if len(layer_sizes) < 2:
            raise ValueError("layer_sizes precisa ter ao menos entrada e saida.")
        if hidden_activation not in ACTIVATIONS:
            raise ValueError(
                f"Ativacao '{hidden_activation}' invalida. "
                f"Use uma de: {list(ACTIVATIONS)}"
            )

        self.layer_sizes = list(layer_sizes)
        self.hidden_name = hidden_activation
        self.act, self.act_deriv = ACTIVATIONS[hidden_activation]
        self.dtype = dtype

        rng = np.random.default_rng(seed)
        self.W, self.b = [], []
        for fan_in, fan_out in zip(layer_sizes[:-1], layer_sizes[1:]):
            # Inicializacao dependente da ativacao para manter a variancia dos
            # sinais estavel ao longo da profundidade:
            #   He   (sqrt(2/fan_in))  -> bom para ReLU
            #   Xavier (sqrt(1/fan_in)) -> bom para sigmoid / tanh
            if hidden_activation == "relu":
                scale = np.sqrt(2.0 / fan_in)
            else:
                scale = np.sqrt(1.0 / fan_in)
            W = (rng.standard_normal((fan_in, fan_out)) * scale).astype(dtype)
            b = np.zeros((1, fan_out), dtype=dtype)
            self.W.append(W)
            self.b.append(b)

    # ------------------------------------------------------------------ #
    # Utilidades
    # ------------------------------------------------------------------ #
    @property
    def num_layers(self):
        return len(self.W)

    def parameters(self):
        """Retorna a lista plana de parametros: [W0, b0, W1, b1, ...].

        Sao os objetos reais (referencias), para que o otimizador atualize
        os pesos in-place.
        """
        params = []
        for Wi, bi in zip(self.W, self.b):
            params.append(Wi)
            params.append(bi)
        return params

    # ------------------------------------------------------------------ #
    # Forward
    # ------------------------------------------------------------------ #
    def forward(self, X):
        """Propagacao direta.

        Retorna (probs, cache), onde `probs` (N, C) e a saida do softmax e
        `cache` guarda as ativacoes/pre-ativacoes necessarias ao backprop.
        """
        a = X.astype(self.dtype, copy=False)
        cache = {"a": [a], "z": []}
        L = self.num_layers
        for i in range(L):
            z = a @ self.W[i] + self.b[i]
            cache["z"].append(z)
            if i < L - 1:
                a = self.act(z)            # camadas ocultas
            else:
                a = softmax(z)             # camada de saida (multi-classe)
            cache["a"].append(a)
        return a, cache

    def loss(self, probs, y_onehot):
        """Entropia cruzada media (mesma usada no gradient checking)."""
        return cross_entropy(probs, y_onehot)

    # ------------------------------------------------------------------ #
    # Backward (backpropagation)
    # ------------------------------------------------------------------ #
    def backward(self, cache, y_onehot):
        """Backpropagation. Retorna os gradientes na mesma ordem de
        parameters(): [dW0, db0, dW1, db1, ...].

        Aplica a regra da cadeia em formato matricial:
            dz_L   = (softmax - y) / N                (saida: softmax + CE)
            dW_i   = a_{i-1}^T @ dz_i
            db_i   = soma_linhas(dz_i)
            da_{i-1} = dz_i @ W_i^T
            dz_{i-1} = da_{i-1} * f'(z_{i-1})         (ativacao oculta)
        """
        L = self.num_layers
        n = y_onehot.shape[0]
        grads = [None] * (2 * L)

        # Gradiente na saida: combina Softmax + Entropia Cruzada (= (p - y)/N).
        dz = (cache["a"][-1] - y_onehot.astype(self.dtype)) / n

        for i in reversed(range(L)):
            a_prev = cache["a"][i]                       # ativacao da camada anterior
            grads[2 * i] = a_prev.T @ dz                 # dW_i
            grads[2 * i + 1] = np.sum(dz, axis=0, keepdims=True)  # db_i
            if i > 0:
                da_prev = dz @ self.W[i].T               # propaga para tras
                dz = da_prev * self.act_deriv(cache["z"][i - 1])
        return grads

    # ------------------------------------------------------------------ #
    # Inferencia
    # ------------------------------------------------------------------ #
    def predict_proba(self, X, batch_size=2048):
        """Probabilidades por classe, processando em lotes (economiza memoria)."""
        outs = []
        for start in range(0, X.shape[0], batch_size):
            probs, _ = self.forward(X[start:start + batch_size])
            outs.append(probs)
        return np.concatenate(outs, axis=0)

    def predict(self, X, batch_size=2048):
        """Classe prevista (argmax das probabilidades)."""
        return np.argmax(self.predict_proba(X, batch_size), axis=1)

    # ------------------------------------------------------------------ #
    # Persistencia
    # ------------------------------------------------------------------ #
    def save(self, path, extra=None):
        """Salva pesos e metadados em um arquivo .npz."""
        data = {}
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            data[f"W{i}"] = W
            data[f"b{i}"] = b
        data["layer_sizes"] = np.array(self.layer_sizes)
        data["hidden_activation"] = np.array(self.hidden_name)
        if extra:
            for k, v in extra.items():
                data[f"extra__{k}"] = v
        np.savez(path, **data)

    @classmethod
    def load(cls, path):
        """Carrega uma MLP a partir de um arquivo .npz salvo por save()."""
        d = np.load(path, allow_pickle=True)
        layer_sizes = d["layer_sizes"].tolist()
        hidden = str(d["hidden_activation"])
        model = cls(layer_sizes, hidden_activation=hidden)
        for i in range(model.num_layers):
            model.W[i] = d[f"W{i}"]
            model.b[i] = d[f"b{i}"]
        return model
