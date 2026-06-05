"""MLP em PyTorch, *idêntica* à da Etapa 1 (Etapa 2 - validação do NumPy).

Objetivo: replicar exatamente a MLP feita do zero em NumPy e mostrar que ambas
convergem de forma praticamente igual com os mesmos dados, hiperparâmetros e
seed (diferença de acurácia ≤ 2 p.p. ao final de 20 épocas).

Por que as duas são equivalentes:
  - Mesma arquitetura: Linear(2352,512)-ReLU-Linear(512,256)-ReLU-Linear(256,9).
  - Mesma perda: nn.CrossEntropyLoss = log_softmax + NLL = softmax + entropia
    cruzada (igual à da Etapa 1), redução 'mean'.
  - Mesmo otimizador: torch.optim.SGD(lr, momentum) é MATEMATICAMENTE igual ao
    nosso SGDMomentum. PyTorch guarda b_t = μ·b_{t-1} + g e faz p -= lr·b_t.
    Definindo v_t := lr·b_t, vem v_t = μ·v_{t-1} + lr·g e p -= v_t — exatamente
    a fórmula da Etapa 1 (v_t = β·v_{t-1} + η·∇W ; W -= v_t).

Para a comparação mais justa possível, copiamos os pesos iniciais da MLP NumPy
para a de PyTorch e usamos a MESMA ordem de mini-batches (mesma seed de
embaralhamento). Assim as curvas quase se sobrepõem.
"""

import time

import numpy as np
import torch
import torch.nn as nn


def get_device():
    """Retorna 'cuda' se a GPU estiver disponível, senão 'cpu'."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class TorchMLP(nn.Module):
    """MLP densa equivalente à da Etapa 1.

    A saída são logits (sem softmax) porque nn.CrossEntropyLoss já aplica o
    log_softmax internamente de forma numericamente estável.
    """

    def __init__(self, layer_sizes, hidden_activation="relu"):
        super().__init__()
        acts = {"relu": nn.ReLU, "sigmoid": nn.Sigmoid, "tanh": nn.Tanh}
        if hidden_activation not in acts:
            raise ValueError(f"ativacao invalida: {hidden_activation}")
        act_layer = acts[hidden_activation]

        layers = []
        for i in range(len(layer_sizes) - 1):
            layers.append(nn.Linear(layer_sizes[i], layer_sizes[i + 1]))
            if i < len(layer_sizes) - 2:        # ativação só nas ocultas
                layers.append(act_layer())
        self.net = nn.Sequential(*layers)
        self.layer_sizes = list(layer_sizes)
        self.hidden_activation = hidden_activation

    def forward(self, x):
        return self.net(x)

    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def load_numpy_weights(self, np_mlp):
        """Copia os pesos iniciais de uma MLP NumPy (src.mlp.MLP).

        NumPy guarda W com shape (fan_in, fan_out); o nn.Linear usa
        (fan_out, fan_in), por isso transpomos. O bias vira vetor 1-D.
        """
        linears = [m for m in self.net if isinstance(m, nn.Linear)]
        assert len(linears) == len(np_mlp.W), "arquiteturas diferentes"
        for lin, W, b in zip(linears, np_mlp.W, np_mlp.b):
            lin.weight.copy_(torch.from_numpy(W.T.copy()).float())
            lin.bias.copy_(torch.from_numpy(b.reshape(-1).copy()).float())


@torch.no_grad()
def evaluate_torch(model, X, y, device, batch_size=2048):
    """(loss_média, acurácia) em um conjunto, processando em lotes."""
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    total_loss, correct, n = 0.0, 0, X.shape[0]
    Xt = torch.as_tensor(X, dtype=torch.float32)
    yt = torch.as_tensor(np.asarray(y).reshape(-1), dtype=torch.long)
    for start in range(0, n, batch_size):
        xb = Xt[start:start + batch_size].to(device)
        yb = yt[start:start + batch_size].to(device)
        logits = model(xb)
        total_loss += criterion(logits, yb).item()
        correct += (logits.argmax(1) == yb).sum().item()
    return total_loss / n, correct / n


def train_torch(model, data, epochs=20, batch_size=128, lr=0.02, momentum=0.9,
                lr_decay=1.0, seed=42, device=None, verbose=True):
    """Treina a MLP de PyTorch espelhando exatamente o loop da Etapa 1.

    Usa a MESMA estratégia de embaralhamento (np.random.default_rng(seed)) do
    src.train.train, de modo que a ordem dos mini-batches seja idêntica à da
    versão NumPy quando a mesma seed é usada.
    """
    device = device or get_device()
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)

    X_train = torch.as_tensor(data["X_train"], dtype=torch.float32)
    y_train = torch.as_tensor(np.asarray(data["y_train"]).reshape(-1),
                              dtype=torch.long)
    rng = np.random.default_rng(seed)
    n = X_train.shape[0]

    history = {"epoch": [], "train_loss": [], "train_acc": [],
               "val_loss": [], "val_acc": [], "time_s": []}

    if verbose:
        print(f"[PyTorch] device={device} | batch={batch_size} | lr={lr} | "
              f"momentum={momentum} | epocas={epochs}")

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        idx = np.arange(n)
        rng.shuffle(idx)                       # mesma sequência da versão NumPy
        run_loss, run_correct, seen = 0.0, 0, 0

        for start in range(0, n, batch_size):
            sel = idx[start:start + batch_size]
            xb = X_train[sel].to(device)
            yb = y_train[sel].to(device)

            optimizer.zero_grad()
            logits = model(xb)                 # forward
            loss = criterion(logits, yb)       # softmax + entropia cruzada
            loss.backward()                    # autograd (backprop)
            optimizer.step()                   # SGD + Momentum

            run_loss += loss.item() * xb.shape[0]
            run_correct += (logits.argmax(1) == yb).sum().item()
            seen += xb.shape[0]

        train_loss = run_loss / seen
        train_acc = run_correct / seen
        val_loss, val_acc = evaluate_torch(model, data["X_val"], data["y_val"],
                                            device)
        dt = time.time() - t0

        for k, v in zip(history, [epoch, train_loss, train_acc,
                                  val_loss, val_acc, dt]):
            history[k].append(v)

        if verbose:
            print(f"Epoca {epoch:02d}/{epochs} | "
                  f"train_loss={train_loss:.4f} acc={train_acc:.4f} | "
                  f"val_loss={val_loss:.4f} acc={val_acc:.4f} | {dt:.1f}s")

        for g in optimizer.param_groups:       # decaimento da lr (espelha NumPy)
            g["lr"] *= lr_decay

    return history
