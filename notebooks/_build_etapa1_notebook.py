"""Gera o notebook notebooks/etapa1.ipynb (demonstracao da Etapa 1).

Construir o notebook por codigo (nbformat) garante um arquivo .ipynb valido e
facil de versionar. Execute:  python notebooks/_build_etapa1_notebook.py
"""

import os
import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "etapa1.ipynb")

# Configuracao escolhida na busca de hiperparametros (ver README/relatorio).
EPOCHS = 25
LR = 0.02
LR_DECAY = 0.97
MOMENTUM = 0.9
BATCH = 128
HIDDEN = "[512, 256]"

nb = nbf.v4.new_notebook()
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


# --------------------------------------------------------------------------- #
md(r"""
# Etapa 1 — Redes Neurais do Zero com NumPy
### Trabalho Final · Inteligência Artificial · PathMNIST

Este notebook demonstra a **Etapa 1** do trabalho: uma rede **MLP** construída
**apenas com NumPy** (sem PyTorch/TensorFlow/Keras), aplicada à classificação
de tecidos histopatológicos do **PathMNIST** (9 classes).

**O que é demonstrado aqui:**

1. Carregamento e exploração do PathMNIST (28×28 achatado → 2352 features).
2. Componentes implementados do zero: ativações + derivadas, softmax estável,
   entropia cruzada, forward/backpropagation e **SGD com Momentum**.
3. **Gradient checking** (validação numérica obrigatória, erro relativo < 1e-5).
4. Treinamento, curvas de perda/acurácia e avaliação na **validação**.
5. Demonstração visual do **acúmulo de velocidade** do Momentum.

> O conjunto de **teste não é usado** nesta etapa (fica reservado para o fim do
> projeto, conforme a regra metodológica do enunciado).
""")

code(r"""
import os, sys
import numpy as np
import matplotlib.pyplot as plt

# Garante que o pacote `src` seja importável a partir da pasta notebooks/.
PROJECT_ROOT = os.path.abspath(os.path.join(os.getcwd(), ".."))
if not os.path.isdir(os.path.join(PROJECT_ROOT, "src")):
    PROJECT_ROOT = os.getcwd()  # caso o notebook seja rodado da raiz
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.utils import set_seed, accuracy, confusion_matrix
from src.data import load_pathmnist, one_hot, NUM_CLASSES, CLASS_NAMES
from src.mlp import MLP
from src.gradient_check import gradient_check
from src.train import train, evaluate

SEED = 42
set_seed(SEED)
print("Seed fixada em:", SEED)
print("Classes (", NUM_CLASSES, "):", CLASS_NAMES)
""")

# --------------------------------------------------------------------------- #
md(r"""
## 1. Dados — PathMNIST (28×28, achatado)

Carregamos os três splits oficiais. As imagens RGB 28×28×3 são achatadas em
vetores de **2352 dimensões** e padronizadas (z-score) usando a média/desvio do
**conjunto de treino** (sem vazamento de informação de validação/teste).
""")

code(r"""
data = load_pathmnist(size=28, standardize=True)
X_train, y_train = data["X_train"], data["y_train"]
X_val,   y_val   = data["X_val"],   data["y_val"]

print("Treino:    ", X_train.shape, "| rótulos:", y_train.shape)
print("Validação: ", X_val.shape,   "| rótulos:", y_val.shape)
print("Teste:     ", data["X_test"].shape, "(reservado — não usado na Etapa 1)")
print("Features por imagem:", X_train.shape[1], "(= 28*28*3)")
""")

code(r"""
# Distribuição de classes no treino
counts = np.bincount(y_train, minlength=NUM_CLASSES)
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
ax[0].bar(range(NUM_CLASSES), counts, color="steelblue")
ax[0].set_xticks(range(NUM_CLASSES))
ax[0].set_title("Distribuição de classes (treino)")
ax[0].set_xlabel("classe"); ax[0].set_ylabel("nº de imagens")

# Uma imagem de exemplo de cada classe (desfazendo o flatten/standardize só p/ ver)
from src.data import load_split
imgs_raw, labels_raw = load_split("train")  # [0,1], sem padronizar
ax[1].axis("off")
ax[1].set_title("Exemplos por classe")
grid = np.ones((28*3 + 8, 28*3 + 8, 3))
positions = [(r, c) for r in range(3) for c in range(3)]
for cls, (r, c) in zip(range(NUM_CLASSES), positions):
    idx = np.where(labels_raw == cls)[0][0]
    img = imgs_raw[idx].reshape(28, 28, 3)
    y0, x0 = r*(28+4), c*(28+4)
    grid[y0:y0+28, x0:x0+28] = img
ax[1].imshow(grid)
plt.tight_layout(); plt.show()
""")

# --------------------------------------------------------------------------- #
md(r"""
## 2. A rede MLP (apenas NumPy)

A arquitetura é flexível. Aqui usamos `[2352, 512, 256, 9]` com ReLU nas
camadas ocultas e Softmax na saída. Os pesos usam inicialização de **He**
(adequada à ReLU).

Componentes implementados do zero (em `src/`):
- `activations.py` — ReLU, Sigmoid, Tanh + derivadas;
- `losses.py` — softmax estável (deslocamento pelo máximo) + entropia cruzada;
- `mlp.py` — `forward()` e `backward()` (backpropagation matricial);
- `optimizers.py` — SGD com Momentum.
""")

code(r"""
in_dim = X_train.shape[1]
model = MLP([in_dim, 512, 256, NUM_CLASSES], hidden_activation="relu", seed=SEED)
print("Arquitetura:", model.layer_sizes, "| ativação oculta:", model.hidden_name)
total_params = sum(p.size for p in model.parameters())
print("Total de parâmetros treináveis:", f"{total_params:,}")
for i, (W, b) in enumerate(zip(model.W, model.b)):
    print(f"  Camada {i}: W{W.shape}  b{b.shape}")
""")

# --------------------------------------------------------------------------- #
md(r"""
## 3. Gradient checking (validação numérica obrigatória)

Comparamos o gradiente **analítico** (do backpropagation) com a aproximação
**numérica** por diferença central:

$$\frac{\partial \mathcal{L}}{\partial W} \approx
\frac{\mathcal{L}(W+\varepsilon) - \mathcal{L}(W-\varepsilon)}{2\varepsilon}$$

O teste roda em **float64** (precisão dupla) num pequeno batch. O critério de
aprovação é **erro relativo < 1e-5**. Verificamos as **três** ativações.
""")

code(r"""
rng = np.random.default_rng(0)
d_demo, C = 64, NUM_CLASSES
X_demo = rng.standard_normal((16, d_demo))
y_demo = rng.integers(0, C, size=16)
Y_demo = one_hot(y_demo, C)

for act in ["relu", "sigmoid", "tanh"]:
    m = MLP([d_demo, 32, 24, C], hidden_activation=act, seed=1, dtype=np.float64)
    rel, _ = gradient_check(m, X_demo, Y_demo, eps=1e-5, num_samples=60, verbose=True)
""")

code(r"""
# Inspeção: piores 8 elementos (analítico vs numérico) para a ReLU
m = MLP([d_demo, 32, 24, C], hidden_activation="relu", seed=1, dtype=np.float64)
rel, results = gradient_check(m, X_demo, Y_demo, eps=1e-5, num_samples=120, verbose=False)
results.sort(key=lambda r: -r[4])
print(f"erro relativo (norma): {rel:.3e}\n")
print(f"{'param':>6} {'elem':>6} {'analítico':>14} {'numérico':>14} {'erro_rel':>10}")
for p_idx, idx, a, n, r in results[:8]:
    print(f"{p_idx:>6} {idx:>6} {a:>14.3e} {n:>14.3e} {r:>10.2e}")
""")

# --------------------------------------------------------------------------- #
md(rf"""
## 4. Treinamento (SGD com Momentum)

Treinamos por **{EPOCHS} épocas**, `batch_size={BATCH}`, `lr={LR}`,
`momentum={MOMENTUM}`, com um **decaimento suave** da taxa de aprendizado
(`lr_decay={LR_DECAY}` por época) que estabiliza a fase final do treino — o
otimizador continua sendo o SGD com Momentum implementado do zero. A cada época
avaliamos na **validação**; o melhor modelo (por acurácia de validação) é salvo
em `checkpoints/`.

> Esta configuração foi escolhida por uma pequena busca de hiperparâmetros:
> taxas maiores (`lr≥0.05`) faziam o Momentum "estourar" (overflow) perto do
> mínimo; `lr=0.02` ficou estável e mais preciso. Em CPU cada época leva poucos
> segundos. O objetivo da Etapa 1 é matemático/algorítmico — a maximização da
> performance vem nas etapas seguintes (CNNs/ViTs com imagens 224×224).
""")

code(rf"""
set_seed(SEED)
model = MLP([in_dim, 512, 256, NUM_CLASSES], hidden_activation="relu", seed=SEED)

ckpt = os.path.join(PROJECT_ROOT, "checkpoints", "etapa1_mlp_best.npz")
logcsv = os.path.join(PROJECT_ROOT, "checkpoints", "etapa1_treino_log.csv")

history = train(model, data, epochs={EPOCHS}, batch_size={BATCH}, lr={LR},
                lr_decay={LR_DECAY}, momentum={MOMENTUM}, seed=SEED,
                log_csv=logcsv, save_best=ckpt)
""")

code(r"""
# Curvas de perda e acurácia
ep = history["epoch"]
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
ax[0].plot(ep, history["train_loss"], "-o", label="treino", ms=3)
ax[0].plot(ep, history["val_loss"], "-o", label="validação", ms=3)
ax[0].set_title("Perda (entropia cruzada)"); ax[0].set_xlabel("época")
ax[0].set_ylabel("loss"); ax[0].legend(); ax[0].grid(alpha=.3)

ax[1].plot(ep, history["train_acc"], "-o", label="treino", ms=3)
ax[1].plot(ep, history["val_acc"], "-o", label="validação", ms=3)
ax[1].set_title("Acurácia"); ax[1].set_xlabel("época")
ax[1].set_ylabel("acc"); ax[1].legend(); ax[1].grid(alpha=.3)
plt.tight_layout(); plt.show()

best = int(np.argmax(history["val_acc"]))
print(f"Melhor acurácia de validação: {history['val_acc'][best]:.4f} "
      f"(época {history['epoch'][best]})")
""")

# --------------------------------------------------------------------------- #
md(r"""
## 5. Avaliação na validação

Matriz de confusão e acurácia por classe no conjunto de **validação**.
""")

code(r"""
val_loss, val_acc = evaluate(model, X_val, y_val)
print(f"val_loss = {val_loss:.4f} | val_acc = {val_acc:.4f}\n")

y_pred = model.predict(X_val)
cm = confusion_matrix(y_val, y_pred, NUM_CLASSES)

fig, ax = plt.subplots(figsize=(7.5, 6.5))
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(NUM_CLASSES)); ax.set_yticks(range(NUM_CLASSES))
ax.set_xticklabels(range(NUM_CLASSES)); ax.set_yticklabels(range(NUM_CLASSES))
ax.set_xlabel("previsto"); ax.set_ylabel("verdadeiro")
ax.set_title("Matriz de confusão (validação)")
thr = cm.max() / 2
for i in range(NUM_CLASSES):
    for j in range(NUM_CLASSES):
        ax.text(j, i, cm[i, j], ha="center", va="center",
                color="white" if cm[i, j] > thr else "black", fontsize=8)
plt.colorbar(im, fraction=0.046); plt.tight_layout(); plt.show()

print("Acurácia por classe:")
per_class = cm.diagonal() / cm.sum(axis=1).clip(min=1)
for c in range(NUM_CLASSES):
    print(f"  {c} {CLASS_NAMES[c]:<35} {per_class[c]:.3f}")
""")

# --------------------------------------------------------------------------- #
md(r"""
## 6. Demonstração do Momentum (acúmulo de velocidade)

Para evidenciar o **acúmulo de velocidade** ($v_t = \beta v_{t-1} + \eta\nabla$),
comparamos SGD puro (`momentum=0`) com SGD+Momentum (`momentum=0.9`) minimizando
uma função quadrática alongada (mal condicionada), onde o Momentum
caracteristicamente acelera a convergência e amortece as oscilações.
""")

code(r"""
from src.optimizers import SGDMomentum

# f(w) = 0.5 * w^T A w, com A diagonal mal condicionada -> gradiente = A w
A = np.array([20.0, 1.0])           # curvaturas bem diferentes
def grad_quad(w):
    return A * w

def run(momentum, steps=60, lr=0.02):
    w = np.array([1.0, 1.0])
    opt = SGDMomentum([w], lr=lr, momentum=momentum)
    traj, vnorm = [w.copy()], [0.0]
    for _ in range(steps):
        g = grad_quad(w)
        opt.step([w], [g])           # atualiza w in-place
        traj.append(w.copy())
        vnorm.append(np.linalg.norm(opt.velocities[0]))
    return np.array(traj), np.array(vnorm)

t0, v0 = run(0.0)
t9, v9 = run(0.9)

fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
ax[0].plot(np.linalg.norm(t0, axis=1), "-o", ms=3, label="SGD (β=0)")
ax[0].plot(np.linalg.norm(t9, axis=1), "-o", ms=3, label="SGD+Momentum (β=0.9)")
ax[0].set_yscale("log"); ax[0].set_title("Distância ao ótimo  ||w||")
ax[0].set_xlabel("passo"); ax[0].legend(); ax[0].grid(alpha=.3)

ax[1].plot(v0, "-o", ms=3, label="β=0 (sem acúmulo)")
ax[1].plot(v9, "-o", ms=3, label="β=0.9 (acúmulo de velocidade)")
ax[1].set_title("Norma da velocidade  ||v_t||")
ax[1].set_xlabel("passo"); ax[1].legend(); ax[1].grid(alpha=.3)
plt.tight_layout(); plt.show()
print("Com Momentum a velocidade se ACUMULA nas direções consistentes,",
      "acelerando a convergência.")
""")

# --------------------------------------------------------------------------- #
md(r"""
## 7. Conclusão da Etapa 1

- Implementamos uma **MLP do zero em NumPy**: forward, backpropagation
  matricial, ativações com derivadas, softmax estável e entropia cruzada.
- O **SGD com Momentum** foi implementado manualmente, com acúmulo de
  velocidade demonstrado.
- O **gradient checking** confirmou a corretude do backpropagation
  (erro relativo **< 1e-5** nas três ativações).
- O modelo aprende de fato o PathMNIST a partir dos pixels achatados, servindo
  de **baseline** para as próximas etapas (PyTorch, CNNs e ViTs com 224×224).

Os pesos do melhor modelo e os logs de treino estão em `checkpoints/`.
""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python",
                   "name": "python3"},
    "language_info": {"name": "python", "version": "3.12"},
}

with open(OUT, "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print("Notebook gerado em:", OUT, "| células:", len(cells))
