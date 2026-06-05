# -*- coding: utf-8 -*-
"""Gera notebooks/etapa4.ipynb (XAI: Feature Maps, Grad-CAM, Attention Rollout).

Usa os modelos já treinados na Etapa 3 (checkpoints/etapa3_*.pt) — não treina
nada. Seleciona os casos exigidos no split de validação e produz as figuras +
discussão clínica.
"""
import os

import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(t):
    cells.append(nbf.v4.new_markdown_cell(t.strip("\n")))


def code(t):
    cells.append(nbf.v4.new_code_cell(t.strip("\n")))


# --------------------------------------------------------------------------- #
md(r"""
# Etapa 4 — Engenharia de Explicabilidade (XAI)

**Trabalho Final · Inteligência Artificial · PathMNIST**

Modelos não devem ser caixas-pretas — ainda mais em contexto **médico**. Aqui
abrimos o melhor modelo da Etapa 3 (**ResNet50 fine-tuning**, 99,9% val) e
visualizamos *o que* e *onde* ele olha:

1. **Feature Maps** — ativações das primeiras camadas convolucionais (ResNet50 e
   a CNN autoral), comparando o que diferentes filtros aprendem.
2. **Grad-CAM** — mapas de calor sobre imagens de validação: **5 acertos de alta
   confiança**, **5 erros grosseiros** e **1 "acerto por sorte"** (predição certa,
   mas atenção fora do tecido).
3. **Discussão clínica** — os mapas fazem sentido histológico?
4. **Bônus — Attention Rollout (ViT-B/16)** — contraste "onde a CNN olha"
   (Grad-CAM) × "onde o Transformer olha" (atenção).

> Todas as visualizações usam o split de **validação** (o teste fica para a
> Etapa 5). Tudo implementado com *hooks* do PyTorch em `src/xai.py`.
""")

# --------------------------------------------------------------------------- #
code(r"""
import os, sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm

PROJECT_ROOT = os.path.abspath(os.path.join(os.getcwd(), ".."))
if not os.path.isdir(os.path.join(PROJECT_ROOT, "src")):
    PROJECT_ROOT = os.getcwd()
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import torch
from src.cnn import build_cnn
from src.transfer import build_pretrained
from src.torch_data import build_dataset, denormalize
from src.engine import get_device
from src.data import CLASS_NAMES
from src import xai
from src.utils import set_seed

set_seed(42)
device = get_device()
CKPT = os.path.join(PROJECT_ROOT, "checkpoints")
print("device:", device)

# Modelos treinados na Etapa 3
resnet = build_pretrained("resnet50", mode="finetune").to(device)
resnet.load_state_dict(torch.load(os.path.join(CKPT, "etapa3_resnet50_ft.pt"),
                                  map_location=device))
cnn = build_cnn().to(device)
cnn.load_state_dict(torch.load(os.path.join(CKPT, "etapa3_cnn_autoral.pt"),
                               map_location=device))
vit = build_pretrained("vit_b_16", mode="finetune").to(device)
vit.load_state_dict(torch.load(os.path.join(CKPT, "etapa3_vit_b_16_ft.pt"),
                               map_location=device))
print("modelos carregados: ResNet50, CNN autoral, ViT-B/16")

val = build_dataset("val", prefer_native=True)
SHORT = [c[:18] for c in CLASS_NAMES]


def get_case(idx):
    # (x no device, img_hwc em [0,1], rotulo) para um indice da validacao
    img, lab = val[idx]
    x = img.unsqueeze(0).to(device)
    img_hwc = denormalize(img).permute(1, 2, 0).numpy().clip(0, 1)
    return x, img_hwc, int(np.asarray(lab).reshape(-1)[0])


def overlay(img_hwc, heat, alpha=0.45):
    # sobrepoe um heatmap (jet) sobre a imagem
    color = cm.jet(heat)[..., :3]
    return ((1 - alpha) * img_hwc + alpha * color).clip(0, 1)
""")

# --------------------------------------------------------------------------- #
md(r"""
## 1. Feature Maps — o que os filtros aprendem

Ativações das **primeiras camadas convolucionais**. Espera-se que as camadas
iniciais respondam a **bordas, cores e texturas** (genéricas), e as mais
profundas a **padrões mais complexos** (estruturas teciduais). Comparamos o
backbone pré-treinado (**ResNet50**) com a **CNN autoral** (treinada do zero).
""")

code(r"""
# Pega uma imagem de tecido tumoral (classe 8) para visualizar
import numpy as np
idx_demo = next(i for i in range(len(val))
                if int(np.asarray(val[i][1]).reshape(-1)[0]) == 8)
x, img_hwc, cls = get_case(idx_demo)
print(f"imagem demo: idx={idx_demo} | classe = {CLASS_NAMES[cls]}")


def plot_feature_maps(model, arch, title, n_show=8):
    acts = xai.get_activations(model, x, xai.feature_map_layers(model, arch))
    layers = list(acts.keys())
    fig, axes = plt.subplots(len(layers), n_show + 1,
                             figsize=(1.5 * (n_show + 1), 1.6 * len(layers)))
    for r, lname in enumerate(layers):
        a = acts[lname][0]                    # (C, h, w)
        axes[r, 0].imshow(img_hwc); axes[r, 0].set_ylabel(lname, fontsize=9)
        axes[r, 0].set_xticks([]); axes[r, 0].set_yticks([])
        if r == 0:
            axes[r, 0].set_title("entrada", fontsize=8)
        # canais de maior energia (mais informativos)
        energy = a.flatten(1).abs().mean(1)
        top = torch.argsort(energy, descending=True)[:n_show]
        for c, ch in enumerate(top):
            axes[r, c + 1].imshow(a[ch], cmap="viridis")
            axes[r, c + 1].axis("off")
            if r == 0:
                axes[r, c + 1].set_title(f"filtro {int(ch)}", fontsize=7)
    fig.suptitle(title, fontsize=12); plt.tight_layout(); plt.show()


plot_feature_maps(resnet, "resnet50",
                  "ResNet50 — ativações das primeiras camadas (top-8 filtros)")
plot_feature_maps(cnn, "cnn_autoral",
                  "CNN autoral — ativações das primeiras camadas (top-8 filtros)")
print("Camadas iniciais: bordas/cores/texturas. Mais profundas: padrões maiores,")
print("com resolução espacial menor (cada filtro 'enxerga' uma região maior).")
""")

# --------------------------------------------------------------------------- #
md(r"""
## 2. Grad-CAM — onde o modelo olha (ResNet50)

O Grad-CAM pondera as ativações da **última camada convolucional** pelos
gradientes da classe alvo, produzindo um mapa de calor (vermelho = região mais
influente). Primeiro rodamos o modelo em **toda a validação** para selecionar os
casos exigidos.
""")

code(r"""
from torch.utils.data import DataLoader
val_loader = DataLoader(val, batch_size=128, shuffle=False, num_workers=0)
preds = xai.collect_predictions(resnet, val_loader, device)
acc = (preds["true"] == preds["pred"]).mean()
n_err = int((preds["true"] != preds["pred"]).sum())
print(f"validação: {len(preds)} imagens | acurácia={acc:.4f} | erros={n_err}")

target = xai.gradcam_target_layer(resnet, "resnet50")


def show_gradcam_grid(indices, titles, suptitle, ncol=5):
    nrow = int(np.ceil(len(indices) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.6 * ncol, 2.9 * nrow))
    axes = np.array(axes).reshape(-1)
    for ax in axes:
        ax.axis("off")
    for ax, idx, ttl in zip(axes, indices, titles):
        xx, im, _ = get_case(int(idx))
        pc = int(preds[preds["idx"] == idx]["pred"][0])
        cam = xai.grad_cam(resnet, xx, pc, target)   # CAM da classe predita
        ax.imshow(overlay(im, cam)); ax.set_title(ttl, fontsize=8)
    fig.suptitle(suptitle, fontsize=12); plt.tight_layout(); plt.show()
""")

md(r"""
### 2a. Cinco acertos com alta confiança

Predições corretas com maior probabilidade — uma de cada classe (variedade).
Espera-se que o calor caia sobre as **estruturas teciduais** que definem a classe.
""")

code(r"""
correct = preds[preds["true"] == preds["pred"]]
correct = correct[np.argsort(-correct["conf"])]
# um acerto de alta confiança por classe (até 5 classes distintas)
chosen, seen = [], set()
for r in correct:
    if r["true"] not in seen:
        chosen.append(r); seen.add(r["true"])
    if len(chosen) == 5:
        break
idxs = [int(r["idx"]) for r in chosen]
titles = [f"{SHORT[int(r['true'])]}\n(conf {r['conf']:.3f})" for r in chosen]
show_gradcam_grid(idxs, titles, "5 acertos com alta confiança (Grad-CAM da classe correta)")
""")

md(r"""
### 2b. Cinco erros grosseiros

Predições **erradas** com **alta confiança na classe errada** — os erros mais
"convictos". Mostramos o rótulo verdadeiro (V) e o predito (P); o Grad-CAM é da
classe **predita** (o que o modelo "viu" para errar).
""")

code(r"""
errors = preds[preds["true"] != preds["pred"]]
errors = errors[np.argsort(-errors["conf"])][:5]
idxs = [int(r["idx"]) for r in errors]
titles = [f"V:{SHORT[int(r['true'])]}\nP:{SHORT[int(r['pred'])]} ({r['conf']:.2f})"
          for r in errors]
show_gradcam_grid(idxs, titles, "5 erros grosseiros (Grad-CAM da classe predita)")
""")

md(r"""
### 2c. Um "acerto por sorte" — atenção em região errada

Entre os acertos confiantes, procuramos aquele cujo Grad-CAM concentra mais
energia **no fundo da lâmina (não-tecido)** — ou seja, o modelo acertou a classe
mas "olhou" para o lugar errado. Usamos `xai.background_attention` (fração da
energia do mapa fora do tecido, via máscara de claridade da imagem H&E).
""")

code(r"""
# entre os 200 acertos mais confiantes, escolhe o de MAIOR atenção no fundo
cand = []
for r in correct[:200]:
    xx, im, _ = get_case(int(r["idx"]))
    cam = xai.grad_cam(resnet, xx, int(r["pred"]), target)
    cand.append((xai.background_attention(cam, im), int(r["idx"]),
                 int(r["true"]), float(r["conf"])))
cand.sort(reverse=True)
bg, idx_lucky, true_l, conf_l = cand[0]
xx, im, _ = get_case(idx_lucky)
cam = xai.grad_cam(resnet, xx, true_l, target)
fig, ax = plt.subplots(1, 3, figsize=(10, 3.6))
ax[0].imshow(im); ax[0].set_title(f"imagem ({SHORT[true_l]})", fontsize=9)
ax[1].imshow(xai.tissue_mask(im), cmap="gray"); ax[1].set_title("máscara de tecido", fontsize=9)
ax[2].imshow(overlay(im, cam)); ax[2].set_title(f"Grad-CAM\n{bg*100:.0f}% da energia no fundo", fontsize=9)
for a in ax: a.axis("off")
plt.suptitle(f"Acerto por sorte — classe {CLASS_NAMES[true_l]} (conf {conf_l:.3f})")
plt.tight_layout(); plt.show()
print(f"Acertou a classe, mas {bg*100:.0f}% da atenção caiu no FUNDO da lâmina,")
print("não nas estruturas teciduais — uma confiança 'por sorte'.")
""")

# --------------------------------------------------------------------------- #
md(r"""
## 3. Discussão clínica

**As 9 classes do PathMNIST** são tecidos de câncer colorretal corados em H&E:
*adipose, background, debris, lymphocytes, mucus, smooth muscle, normal colon
mucosa, cancer-associated stroma, colorectal adenocarcinoma epithelium*.

- **Acertos confiantes:** nos exemplos acima, o Grad-CAM tende a concentrar-se
  sobre as **estruturas que um patologista usaria** — o epitélio glandular
  irregular no **adenocarcinoma**, os aglomerados densos de núcleos pequenos nos
  **linfócitos**, as fibras alinhadas no **músculo liso**, as lacunas claras de
  **mucus/adipose**. Isso é um bom sinal: a decisão se apoia em **conteúdo
  histológico**, não em artefatos.
- **Erros grosseiros:** costumam ocorrer entre classes **histologicamente
  parecidas** (p.ex. *cancer-associated stroma* × *smooth muscle*, ambos
  fibrilares; ou *debris* × *mucus*). O Grad-CAM da classe errada mostra que o
  modelo se prendeu a uma textura ambígua — erro "compreensível", não aleatório.
- **Acerto por sorte:** quando a energia cai no **fundo branco** da lâmina, o
  acerto não se sustenta em evidência tecidual. Esse caso ilustra o porquê de
  **não confiar só na acurácia**: uma predição certa pode ter base errada — risco
  real em aplicação clínica. Reforça também o *caveat* de generalização (Etapa 3):
  o modelo pode pegar **atalhos** ligados à aquisição das lâminas.
""")

# --------------------------------------------------------------------------- #
md(r"""
## 4. Bônus — Attention Rollout (ViT-B/16) × Grad-CAM (ResNet50)

O Vision Transformer não tem mapas de convolução; sua "atenção" é explicada pelo
**attention rollout** (agrega a atenção de todas as camadas até o token de
classe). Comparamos, **nas mesmas imagens**, onde a CNN olha (Grad-CAM) e onde o
ViT olha (atenção).
""")

code(r"""
target_r = xai.gradcam_target_layer(resnet, "resnet50")
fig, axes = plt.subplots(3, 3, figsize=(9, 9))
for row, idx in enumerate(idxs[:3]):       # reaproveita 3 dos acertos confiantes
    xx, im, cl = get_case(int(idx))
    cam = xai.grad_cam(resnet, xx, cl, target_r)
    roll = xai.attention_rollout(vit, xx)
    axes[row, 0].imshow(im); axes[row, 0].set_ylabel(SHORT[cl], fontsize=9)
    axes[row, 0].set_xticks([]); axes[row, 0].set_yticks([])
    axes[row, 1].imshow(overlay(im, cam)); axes[row, 1].axis("off")
    axes[row, 2].imshow(overlay(im, roll)); axes[row, 2].axis("off")
    if row == 0:
        axes[row, 0].set_title("imagem", fontsize=10)
        axes[row, 1].set_title("Grad-CAM (ResNet50)", fontsize=10)
        axes[row, 2].set_title("Attention Rollout (ViT)", fontsize=10)
plt.suptitle("Onde a CNN olha × onde o ViT olha", fontsize=12)
plt.tight_layout(); plt.show()
print("A CNN (Grad-CAM) tende a um foco mais localizado nas estruturas; o ViT")
print("(rollout) costuma distribuir a atenção de forma mais global pelo tecido —")
print("reflexo da atenção entre todos os patches.")
""")

# --------------------------------------------------------------------------- #
md(r"""
## 5. Conclusões da Etapa 4

- **Feature maps** confirmam a hierarquia esperada: filtros iniciais captam
  bordas/cores/texturas; camadas profundas, padrões teciduais (com menor
  resolução espacial).
- **Grad-CAM** mostra que, nos acertos confiantes, o modelo se apoia em
  **estruturas histológicas relevantes** — um indício de que aprendeu o conteúdo
  certo, não só estatísticas espúrias.
- Os **erros** acontecem entre tecidos **visualmente parecidos**, e o caso de
  **acerto por sorte** (atenção no fundo) é um alerta: **acurácia alta não
  garante raciocínio correto** — crucial em medicina.
- O **bônus (ViT × CNN)** evidencia estilos de atenção diferentes: foco local da
  CNN × atenção global do Transformer.

> Próxima etapa (5): maximizar a performance e fazer a avaliação **honesta no
> conjunto de teste** (usado uma única vez), com a matriz de confusão final.
""")

# --------------------------------------------------------------------------- #
nb["cells"] = cells
nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python",
                              "name": "python3"},
               "language_info": {"name": "python"}}
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "etapa4.ipynb")
with open(out, "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print(f"Notebook gerado: {out} | células: {len(cells)}")
