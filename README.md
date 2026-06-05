# Trabalho Final IA — Do NumPy ao Estado da Arte em Visão Computacional
### Classificação de Tecidos Histopatológicos com PathMNIST

Repositório do Trabalho Final da disciplina de **Inteligência Artificial**
(UNICATÓLICA). O projeto percorre o caminho que vai da implementação manual de
uma rede neural em NumPy até modelos de última geração (CNNs e Vision
Transformers) aplicados ao dataset **PathMNIST** (MedMNIST v2).

> **Status atual:** Etapa 1 (NumPy) · Etapa 2 (Pipeline PyTorch) ·
> Etapa 3 (CNNs, ViT e Transfer Learning) · Etapa 4 (XAI) ·
> Etapa 5 (Desafio Final — **95,5% de acurácia no teste**).

---

## Autores

| Nome | Matrícula |
|------|-----------|
| Wheverson de Abreu Lima | 2023010523 |
| Felipe Mesquita Pinto | 2023010541 |
| Francisco Nogueira de Lima Junior | 2023010460 |
| Derick de Oliveira Paiva | 2023010543 |

---

## Dataset

**PathMNIST** (coleção MedMNIST v2) — patches histopatológicos de câncer
colorretal corados em H&E, **9 classes**, RGB.

| Split | Imagens |
|-------|---------|
| Treino | 89.996 |
| Validação | 10.004 |
| Teste | 7.180 |

A divisão oficial treino/validação/teste é **respeitada** (sem remistura). O
conjunto de **teste não é utilizado na Etapa 1** — ele fica reservado para o
fim do projeto (Seção 4.5 do enunciado).

Na Etapa 1, conforme a dica do enunciado, usamos a resolução **28×28** com as
imagens **achatadas** (flatten). Como o PathMNIST é RGB, cada imagem 28×28×3
vira um vetor de **2352 dimensões** (mantemos os 3 canais para não descartar a
informação de cor da coloração H&E).

O download é automático (via pacote `medmnist`) para a pasta `data/` na
primeira execução (~206 MB).

---

## Etapa 1 — O que foi implementado (somente NumPy)

Rede **MLP** construída **exclusivamente com NumPy** (nenhum framework de deep
learning é usado nesta etapa):

- **Arquitetura flexível** — qualquer número de camadas e neurônios
  (`src/mlp.py`).
- **Ativações** com derivadas — ReLU, Sigmoid e Tanh (`src/activations.py`).
- **Softmax** numericamente estável na saída (deslocamento pelo máximo antes do
  `exp`) + **Entropia Cruzada** (`src/losses.py`).
- **Forward e Backpropagation** em formato matricial (`src/mlp.py`).
- **SGD com Momentum do zero**, demonstrando o acúmulo de velocidade
  (`src/optimizers.py`):

  ```
  v_t = β · v_{t-1} + η · ∇W
  W   = W − v_t
  ```

- **Gradient checking** (validação numérica obrigatória) comparando o gradiente
  analítico com a diferença central `(f(W+ε) − f(W−ε)) / (2ε)`
  (`src/gradient_check.py`). Erro relativo obtido **< 1e-5**.

### Resultados (Etapa 1)

| Item | Resultado |
|------|-----------|
| Gradient checking (ReLU / Sigmoid / Tanh) | erro relativo ≈ **1e-10** (≪ 1e-5) |
| Arquitetura | MLP `[2352, 512, 256, 9]`, ReLU, ~1,3 M parâmetros |
| Hiperparâmetros | `lr=0.02`, `lr_decay=0.97`, `momentum=0.9`, `batch=128`, 25 épocas |
| **Acurácia de validação (melhor)** | **≈ 0,69** |

> Baseline honesto a partir de **pixels achatados** (sem convolução nem
> pré-treino). Taxas de aprendizado maiores (`lr ≥ 0.05`) faziam o Momentum
> divergir perto do mínimo; `lr=0.02` ficou estável. O ganho de performance é
> objetivo das etapas seguintes.

---

## Etapa 2 — Pipeline de Dados e Validação em PyTorch

- **Validação do NumPy:** MLP idêntica em PyTorch (`src/torch_mlp.py`). Usando os
  mesmos dados/hiperparâmetros/seed (e copiando os pesos iniciais), as curvas de
  NumPy e PyTorch praticamente se sobrepõem — diferença de acurácia **≪ 2 p.p.**
  ao final de 20 épocas (`src/equivalence.py`). Isso confirma que o
  forward/backprop manuais da Etapa 1 estavam corretos.
  - Detalhe importante: `torch.optim.SGD(lr, momentum)` é **matematicamente
    idêntico** ao nosso `SGDMomentum`, e `nn.CrossEntropyLoss` = softmax +
    entropia cruzada — por isso a equivalência é exata a menos de arredondamento.
- **Pipeline 224×224** (`src/torch_data.py`): `torchvision.transforms` com
  conversão RGB → `ToTensor` → `Normalize` (média/desvio da ImageNet), e
  DataLoaders com `batch_size`/`num_workers`/`shuffle` justificados.
  - **Memória (16 GB RAM):** o `pathmnist_224.npz` é **comprimido**, então o
    `mmap_mode='r'` do medmnist **não economiza RAM** (descomprime ~13,5 GB do
    treino para a memória). Solução: `prepare_native_mmap()` extrai cada split
    para um `.npy` avulso (sem compressão) **uma vez**; esses `.npy` são
    memory-mapeáveis de verdade (RAM ~0, lê 1 imagem por vez do disco). É o
    caminho usado a partir da Etapa 3.
- **Impacto da normalização (conclusão honesta):** para treino **do zero** no
  PathMNIST, a normalização ImageNet **não melhora** a acurácia (os pixels brutos
  já são bem escalonados) — seu papel essencial é a **compatibilidade com os
  backbones pré-treinados** da Etapa 3.

> **GPU:** a Etapa 2 já roda em CUDA. Instalamos a build `torch==2.12.0+cu126`
> (compatível com a RTX 4070 / CUDA 12.6). Veja o comando em `requirements.txt`.
>
> **Dados 224×224:** o arquivo nativo `pathmnist_224.npz` (12,63 GB, MD5 ok) foi
> baixado via `medmnist` (`size=224`). Rode `prepare_native_mmap()` uma vez para
> extrair os `.npy` memory-mapeáveis (≈16 GB de disco). O `build_dataset` então
> prefere, nesta ordem: (1) `.npy` mmap → (2) npz nativo → (3) 28→224. Sem o
> nativo, tudo funciona no fallback 28→224 (mesmo código).

---

## Etapa 3 — CNNs, Vision Transformers e Transfer Learning

Cinco modelos no PathMNIST 224×224, todos com **AMP** (mixed precision, para
caber nos 8 GB da RTX 4070). Código em `src/cnn.py` (CNN autoral), `src/transfer.py`
(backbones pré-treinados), `src/engine.py` (loop de treino) e `src/experiments.py`
(orquestrador). Reproduzível com `python -m src.experiments` (ou `--dry`).

**Estudo otimizador × learning rate** (CNN autoral): AdamW é robusto; SGD desaba
com lr baixo. Melhor configuração: **AdamW lr=1e-3**.

**Comparação (acurácia de _validação_):**

| Modelo | Família | Feat. Extr. | Fine-tuning | Params | VRAM (FT) |
|--------|---------|:---:|:---:|---:|---:|
| CNN autoral | — (do zero) | — | **0,9967** | 1,2 M | 3,5 GB |
| ResNet50 | ResNet | 0,9732 | **0,9990** | 23,5 M | 3,2 GB |
| EfficientNet-B0 | EfficientNet | 0,9738 | 0,9986 | 4,0 M | 3,0 GB |
| MobileNetV3 | MobileNet | 0,9707 | 0,9957 | 3,0 M | 1,5 GB |
| ViT-B/16 | Transformer | **0,9811** | 0,9953 | 85,8 M | 3,6 GB |

- **Fine-tuning > feature extraction** em todos (margem pequena: features ImageNet
  já são fortes).
- **CNN × ViT:** o ViT-B/16 é o **mais caro** (≈86 M params, ~3,6 GB, treino mais
  lento) e **não vence** as CNNs no fine-tuning; **MobileNetV3/EfficientNet-B0**
  dão o melhor custo-benefício.
- A **CNN autoral do zero** (1,2 M params) já é competitiva.

> **Métricas são de validação (otimistas).** No PathMNIST,
> **treino + validação = 100k patches das mesmas lâminas** (NCT-CRC-HE-100K), o
> que infla a acurácia de validação. A medida honesta vem do **conjunto de teste**
> (CRC-VAL-HE-7K, pacientes diferentes), usado **uma única vez na Etapa 5** —
> onde se espera ~90–95%. Aqui a validação serve para **comparar** os modelos.

Análise completa (tabelas, curvas, trade-off CNN×ViT, matriz de confusão):
`notebooks/etapa3.ipynb`.

---

## Etapa 4 — Explicabilidade (XAI)

Abrimos o melhor modelo (**ResNet50 FT**) com técnicas de interpretabilidade,
todas em `src/xai.py` (apenas *hooks* do PyTorch, sem dependência extra).
Notebook: `notebooks/etapa4.ipynb`.

- **Feature Maps** — ativações das primeiras camadas convolucionais (ResNet50 e
  CNN autoral): confirmam a hierarquia *bordas/cores/texturas → padrões teciduais*.
- **Grad-CAM** (validação) — **5 acertos de alta confiança**, **5 erros
  grosseiros** e **1 "acerto por sorte"** (predição certa, mas **99% da atenção
  no fundo** da lâmina).
- **Discussão clínica** — nos acertos, a atenção recai sobre estruturas
  histológicas relevantes; os erros ocorrem entre tecidos parecidos; o "acerto
  por sorte" mostra que **acurácia alta ≠ raciocínio correto** (alerta clínico).
- **Bônus — Attention Rollout (ViT-B/16)** — contraste **CNN (foco local) × ViT
  (atenção global)** nas mesmas imagens.

---

## Etapa 5 — Desafio Final (modelo final + teste)

Modelo final: **ResNet50 fine-tuning** com a receita de máxima performance
(`src/final_model.py`, reproduzível com `python -m src.final_model`):
**augmentation forte + MixUp(α=0.2) + Label Smoothing(0.1) + Dropout(0.2) +
Weight Decay(5e-4) + LR Cosine com warmup**, 20 épocas.

| Categoria (enunciado) | Escolha |
|----------------------|---------|
| Data Augmentation | MixUp + flips H/V + rotação + color jitter leve + RandomResizedCrop |
| LR Scheduler | Cosine Annealing + Warmup |
| Regularização | Dropout + Weight Decay + Label Smoothing + best-by-val |
| Tuning | grid SGD/AdamW×lr (E3) + afinação da receita (E5) |

> Justificativa da augmentation: **evitamos RandAugment/AutoAugment de propósito**
> (distorções geométricas/cromáticas agressivas descaracterizam o H&E); o **MixUp**
> é *histology-safe* (mistura no espaço de rótulos, não na geometria).

**Resultado honesto (conjunto de teste, usado UMA vez):**

| | Acurácia |
|---|---|
| Validação (otimista) | 0,9991 |
| **Teste (com TTA)** | **0,9554** |

- O **gap validação→teste (~4,4 p.p.)** confirma o viés do PathMNIST (train+val
  compartilham lâminas; o teste tem pacientes diferentes). **Reportamos o teste**
  como performance final.
- **~95,5% no teste fica acima do baseline ResNet-50 da literatura (~91%)**; o
  **TTA** somou ~0,2 p.p.
- **Disciplina metodológica:** todo ajuste/seleção na validação; o teste foi
  avaliado **uma única vez** pelo script (que salva as predições), e o
  `notebooks/etapa5.ipynb` apenas **lê** esses resultados (curvas, comparação
  val×teste, **matriz de confusão 9×9 no teste**).

---

## Estrutura do repositório

```
trabalho-final-ia/
├── README.md
├── requirements.txt
├── data/                      # PathMNIST (.npz) — baixado automaticamente
├── checkpoints/               # pesos do melhor modelo + logs de treino (CSV)
├── notebooks/
│   ├── etapa1.ipynb           # demonstração da Etapa 1 (NumPy)
│   ├── etapa2.ipynb           # demonstração da Etapa 2 (PyTorch)
│   ├── etapa3.ipynb           # análise da Etapa 3 (CNNs, ViT, transfer)
│   ├── etapa4.ipynb           # XAI da Etapa 4 (Feature Maps, Grad-CAM, ViT)
│   └── etapa5.ipynb           # Desafio Final (modelo final + teste)
└── src/
    ├── activations.py         # ReLU, Sigmoid, Tanh (+ derivadas)
    ├── losses.py              # softmax estável + entropia cruzada
    ├── optimizers.py          # SGD com Momentum (do zero)
    ├── mlp.py                 # a MLP NumPy: forward / backpropagation
    ├── data.py                # carregamento do PathMNIST achatado
    ├── gradient_check.py      # validação numérica do gradiente
    ├── train.py               # loop de treino + avaliação (NumPy)
    ├── utils.py               # seeds e métricas
    ├── torch_mlp.py           # [E2] MLP idêntica em PyTorch + treino
    ├── equivalence.py         # [E2] comparação NumPy x PyTorch
    ├── torch_data.py          # [E2] pipeline 224 (transforms + DataLoaders)
    ├── cnn.py                 # [E3] CNN autoral (≥3 blocos conv)
    ├── transfer.py            # [E3] backbones pré-treinados (CNNs + ViT)
    ├── engine.py              # [E3/E5] loop de treino (AMP, MixUp, schedulers)
    ├── experiments.py         # [E3] orquestrador (estudo opt×lr + comparação)
    ├── xai.py                 # [E4] feature maps, Grad-CAM, attention rollout
    └── final_model.py         # [E5] receita final + avaliação única no teste
```

---

## Como rodar

Pré-requisito: ambiente Python já configurado (ver `requirements.txt`).
Neste projeto usamos um virtualenv em `venv/`.

```bash
# --- Ambiente (uma vez) ---
python -m venv venv
venv\Scripts\activate                # Windows
pip install -r requirements.txt

# --- Etapa 1: MLP do zero (NumPy) ---
python -m src.train --epochs 25 --lr 0.02 --lr-decay 0.97 --hidden 512,256 --activation relu
#   demonstração: notebooks/etapa1.ipynb

# --- Etapa 2: validação em PyTorch + pipeline 224 ---
#   demonstrada no notebook: notebooks/etapa2.ipynb
#   (equivalência NumPy x PyTorch + transforms/DataLoaders 224)

# --- Dados 224 nativos (uma vez; usados pelas Etapas 3 e 5) ---
python -c "from src.torch_data import prepare_native_mmap; prepare_native_mmap()"

# --- Etapa 3: CNNs, ViT e transfer learning ---
python -m src.experiments            # treina/compara todos os modelos (~3-4 h na RTX 4070)
python -m src.experiments --dry      # validação rápida em subconjuntos
#   análise: notebooks/etapa3.ipynb

# --- Etapa 4: explicabilidade (XAI) ---
#   demonstrada no notebook: notebooks/etapa4.ipynb
#   (Feature Maps, Grad-CAM e Attention Rollout)

# --- Etapa 5: modelo final + avaliação no teste (uma única vez) ---
python -m src.final_model            # treino + avaliação no teste com TTA
python -m src.final_model --dry      # validação rápida em subconjuntos
#   análise: notebooks/etapa5.ipynb

# Obs.: os notebooks etapa1..5.ipynb já vêm executados; reabra com: jupyter lab notebooks/
```

O treino salva (em `checkpoints/`):
- **Etapa 1:** `etapa1_mlp_best.npz` (melhor MLP) + `etapa1_treino_log.csv`;
- **Etapa 3:** `etapa3_resultados.csv`, `etapa3_log.csv` e os pesos `etapa3_<modelo>.pt`;
- **Etapa 5:** `etapa5_final.pt`, `etapa5_log.csv` e `etapa5_test_results.npz`
  (predições do teste, geradas uma única vez).

---

## Reprodutibilidade

- **Seed:** `42` via `src/utils.set_seed`, que fixa `random` (stdlib), `numpy`
  e — a partir da Etapa 2 — também o **PyTorch** (`torch.manual_seed` +
  `cuda.manual_seed_all`), tornando reprodutíveis a inicialização de pesos, o
  dropout e o shuffle dos DataLoaders.
  - Para **determinismo bit-a-bit na GPU** seria preciso ainda
    `torch.backends.cudnn.deterministic = True` (desliga o autotuning do cuDNN e
    deixa o treino mais lento) — não forçamos isso por desempenho.
- **Versões:** ver `requirements.txt`. GPU usada **a partir da Etapa 2** com
  `torch==2.12.0+cu126` / `torchvision==0.27.0+cu126` (CUDA 12.6) e **AMP**
  (mixed precision) nas Etapas 3 e 5 para caber nos 8 GB de VRAM.
- **Logs de treino** salvos em CSV (`checkpoints/*.csv`) para reconstruir as
  curvas e tabelas do relatório.

### Hardware utilizado

| Componente | Especificação |
|------------|---------------|
| CPU | Intel Core i7-14700HX (2.10 GHz) |
| RAM | 16 GB |
| GPU | NVIDIA GeForce RTX 4070 Laptop (8 GB VRAM) |
| SO | Windows 11 Home Single Language |
| Python | 3.12.10 |
| PyTorch | 2.12.0+cu126 (CUDA 12.6) — Etapas 2–5 |

> A Etapa 1 roda inteiramente em **CPU** (apenas NumPy); a **GPU** (CUDA + AMP)
> passa a ser usada **a partir da Etapa 2**.

---

## Declaração de uso de IA generativa

Este trabalho utilizou a IA generativa Claude (Anthropic) como assistente na
implementação e depuração do código, na documentação e no apoio à análise dos
resultados. Todo o conteúdo foi revisado, executado e validado pelos autores,
que assumem integral responsabilidade pelo código, pelos resultados e pelas
interpretações apresentados.

> **Autores:**
> Wheverson de Abreu Lima (2023010523) ·
> Felipe Mesquita Pinto (2023010541) ·
> Francisco Nogueira de Lima Junior (2023010460) ·
> Derick de Oliveira Paiva (2023010543)
