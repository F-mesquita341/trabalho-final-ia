"""Modelos pré-treinados (transfer learning) para a Etapa 3.

Carrega backbones do `torchvision.models` pré-treinados na ImageNet, troca a
cabeça (classificador) para as 9 classes do PathMNIST e permite dois regimes:

  - **feature_extraction**: backbone congelado (requires_grad=False); treina-se
    apenas a cabeça. Como o backbone não muda, dá para PRÉ-COMPUTAR as features
    uma única vez (ver `src/engine.extract_features`) e treinar a cabeça muito
    rápido — é o que fazemos na prática.
  - **finetune**: backbone treinável; ajusta-se a rede inteira (lr menor).

Para uniformizar arquiteturas diferentes, substituímos a cabeça original por
`nn.Identity()` (o backbone passa a devolver o vetor de features "pooled") e
colocamos uma cabeça nova `Linear(feat_dim -> num_classes)`. Assim o mesmo
código de treino serve para ResNet, EfficientNet, MobileNet, ViT e Swin.

Pré-processamento: estes pesos esperam imagens 224x224 normalizadas com
média/desvio da ImageNet — exatamente o que `src/torch_data.py` produz.
"""

import torch.nn as nn
from torchvision import models

# nome -> (construtor, enum de pesos). `.DEFAULT` = melhores pesos disponíveis.
_MODELS = {
    "resnet50":           (models.resnet50,           models.ResNet50_Weights),
    "efficientnet_b0":    (models.efficientnet_b0,    models.EfficientNet_B0_Weights),
    "mobilenet_v3_large": (models.mobilenet_v3_large, models.MobileNet_V3_Large_Weights),
    "vit_b_16":           (models.vit_b_16,           models.ViT_B_16_Weights),
    "swin_t":             (models.swin_t,             models.Swin_T_Weights),
}

# "Família" de cada modelo (para a discussão comparativa do relatório).
FAMILY = {
    "resnet50": "ResNet (CNN)",
    "efficientnet_b0": "EfficientNet (CNN)",
    "mobilenet_v3_large": "MobileNet (CNN)",
    "vit_b_16": "Vision Transformer",
    "swin_t": "Swin Transformer",
}


def available_models():
    return list(_MODELS.keys())


def _replace_head_with_identity(model, name):
    """Troca a cabeça original por Identity e devolve a dimensão das features.

    Cada arquitetura guarda o classificador em um atributo diferente.
    """
    if name.startswith("resnet"):                     # model.fc = Linear(2048, 1000)
        feat_dim = model.fc.in_features
        model.fc = nn.Identity()
    elif name.startswith("efficientnet"):             # classifier = [Dropout, Linear]
        feat_dim = model.classifier[-1].in_features
        model.classifier = nn.Identity()
    elif name.startswith("mobilenet_v3"):             # classifier = [Lin, HSwish, Drop, Lin]
        feat_dim = model.classifier[0].in_features    # features "pooled" = 960
        model.classifier = nn.Identity()
    elif name.startswith("vit_"):                     # heads = Sequential(head=Linear)
        feat_dim = model.heads.head.in_features
        model.heads = nn.Identity()
    elif name.startswith("swin"):                     # model.head = Linear(768, 1000)
        feat_dim = model.head.in_features
        model.head = nn.Identity()
    else:
        raise ValueError(f"cabeça desconhecida para '{name}'")
    return feat_dim


class TransferModel(nn.Module):
    """Backbone pré-treinado (cabeça = Identity) + cabeça linear nova.

    `forward` = head(backbone(x)). Mantemos backbone e head separados para
    permitir congelar o backbone e/ou pré-computar features.
    """

    def __init__(self, backbone, feat_dim, num_classes=9, dropout=0.0):
        super().__init__()
        self.backbone = backbone
        self.feat_dim = feat_dim
        if dropout > 0:
            self.head = nn.Sequential(nn.Dropout(dropout),
                                      nn.Linear(feat_dim, num_classes))
        else:
            self.head = nn.Linear(feat_dim, num_classes)

    def forward(self, x):
        return self.head(self.backbone(x))

    def freeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad_(False)

    def unfreeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad_(True)

    def num_trainable(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_pretrained(name, num_classes=9, mode="finetune", dropout=0.0,
                     pretrained=True):
    """Cria um TransferModel.

    Parâmetros
    ----------
    name : 'resnet50' | 'efficientnet_b0' | 'mobilenet_v3_large' | 'vit_b_16' | 'swin_t'
    mode : 'feature_extraction' (backbone congelado) | 'finetune' (tudo treinável)
    """
    if name not in _MODELS:
        raise ValueError(f"modelo '{name}' não suportado: {available_models()}")
    if mode not in ("feature_extraction", "finetune"):
        raise ValueError("mode deve ser 'feature_extraction' ou 'finetune'")

    ctor, weights_enum = _MODELS[name]
    weights = weights_enum.DEFAULT if pretrained else None
    backbone = ctor(weights=weights)
    feat_dim = _replace_head_with_identity(backbone, name)

    model = TransferModel(backbone, feat_dim, num_classes=num_classes,
                          dropout=dropout)
    if mode == "feature_extraction":
        model.freeze_backbone()
    return model
