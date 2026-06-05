"""CNN autoral para o PathMNIST 224x224 (Etapa 3).

Arquitetura convolucional feita do zero (sem pré-treino), atendendo aos
requisitos do enunciado: **>= 3 blocos convolucionais, com pooling e dropout**.

Cada bloco = [Conv 3x3 -> BatchNorm -> ReLU] x2 -> MaxPool(2), dobrando a
profundidade e reduzindo a resolução pela metade. Após os blocos, um
AdaptiveAvgPool reduz a dimensão espacial a 1x1 (robusto ao tamanho de entrada),
seguido de Dropout e uma camada totalmente conectada para as 9 classes.

Projetada para ser leve (treina rápido na RTX 4070), servindo tanto de baseline
convolucional quanto de "cobaia" para o estudo de otimizadores x learning rates.
"""

import torch.nn as nn


class SmallCNN(nn.Module):
    """CNN convolucional autoral (>=3 blocos, pooling, dropout)."""

    def __init__(self, num_classes=9, in_channels=3, widths=(32, 64, 128, 256),
                 dropout=0.5):
        super().__init__()
        self.widths = tuple(widths)
        self.dropout = dropout

        def conv_block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
                nn.Conv2d(cout, cout, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),                      # H,W -> H/2, W/2
            )

        blocks = []
        c = in_channels
        for w in self.widths:
            blocks.append(conv_block(c, w))
            c = w
        self.features = nn.Sequential(*blocks)        # 224 -> 224/2**len(widths)
        self.pool = nn.AdaptiveAvgPool2d(1)           # -> (N, c, 1, 1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(c, num_classes),                # logits (sem softmax)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)

    def num_parameters(self):
        """Número de parâmetros treináveis."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_cnn(num_classes=9, **kwargs):
    """Atalho para instanciar a CNN autoral."""
    return SmallCNN(num_classes=num_classes, **kwargs)
