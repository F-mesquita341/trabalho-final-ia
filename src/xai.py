"""Explicabilidade (XAI) para a Etapa 4.

Tudo implementado com *hooks* do PyTorch (sem bibliotecas externas de XAI):

  - **Feature maps:** ativações das primeiras camadas convolucionais
    (`get_activations`), para ver o que diferentes filtros aprendem.
  - **Grad-CAM:** mapa de calor da importância espacial para a classe alvo
    (`grad_cam`), na última camada convolucional.
  - **Attention Rollout (bônus):** agrega a atenção de todas as camadas do
    Vision Transformer (`attention_rollout`), para contrastar "onde o ViT olha"
    com "onde a CNN olha" (Grad-CAM).

Mais utilitários para selecionar os casos exigidos pelo enunciado (acertos de
alta confiança, erros grosseiros e o "acerto por sorte" com atenção fora do
tecido) e para medir quanta atenção cai no fundo (não-tecido) da lâmina H&E.
"""

import numpy as np
import torch
import torch.nn.functional as F


# ------------------------------------------------------------------ #
# Feature maps
# ------------------------------------------------------------------ #
def get_activations(model, x, layers):
    """Roda um forward e devolve {nome: ativação (Tensor CPU)} dos módulos dados.

    `layers`: dict {nome: módulo}. Usa forward hooks (sem gradiente).
    """
    acts, handles = {}, []

    def make_hook(name):
        def hook(_m, _inp, out):
            acts[name] = out.detach().float().cpu()
        return hook

    for name, module in layers.items():
        handles.append(module.register_forward_hook(make_hook(name)))
    was_training = model.training
    model.eval()
    with torch.no_grad():
        model(x)
    for h in handles:
        h.remove()
    if was_training:
        model.train()
    return acts


def feature_map_layers(model, arch):
    """Camadas convolucionais iniciais para visualizar, por arquitetura."""
    if arch == "resnet50":            # TransferModel(backbone=resnet50)
        b = model.backbone
        return {"conv1 (7x7)": b.conv1, "layer1": b.layer1, "layer2": b.layer2}
    if arch == "cnn_autoral":         # SmallCNN
        # features[i] = i-ésimo bloco conv (Conv-BN-ReLU-Conv-BN-ReLU-MaxPool)
        return {"bloco 1": model.features[0], "bloco 2": model.features[1],
                "bloco 3": model.features[2]}
    raise ValueError(f"arquitetura desconhecida: {arch}")


# ------------------------------------------------------------------ #
# Grad-CAM
# ------------------------------------------------------------------ #
def gradcam_target_layer(model, arch):
    """Última camada convolucional (alvo padrão do Grad-CAM)."""
    if arch == "resnet50":
        return model.backbone.layer4          # saída (B, 2048, 7, 7)
    if arch == "cnn_autoral":
        return model.features[-1]             # último bloco conv
    raise ValueError(f"arquitetura desconhecida: {arch}")


def grad_cam(model, x, target_class, target_layer):
    """Grad-CAM para uma imagem.

    x: (1, 3, H, W) no mesmo device do modelo. Devolve heatmap (H, W) em [0, 1].
    Precisa de gradientes — roda em fp32, sem autocast.
    """
    model.eval()
    store = {}

    def fwd_hook(_m, _inp, out):
        store["act"] = out

    def bwd_hook(_m, _gin, gout):
        store["grad"] = gout[0]

    h1 = target_layer.register_forward_hook(fwd_hook)
    h2 = target_layer.register_full_backward_hook(bwd_hook)

    logits = model(x)
    model.zero_grad(set_to_none=True)
    logits[0, target_class].backward()

    act = store["act"][0]                      # (C, h, w)
    grad = store["grad"][0]                     # (C, h, w)
    weights = grad.mean(dim=(1, 2))             # (C,) GAP dos gradientes
    cam = F.relu((weights[:, None, None] * act).sum(0))   # (h, w)
    cam = cam / (cam.max() + 1e-8)
    cam = F.interpolate(cam[None, None], size=x.shape[2:], mode="bilinear",
                        align_corners=False)[0, 0]
    h1.remove()
    h2.remove()
    return cam.detach().float().cpu().numpy()


# ------------------------------------------------------------------ #
# Attention Rollout (Vision Transformer) — bônus
# ------------------------------------------------------------------ #
def attention_rollout(vit_model, x, head_fusion="mean", add_residual=True):
    """Attention rollout para o ViT-B/16 (TransferModel com backbone vit_b_16).

    Captura a atenção de cada bloco (forçando need_weights=True via hooks),
    agrega entre camadas (com conexão residual) e devolve o heatmap (H, W) da
    atenção do token CLS sobre os patches, em [0, 1].
    """
    vit = vit_model.backbone
    blocks = vit.encoder.layers
    attn_maps = []

    def pre_hook(_module, args, kwargs):
        kwargs["need_weights"] = True
        kwargs["average_attn_weights"] = (head_fusion == "mean")
        return args, kwargs

    def fwd_hook(_module, _args, _kwargs, output):
        w = output[1]                          # (B, L, S) com média das cabeças
        attn_maps.append(w.detach().float().cpu())

    handles = []
    for blk in blocks:
        mha = blk.self_attention
        handles.append(mha.register_forward_pre_hook(pre_hook, with_kwargs=True))
        handles.append(mha.register_forward_hook(fwd_hook, with_kwargs=True))

    vit_model.eval()
    with torch.no_grad():
        vit_model(x)
    for h in handles:
        h.remove()

    n_tokens = attn_maps[0].shape[-1]
    result = torch.eye(n_tokens)
    for attn in attn_maps:
        a = attn[0]                            # (S, S)
        if add_residual:
            a = a + torch.eye(n_tokens)
            a = a / a.sum(dim=-1, keepdim=True)
        result = a @ result
    # atenção do CLS (linha 0) para os patches (colunas 1:)
    mask = result[0, 1:]
    side = int(round(mask.numel() ** 0.5))     # 14 para ViT-B/16 @224
    mask = mask.reshape(side, side)
    mask = mask / (mask.max() + 1e-8)
    mask = F.interpolate(mask[None, None], size=x.shape[2:], mode="bilinear",
                         align_corners=False)[0, 0]
    return mask.numpy()


# ------------------------------------------------------------------ #
# Seleção de casos e métricas auxiliares
# ------------------------------------------------------------------ #
@torch.no_grad()
def collect_predictions(model, loader, device, amp=True):
    """Roda a validação e devolve array estruturado por amostra:
    (idx_global, verdadeiro, predito, confianca). A ordem segue o dataset
    (loader sem shuffle), então idx_global indexa o dataset diretamente.
    """
    model.eval()
    use_amp = amp and device.type == "cuda"
    out, off = [], 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.view(-1)
        with torch.autocast("cuda", enabled=use_amp):
            logits = model(x)
        prob = logits.softmax(1).float().cpu()
        conf, pred = prob.max(1)
        for i in range(x.size(0)):
            out.append((off + i, int(y[i]), int(pred[i]), float(conf[i])))
        off += x.size(0)
    return np.array(out, dtype=[("idx", int), ("true", int),
                                ("pred", int), ("conf", float)])


def tissue_mask(img_hwc, white_thr=0.80):
    """Máscara booleana de TECIDO (True = tecido) numa imagem H&E em [0,1].

    O fundo da lâmina é quase branco; consideramos fundo os pixels com os três
    canais altos (claros). Tecido = o complemento.
    """
    light = img_hwc.min(axis=2) > white_thr     # pixel claro em todos os canais
    return ~light


def background_attention(cam, img_hwc, white_thr=0.80):
    """Fração da 'energia' do Grad-CAM que cai FORA do tecido (no fundo).

    Valor alto sugere atenção em região errada (candidato a 'acerto por sorte').
    """
    tissue = tissue_mask(img_hwc, white_thr)
    total = cam.sum() + 1e-8
    return float(cam[~tissue].sum() / total)
