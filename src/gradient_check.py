"""Validacao numerica do gradiente (gradient checking) - Etapa 1.

Exigencia do enunciado: comparar o gradiente analitico (obtido pelo
backpropagation) com a aproximacao numerica por diferencas centrais

        df/dW ~= ( f(W + eps) - f(W - eps) ) / (2 * eps)

em pelo menos uma camada, esperando diferenca relativa < 1e-5.

Observacoes praticas:
  - Use o modelo em float64 (dtype=np.float64) para que o erro de
    arredondamento nao domine; em float32 o teste nao atinge 1e-5.
  - eps ~ 1e-5 e um bom compromisso entre erro de truncamento (~eps^2) e erro
    de arredondamento (~1/eps).
"""

import numpy as np


def relative_error(a, b, tiny=1e-12):
    """Erro relativo entre dois escalares/arrays: |a-b| / max(|a|+|b|, tiny)."""
    return np.abs(a - b) / np.maximum(np.abs(a) + np.abs(b), tiny)


def gradient_check(model, X, y_onehot, eps=1e-5, num_samples=25, seed=0,
                   layers=None, verbose=True):
    """Compara gradiente analitico x numerico em parametros amostrados.

    Parametros
    ----------
    model : MLP (recomendado dtype=np.float64).
    X, y_onehot : um pequeno batch para o teste.
    eps : passo da diferenca central.
    num_samples : quantos parametros amostrar por tensor de parametro.
    layers : lista opcional de indices de parametro a checar
             (em parameters(): 0=W0, 1=b0, 2=W1, ...). None = todos.
    Retorna
    -------
    (rel_error, results) onde:
        rel_error : erro relativo agregado (baseado em norma, estilo CS231n)
            ||g_analitico - g_numerico|| / (||g_analitico|| + ||g_numerico||).
            E a metrica de veredito (< 1e-5 = aprovado). E robusta porque nao
            estoura para gradientes proximos de zero (onde o erro relativo
            elemento-a-elemento amplifica ruido de arredondamento).
        results : lista de tuplas
            (param_idx, elem_idx, analitico, numerico, erro_relativo_elemento).
    """
    # 1) Gradiente analitico (uma unica passada de forward + backward).
    probs, cache = model.forward(X)
    analytic = model.backward(cache, y_onehot)
    params = model.parameters()

    rng = np.random.default_rng(seed)
    results = []
    a_vals, n_vals = [], []

    param_indices = range(len(params)) if layers is None else layers
    for p_idx in param_indices:
        param = params[p_idx]
        grad = analytic[p_idx]
        size = param.size
        k = min(num_samples, size)
        elem_idxs = rng.choice(size, size=k, replace=False)

        for idx in elem_idxs:
            # 2) Aproximacao numerica por diferenca central neste elemento.
            #    Usamos .flat para escrever no array original com seguranca.
            orig = param.flat[idx]

            param.flat[idx] = orig + eps
            loss_plus = model.loss(model.forward(X)[0], y_onehot)

            param.flat[idx] = orig - eps
            loss_minus = model.loss(model.forward(X)[0], y_onehot)

            param.flat[idx] = orig          # restaura o valor original
            numeric = (loss_plus - loss_minus) / (2.0 * eps)

            analytic_val = grad.flat[idx]
            rel = float(relative_error(analytic_val, numeric))
            a_vals.append(analytic_val)
            n_vals.append(numeric)
            results.append((p_idx, int(idx), float(analytic_val),
                            float(numeric), rel))

    a_vals = np.asarray(a_vals)
    n_vals = np.asarray(n_vals)
    denom = np.linalg.norm(a_vals) + np.linalg.norm(n_vals)
    rel_error = float(np.linalg.norm(a_vals - n_vals) / max(denom, 1e-12))
    max_rel = max((r[4] for r in results), default=0.0)

    if verbose:
        status = "APROVADO (< 1e-5)" if rel_error < 1e-5 else "REPROVADO (>= 1e-5)"
        print(f"Gradient checking | elementos testados: {len(results)} | "
              f"erro relativo (norma): {rel_error:.3e} -> {status}")
        print(f"  (erro relativo maximo elemento-a-elemento: {max_rel:.3e})")

    return rel_error, results
