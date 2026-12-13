"""Keep predictive loss, continuous L2 and support penalties explicitly separate."""


def loss(x, y, w, b, s, config, ops):
    z = x @ (w * s[:, None]) + b
    if config.task == "regression":
        return float(0.5 * ops.mean(ops.sum((z - y) ** 2, axis=1)))
    selected = z[ops.arange(len(x)), y]
    if ops.torch:
        return float((ops.torch.logsumexp(z, dim=1) - selected).mean())
    from scipy.special import logsumexp

    return float((logsumexp(z, axis=1) - selected).mean())


def selection_penalty(s, config):
    k = int(s.sum())
    return (
        config.penalty * k
        if config.selection == "penalty"
        else config.cardinality_strength * (k - config.target_k) ** 2
    )


def regularize_qubo(q, c, s, config):
    if config.selection == "penalty":
        c = c + config.penalty
    else:
        q = q + 2 * config.cardinality_strength
        c = c - 2 * config.cardinality_strength * config.target_k
    return q, c + config.trust_region_penalty * (1 - 2 * s)


def objective(x, y, w, b, s, config, ops):
    # Continuous fits apply L2; checkpoint selection uses loss + support penalty.
    return loss(x, y, w, b, s, config, ops) + selection_penalty(s, config)
