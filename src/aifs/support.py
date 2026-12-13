"""Post-solver support controls, including the historical empty-support repair."""


def control_support(current, proposed, q, c, w, config, ops):
    proposed = ops.array(proposed)
    if proposed.shape != current.shape or not ops.finite(proposed):
        raise ValueError("Solver returned malformed/nonfinite support")
    if not bool(((proposed == 0) | (proposed == 1)).all()):
        raise ValueError("Solver must return binary support")
    cap = config.max_support_changes
    if config.max_support_change_ratio is not None:
        cap = max(1, int(int(current.sum()) * config.max_support_change_ratio))
    remaining = ops.indices(current != proposed)
    if cap is None or len(remaining) <= cap:
        accepted = ops.copy(proposed)
    else:
        accepted = ops.copy(current)
        diagonal = ops.diag(q)
        for _ in range(cap):
            if len(remaining) == 0:
                break
            direction = proposed[remaining] - accepted[remaining]
            delta = (
                direction * (c[remaining] + (q @ accepted)[remaining])
                + 0.5 * direction**2 * diagonal[remaining]
            )
            position = ops.argmin(delta)
            if float(delta[position]) >= 0:
                break
            index = int(remaining[position])
            accepted[index] = proposed[index]
            remaining = remaining[remaining != index]
    if int(accepted.sum()) == 0:
        count = config.target_k if config.selection == "card" else 1
        chosen = ops.argsort(ops.norm_rows(w))[-max(1, min(count, len(accepted))) :]
        accepted[chosen] = 1.0
    return accepted
