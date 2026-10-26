"""Original retrieval annealing and gate warmup, indexed by completed updates."""


def schedule(policy, step, steps):
    if policy == 'hard':
        return 'hard', 1.0
    if policy != 'anneal':
        raise ValueError('retrieval must be hard or anneal')
    fraction = step / max(steps - 1, 1)
    if fraction < 0.25:
        return 'dense', 0.0
    if fraction < 0.5:
        return 'mixed', (fraction - 0.25) / 0.25
    return 'hard', 1.0


def gate_warmup(policy, step, steps, enabled=True):
    return bool(enabled and policy == 'learned' and step / max(steps, 1) < 0.25)
