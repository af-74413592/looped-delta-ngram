"""Historical recall gate, including the unchanged straight-through derivative."""
import torch

def recall_gate(self, h1_last, gate_value=None):
    """Final-CE-only learned gate; evaluation executes the actual hard path.

    Explicit 0/1 overrides are for invariance tests. Warmup is a training
    condition, so no_grad teacher-forced evaluation also uses the hard gate.
    """
    probability = self.mem.memory_gate(h1_last).reshape(()).sigmoid()
    if gate_value is not None:
        if float(gate_value) not in (0.0, 1.0):
            raise ValueError('explicit recall gate override must be 0 or 1')
        return probability.new_tensor(float(gate_value)), probability, bool(gate_value), 'override'
    policy = getattr(self, 'gate_policy', 'learned')
    if policy not in ('learned', 'always_on', 'question_only'):
        raise ValueError('unknown gate policy')
    if policy == 'question_only':
        active = bool(getattr(self,'turn_recall_allowed',False))
        return probability.new_tensor(float(active)), probability, active, 'controlled_question_only'
    if policy == 'always_on':
        return probability.new_ones(()), probability, True, 'always_on'
    if torch.is_grad_enabled() and getattr(self, 'gate_warmup', False):
        return probability.new_ones(()), probability, True, 'warmup'
    threshold = float(getattr(self, 'gate_threshold', 0.5))
    if not 0.0 <= threshold <= 1.0:
        raise ValueError('gate_threshold must be in [0, 1]')
    active = bool((probability.detach() >= threshold).item())
    hard = probability.new_tensor(float(active))
    gate = (hard - probability).detach() + probability if torch.is_grad_enabled() else hard
    return gate, probability, active, 'learned_st' if torch.is_grad_enabled() else 'learned_hard'
