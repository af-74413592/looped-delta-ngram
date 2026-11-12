"""Real writer/EMA/budget/read training components on a small CPU source fixture.

The 160/2560 row widths and sixteen native heads are real component interfaces.
Four-dimensional source features, physical-address fixtures, priors, B=12 and
the toy causal reader are not a proposed native recipe or a full-model test.
"""
import copy

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from looped_delta_ngram.train.qwen38.adjoint import (
    AdjointBackward, DirectBackward, MultiTensorAdjointBridge, StreamingAdjointBackward,
)
from looped_delta_ngram.train.qwen38.native_capture import NativeBaseObservation
from looped_delta_ngram.train.qwen38.online import BudgetPopulation, OnlineMemory, OnlinePolicy
from looped_delta_ngram.train.qwen38.schedule import (
    QueryResult, UpdatePlan, make_qa_trajectory, make_raw_trajectory, run_optimizer_update,
)
from looped_delta_ngram.train.qwen38.writer import (
    BankWriterConfig, SourceContextFeatures, TwoBankWriter,
)


CONTRACT = "c" * 64
VOCAB = 8


@pytest.fixture(scope="module", autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def physical_rows(tokens):
    """Fixture global head namespace; each token has one address in each head."""
    return torch.arange(16)[None, :] * 16 + tokens[:, None] + 1


def frozen_base(rows):
    return .01 * rows.float().sin()[..., None] + torch.linspace(-.015, .015, 160)


class ComponentModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.source_embedding = nn.Embedding(VOCAB, 4)
        self.source_embedding.weight.requires_grad_(False)
        self.pool = SourceContextFeatures(input_dim=4, right_window=1)
        config = BankWriterConfig(hidden_dim=6, score_hidden_dim=7,
            target_output_std=.025, score_output_std=.025, score_output_bias=0., cap_mode="none")
        self.writer = TwoBankWriter(feature_dim=self.pool.feature_dim, native_head_dim=2,
            vocab_size=VOCAB, native=config, unigram=config)
        self.reader = nn.Linear(4, VOCAB)
        self.policy = OnlinePolicy(CONTRACT, (BudgetPopulation("joint", ("native", "unigram"), 12.),))


class ComponentBackend:
    """One independent OnlineMemory per trajectory; no native/GPU model loading."""
    def __init__(self, model, *, bridge=None):
        self.model, self.bridge = model, bridge
        self.owners = {}
        self.hidden_leaves, self.history, self.budgets, self.tickets = [], [], [], []
        self.priors = {("native", head * 16 + token + 1): .5
                       for head in range(16) for token in range(VOCAB)}
        self.priors.update({("unigram", token): .5 for token in range(VOCAB)})

    def create_state(self, owner_id):
        self.owners[owner_id] = len(self.owners)
        return OnlineMemory.empty(self.model.policy)

    def _read(self, state_or_view, owner, tokens):
        rows = physical_rows(tokens)
        owners = torch.full((rows.numel(),), owner, dtype=torch.long)
        base = frozen_base(rows)
        native = state_or_view.read_native(owners, rows.flatten(), base.reshape(-1, 160))
        native = native.reshape(len(tokens), 16, 160)
        unigram = state_or_view.read_unigram(torch.full_like(tokens, owner), tokens)
        return native, unigram, base

    def source_batch(self, inputs):
        assert not torch.is_grad_enabled()
        encoded = []
        for item in inputs:
            owner = self.owners[item.owner_id]
            tokens = torch.tensor(item.block.token_ids, dtype=torch.long)
            native, unigram, _ = self._read(item.state, owner, tokens)
            # The detached source encoder reads the actual pre-write m*delta.
            context = native[..., :2].mean((1, 2)) + unigram[:, :2].mean(-1)
            hidden = self.model.source_embedding(tokens) + .05 * context[:, None]
            hidden = hidden + .005 * torch.rand_like(hidden)
            assert not hidden.requires_grad
            mask = torch.ones(1, len(tokens), dtype=torch.bool)
            rows = physical_rows(tokens)[None]
            observation = NativeBaseObservation(
                frozen_base(rows), rows - 1, rows, torch.tensor([owner]), mask, mask,
                torch.float32, "component-fixture", "evidence")
            encoded.append((tokens[None], hidden[None], observation))
        return tuple(encoded)

    def write_batch(self, inputs, encoded):
        assert torch.is_grad_enabled()
        updated = []
        for item, (tokens, hidden, observation) in zip(inputs, encoded):
            owner = self.owners[item.owner_id]
            # Deliberately require gradients on this boundary sentinel: the
            # feature producer must detach H while keeping pool parameters live.
            hidden = hidden.detach().clone().requires_grad_()
            self.hidden_leaves.append(hidden)
            features = self.model.pool(hidden, observation.valid_mask)
            events = self.model.writer(features, observation, tokens, item.state.memory,
                                       owner_ids=torch.tensor([owner]))
            current = item.state.controllers.get((owner, "joint"))
            block_index = 0 if current is None else current.ledger.block_count
            result = item.state.apply_block(events, block_indices={owner: block_index},
                prior_probabilities=self.priors, prior_contract_sha256=CONTRACT)
            state = result.state
            for value in state.reader_payload().values():
                if value.requires_grad:
                    value.retain_grad()
            self.history.append((owner, state))
            self.budgets.extend(result.budgets.values())
            updated.append(state)
        return tuple(updated)

    def query_batch(self, inputs):
        assert torch.is_grad_enabled()
        result = []
        for item in inputs:
            owner = self.owners[item.owner_id]
            payload = None
            if self.bridge is not None:
                ticket = self.bridge.prepare_query(item.state.reader_payload())
                self.tickets.append(ticket)
                payload = ticket.reader_payload
            view = item.state.reader_view(payload)
            # Each query position uses only its own current token, before the
            # ordinary next-token label shift. No target/future token pooling.
            tokens = torch.tensor(item.block.input_ids[:-1], dtype=torch.long)
            native, unigram, base = self._read(view, owner, tokens)
            delta = (native - base).mean(1)
            context = torch.cat((100 * delta[:, :2], 10 * unigram[:, :2]), -1)
            context = context + self.model.source_embedding(tokens)
            logits = self.model.reader(context)
            labels = torch.tensor(item.block.labels[1:], dtype=torch.long)
            loss = F.cross_entropy(logits, labels, ignore_index=-100, reduction="sum")
            result.append(QueryResult(loss, int(labels.ne(-100).sum())))
        return tuple(result)


def component_plans():
    qa = tuple(UpdatePlan("qa", tuple(make_qa_trajectory(
        f"owner:{lane}", [[1, 2, 3, 4], [4, 3, 2, 1]], [1, 2],
        [1 + (lane + update) % 3] * (lane + 1), world_id="same-text-world")
        for lane in range(4))) for update in range(4))
    raw = UpdatePlan("raw", (make_raw_trajectory("raw", [1, 2, 3, 4] * 275),))
    return (*qa, raw)


def assert_close_nested(left, right):
    if isinstance(left, torch.Tensor):
        torch.testing.assert_close(left, right, rtol=6e-5, atol=5e-7)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_close_nested(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            assert_close_nested(a, b)
    else:
        assert left == right


def test_real_two_bank_writer_budget_read_chain_matches_all_backward_recipes():
    torch.manual_seed(289)
    models = {"direct": ComponentModel()}
    models.update({name: copy.deepcopy(models["direct"]) for name in ("adjoint", "streaming")})
    optimizers = {name: torch.optim.Adam(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=.001, weight_decay=.01, foreach=False) for name, model in models.items()}
    for plan in component_plans():
        rng = torch.get_rng_state()
        executions = {}
        for mode, model in models.items():
            torch.set_rng_state(rng)
            bridge = None if mode == "direct" else MultiTensorAdjointBridge()
            backend = ComponentBackend(model, bridge=bridge)
            recipe = (DirectBackward() if mode == "direct" else AdjointBackward(bridge)
                      if mode == "adjoint" else StreamingAdjointBackward(bridge))
            result = run_optimizer_update(plan, backend, optimizers[mode], backward=recipe, clip_norm=.03)
            assert result.optimizer_step_applied and result.gradient_norm > .03
            assert result.execution.target_count == plan.target_count
            assert all(budget.projection.bound for budget in backend.budgets)
            assert all(float(budget.projection.weighted_sum.detach()) <= 12. for budget in backend.budgets)
            assert all(hidden.grad is None for hidden in backend.hidden_leaves)
            assert model.source_embedding.weight.grad is None
            assert model.pool.pool_score.weight.grad is not None
            assert model.pool.pool_score.weight.grad.abs().sum() > 0
            for bank_name in ("native", "unigram"):
                head = getattr(model.writer, bank_name)
                assert head.target[-1].weight.grad.abs().sum() > 0
                assert head.score[-1].weight.grad.abs().sum() > 0
            # The first write remains in the EMA graph after subsequent writes.
            for owner in backend.owners.values():
                first = next(state for found_owner, state in backend.history if found_owner == owner)
                assert first.native.rows.delta.grad is not None
                assert first.native.rows.delta.grad.abs().sum() > 0
                assert first.unigram.rows.delta.grad is not None
                assert first.unigram.rows.delta.grad.abs().sum() > 0
            if bridge is not None:
                assert result.backward_report["history_backward_calls"] == 1
                assert result.backward_report["payloads_with_grad"] == 4 * result.execution.query_blocks
                assert all(ticket.released for ticket in backend.tickets)
            if mode == "streaming":
                assert not result.execution.normalized_loss.requires_grad
                assert result.backward_report["query_backward_calls"] == result.execution.query_blocks
            if plan.kind == "raw":
                assert (result.execution.target_count, result.execution.write_blocks,
                        result.execution.written_tokens) == (588, 8, 1024)
            executions[mode] = result
            if mode == "direct":
                next_rng = torch.get_rng_state()
            else:
                torch.testing.assert_close(torch.get_rng_state(), next_rng, rtol=0, atol=0)
                assert result.gradient_norm == pytest.approx(executions["direct"].gradient_norm, rel=6e-5)
                assert_close_nested(result.execution.loss_sum, executions["direct"].execution.loss_sum)
                assert_close_nested(model.state_dict(), models["direct"].state_dict())
                assert_close_nested(optimizers[mode].state_dict(), optimizers["direct"].state_dict())
                for (left_name, left), (right_name, right) in zip(
                        models["direct"].named_parameters(), model.named_parameters()):
                    assert left_name == right_name
                    if left.grad is None:
                        assert right.grad is None
                    else:
                        assert_close_nested(left.grad, right.grad)
    assert all(int(state["step"]) == 5 for optimizer in optimizers.values() for state in optimizer.state.values())
