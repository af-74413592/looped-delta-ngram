"""Replicated memory writers across native expert owners.

The frozen native backbone supplies expert collectives. Each owner keeps its
own sparse memory. Writer gradients are reduced once across the explicitly
supplied owner/data group, after adjoint flush and before clipping/AdamW.
"""
from dataclasses import dataclass
import torch
import torch.distributed as dist


@dataclass(frozen=True)
class DistributedTopology:
    expert_parallel_size: int = 1
    owner_group: object = None
    expert_group: object = None

    def validate(self):
        if type(self.expert_parallel_size) is not int or self.expert_parallel_size not in (1, 4):
            raise ValueError('supported expert parallel sizes are one and four')
        if not dist.is_initialized():
            if self.expert_parallel_size != 1 or self.owner_group is not None or self.expert_group is not None:
                raise ValueError('parallel groups require an initialized process group')
            return self
        if dist.get_world_size() % self.expert_parallel_size:
            raise ValueError('world size must be divisible by expert parallel size')
        if dist.get_rank(self.owner_group) < 0:
            raise ValueError('this rank must belong to its owner group')
        if (self.expert_parallel_size > 1 or self.expert_group is not None) and (
                dist.get_rank(self.expert_group) < 0
                or dist.get_world_size(self.expert_group) != self.expert_parallel_size):
            raise ValueError('supply the native expert group matching the expert parallel size')
        return self

    def contract(self):
        """Checkpoint the rank and actual group membership, never group handles."""
        self.validate()
        initialized = dist.is_initialized()
        rank = dist.get_rank() if initialized else 0
        world = dist.get_world_size() if initialized else 1

        def ranks(group):
            return list(range(world)) if group is None else list(dist.get_process_group_ranks(group))

        return {
            'schema': 'qwen38_owner_gradient_topology',
            'expert_parallel_size': self.expert_parallel_size,
            'global_rank': rank,
            'world_size': world,
            'expert_group_ranks': ranks(self.expert_group) if self.expert_parallel_size > 1 or self.expert_group is not None else [rank],
            'owner_group_ranks': ranks(self.owner_group),
            'gradient_reduction': 'global_target_weighted_mean_after_history_backward',
        }

    def validate_plan(self, plan, backward, *, backend=None):
        """Check collective call order before entering the frozen expert model.

        Native expert dispatch accepts different token counts but every rank
        must enter matching forward/backward calls. A launcher must align the
        owner schedule; unsupported empty expert lanes fail before dispatch.
        """
        self.validate()
        if self.expert_parallel_size == 1:
            return
        from .schedule import QueryBlock, ready_waves
        signature = []
        histories = {item.id: [] for item in plan.trajectories}
        for wave in ready_waves(plan):
            queries = [item for item in wave if isinstance(item.block, QueryBlock)]
            writes = [item.block for item in wave if not isinstance(item.block, QueryBlock)]
            signature.append((tuple((len(item.block.input_ids)>1, item.block.target_count>0,
                                      tuple(histories[item.owner_id])) for item in queries), len(writes)))
            for item in wave:
                histories[item.owner_id].append('query' if isinstance(item.block, QueryBlock) else 'write')
        # Policies determine pruning and can therefore change whether the
        # frozen reader has an autograd path at all. Owner labels and token
        # counts may differ; the shared writer/policy must not.
        from dataclasses import asdict, is_dataclass
        policy = getattr(backend, 'policy', None)
        policy = asdict(policy) if is_dataclass(policy) else None
        local = (type(backward).__name__, getattr(backward, 'query_batch_size', None), signature, policy)
        peers = [None] * self.expert_parallel_size
        dist.all_gather_object(peers, local, group=self.expert_group)
        if any(peer != local for peer in peers):
            raise ValueError('expert owners must align source/query and backward schedules')
        if any(not nonempty or not targets for queries, _ in signature for nonempty, targets, _ in queries):
            raise ValueError('empty expert query lanes need a native zero-work schedule before dispatch')

    def validate_query_graph(self, requires_grad):
        """Reject unequal backward participation before a native query forward.

        A frozen reader fed by an empty/pruned or detached bank has no backward
        graph. Its peers must not enter expert backward collectives alone.
        The backend calls this for every query after binding its reader view.
        """
        self.validate()
        if type(requires_grad) is not bool:
            raise TypeError('reader graph participation must be a boolean')
        if self.expert_parallel_size == 1:
            return
        peers = [None] * self.expert_parallel_size
        dist.all_gather_object(peers, requires_grad, group=self.expert_group)
        if any(peer != requires_grad for peer in peers):
            raise ValueError('expert queries must align reader backward participation')

    def reduce(self, parameters, local_target_count):
        """Convert local mean-loss gradients to the global target-weighted mean.

        Owners with no target tokens still join every collective. A parameter
        unused on all owners retains grad=None, preserving AdamW semantics.
        """
        self.validate()
        if type(local_target_count) is not int or local_target_count < 0:
            raise ValueError('target count must be a nonnegative integer')
        if not dist.is_initialized():
            return local_target_count
        parameters = tuple(parameters)
        if not parameters:
            raise ValueError('writer reduction requires explicit parameters')
        shapes = [(tuple(p.shape), str(p.dtype), p.requires_grad) for p in parameters]
        peers = [None] * dist.get_world_size(self.owner_group)
        dist.all_gather_object(peers, shapes, group=self.owner_group)
        if any(peer != shapes for peer in peers):
            raise ValueError('all owners must reduce the same ordered writer parameters')
        device = parameters[0].device
        counts = torch.tensor(local_target_count, device=device, dtype=torch.int64)
        dist.all_reduce(counts, group=self.owner_group)
        total = int(counts.item())
        present = torch.tensor([int(p.grad is not None) for p in parameters], device=device, dtype=torch.int64)
        dist.all_reduce(present, group=self.owner_group)
        for parameter, used in zip(parameters, present.tolist()):
            if not used:
                continue
            grad = torch.zeros_like(parameter) if parameter.grad is None else parameter.grad
            if grad.is_sparse:
                raise ValueError('memory writers require dense gradients')
            grad.mul_(local_target_count)
            dist.all_reduce(grad, group=self.owner_group)
            if total:
                grad.div_(total)
            parameter.grad = grad
        return total


def run_distributed_update(plan, backend, optimizer, *, topology, backward, clip_norm=1.):
    """Execute one owner-local trajectory with collective writer optimization."""
    from .schedule import run_optimizer_update
    if not isinstance(topology, DistributedTopology):
        raise TypeError('distributed updates require an explicit DistributedTopology')
    bound = getattr(backend, 'topology', None)
    if bound is not None and (not isinstance(bound, DistributedTopology) or bound.contract() != topology.contract()):
        raise ValueError('backend and optimizer update topologies differ')
    topology.validate_plan(plan, backward, backend=backend)
    return run_optimizer_update(plan, backend, optimizer, backward=backward,
                                clip_norm=clip_norm, gradient_reducer=topology.reduce)
