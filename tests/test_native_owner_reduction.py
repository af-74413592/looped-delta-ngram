"""Real four-process CPU collective test for uneven owner contributions."""
from datetime import timedelta
import json
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from looped_delta_ngram.qwen38.mean_slot.distributed import DistributedTopology


def worker(rank, rendezvous, destination):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=4, timeout=timedelta(seconds=90))
    try:
        p=torch.nn.Parameter(torch.tensor([.4,.6]))
        unused=torch.nn.Parameter(torch.tensor([2.]))
        if rank:
            ((rank+1)*p.square().sum()).backward()
        topology=DistributedTopology(expert_parallel_size=4)
        from looped_delta_ngram.qwen38.mean_slot.schedule import UpdatePlan, Trajectory, WriteBlock, QueryBlock
        from looped_delta_ngram.qwen38.mean_slot.adjoint import DirectBackward
        plan=UpdatePlan('qa',(Trajectory('owner',(WriteBlock((0,)),QueryBlock((0,1),(-100,1))),'world'),))
        topology.validate_plan(plan,DirectBackward())
        inconsistent=plan if rank else UpdatePlan('qa',(Trajectory('owner',(WriteBlock((0,)),),'world'),))
        try:
            topology.validate_plan(inconsistent,DirectBackward())
        except ValueError as error:
            assert 'align' in str(error)
        else:
            raise AssertionError('unaligned expert schedules must fail before model dispatch')
        assert topology.reduce([p,unused],rank)==6
        torch.testing.assert_close(p.grad,2*p.detach()*20/6,atol=1e-7,rtol=1e-7)
        assert unused.grad is None
        optimizer=torch.optim.AdamW([p,unused],lr=.001,weight_decay=.01)
        optimizer.step()
        received=[torch.empty_like(p) for _ in range(4)]
        dist.all_gather(received,p.detach())
        assert all(torch.equal(p,v) for v in received)
        assert unused.item()==2.
        from pathlib import Path
        (Path(destination)/f'owner-{rank}.json').write_text(json.dumps({'rank':rank,'parameters':p.tolist(),'targets':6}))
    finally:
        dist.destroy_process_group()


def test_four_owner_target_weighted_gradient_reduction(tmp_path):
    rendezvous=(tmp_path/'rendezvous').as_uri()
    mp.spawn(worker,args=(rendezvous,str(tmp_path)),nprocs=4,join=True)
    assert len(list(tmp_path.glob('owner-*.json')))==4
