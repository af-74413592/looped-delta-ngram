"""Frozen-backbone generation with optional query-only expert lookup."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import torch
from ...common.scoring import score_row, summarize_outputs
from .checkpoint import load_checkpoint
from .expert import attach_expert, ExpertCodes


@torch.no_grad()
def evaluate_worlds(runner, worlds, plan=None, *, max_new_tokens=256, output=None):
    if max_new_tokens != 256:
        raise ValueError('formal evaluation uses 256 generated tokens')
    indexed = {world['id']:world for world in worlds}
    items = (plan['items'] if plan is not None else
             [dict(world_id=w['id'],question_id=q['id'],family=w['family'],kind=q['kind'])
              for w in indexed.values() for q in w['questions']])
    rows=[]
    for item in items:
        world=indexed[item['world_id']]
        # The frozen evaluator reconstructs owner-local memory for each
        # planned question, including adjacent questions in the same world.
        state=runner.write_world(world)
        question=next(q for q in world['questions'] if q['id']==item['question_id'])
        generation=runner.generate_question(state,question['question'],limit=max_new_tokens)
        row={**item,'id':world['id']+'::'+question['id'],
             'stratum':world['family']+'/'+question['kind'],'readout_arm':runner.readout_arm,
             'reference':{key:question[key] for key in ('answer','kind','needs_recall')},
             'generation':generation}
        scores=score_row(row,arm=runner.readout_arm)
        row['score']={key:scores[key] for key in ('strict_answer_correct','lenient_answer_correct','normalized_em')}
        if runner.expert is not None:
            row['expert_misses']=list(runner.expert.misses)
        rows.append(row)
        if output is not None:
            output.write(json.dumps(row,ensure_ascii=False)+'\n')
            output.flush()
    return rows


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--plan',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--expert-fallback',action='store_true')
    parser.add_argument('--expert-mu',type=Path)
    parser.add_argument('--max-new-tokens',type=int,default=256)
    args=parser.parse_args(argv)
    if args.expert_fallback and args.expert_mu is None:
        parser.error('--expert-fallback requires --expert-mu')
    if args.out.exists():parser.error('output directory must be new')
    plan=json.loads(args.plan.read_bytes()) if args.plan else None
    worlds=[json.loads(line) for line in args.data.read_text(encoding='utf8').splitlines() if line.strip()]
    runner,config,contract,receipt=load_checkpoint(args.run,args.checkpoint,device=args.device)
    args.out.mkdir(parents=True)
    try:
        with ExitStack() as stack:
            if args.expert_fallback:
                stack.enter_context(attach_expert(runner,ExpertCodes.load(runner,args.expert_mu)))
            with (args.out/'generations.jsonl').open('x',encoding='utf8') as stream:
                rows=evaluate_worlds(runner,worlds,plan,max_new_tokens=args.max_new_tokens,output=stream)
        summary=summarize_outputs(rows,arm=runner.readout_arm,plan=plan,full_plan=plan is not None)
        (args.out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8')
        (args.out/'protocol.json').write_text(json.dumps(dict(**receipt,method=contract,expert_fallback=args.expert_fallback),indent=2),encoding='utf8')
    finally:
        runner.close()


if __name__=='__main__':
    main()
