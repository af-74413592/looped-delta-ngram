import math
import torch

def gradient_values(loss, parameters, *, retain_graph=False):
    if not bool(torch.isfinite(loss)):
        raise RuntimeError('nonfinite training loss')
    if not loss.requires_grad:
        return [None]*len(parameters), 0.
    gradients = torch.autograd.grad(loss, parameters, retain_graph=retain_graph, allow_unused=True)
    squared = [g.detach().float().square().sum() for g in gradients if g is not None]
    norm = float(torch.stack(squared).sum().sqrt()) if squared else 0.
    if not math.isfinite(norm):
        raise RuntimeError('nonfinite writer gradient')
    return gradients, norm

def train_update(runner, optimizer, samples, *, arm, clip_norm=1., audit_action_gradient=False):
    """Rebuild each question's state; release its graph before the next one.

    All content tokens share one batch denominator. An explicitly scheduled
    marker audit adds one backward traversal without populating .grad; ordinary
    steps do only the objective traversal. Unmeasured marker gradients are
    null. Empty/no-hit examples remain in CE observations and the denominator.
    """
    if arm not in ('R','X') or arm!=runner.readout_arm:
        raise ValueError('arm differs from the runner')
    parameters = [p for p in runner.writer.parameters() if p.requires_grad]
    optimizer.zero_grad(set_to_none=True)
    tokens = sum(len(runner.target_encoding(q)['target_ids']) for _, q in samples)
    if not tokens:
        raise ValueError('an update requires supervised questions')
    rows, nonzero = [], False
    for world, question in samples:
        state = runner.write_world(world)
        loss = runner.question_loss(state, question, action_supervised=True)
        action_norm = None
        if audit_action_gradient:
            _, action_norm = gradient_values(loss.action_loss_sum, parameters, retain_graph=True)
        gradients, norm = gradient_values(loss.loss_sum, parameters)
        if norm > 0:
            nonzero = True
            for parameter, gradient in zip(parameters, gradients):
                if gradient is not None:
                    value = gradient.detach()/tokens
                    parameter.grad = value.clone() if parameter.grad is None else parameter.grad+value
        rows.append({'world_id': world['id'], 'question_id': question['id'],
            'kind': question['kind'], 'family': world['family'],
            'difficulty': world['difficulty'], 'target_recall': question['needs_recall'],
            'target_tokens': loss.target_tokens, 'optimization_loss_sum': float(loss.loss_sum.detach()),
            'full_token_loss_sum': float(loss.full_loss_sum.detach()),
            'action_tokens': loss.action_tokens, 'action_loss_sum': float(loss.action_loss_sum.detach()),
            'format_diagnostics': loss.format_diagnostics,
            'optimized_action_tokens': loss.action_tokens if loss.action_supervised else 0,
            'action_potential_writer_gradient_norm': action_norm, 'writer_gradient_norm': norm,
            'writer_gradient_nonzero': norm > 0,
            'action_gradient_audited': audit_action_gradient,
            'action_path_nonzero': None if action_norm is None else action_norm > 0,
            'optimized_action_gradient_nonzero': None if action_norm is None else loss.action_supervised and action_norm > 0,
            'loss_has_graph': loss.loss_sum.requires_grad, 'prompt_read_hits': loss.prompt_read_hits,
            'empty_memory': not bool(state.delta)})
        del gradients, loss, state
    backbone = getattr(runner.pilot, 'base', None)
    if backbone is not None and any(p.grad is not None for p in backbone.parameters()):
        raise RuntimeError('frozen backbone received gradients')
    if sum(row['target_tokens'] for row in rows) != tokens:
        raise RuntimeError('the common full-target denominator changed during the update')
    total_norm = float(torch.nn.utils.clip_grad_norm_(parameters, clip_norm)) if nonzero else 0.
    if not math.isfinite(total_norm):
        raise RuntimeError('nonfinite accumulated gradient')
    # Exact cancellation is also a no-op; do not apply AdamW decay/momentum.
    applied = nonzero and total_norm > 0
    if applied:
        optimizer.step()
    format_ce = {}
    for name in ('first_token', 'format_suffix', 'recall_newline'):
        groups = [r['format_diagnostics']['groups'][name] for r in rows]
        count, total = sum(g['tokens'] for g in groups), sum(g['loss_sum'] for g in groups)
        format_ce[name] = {'tokens': count, 'loss_sum': total,
            'ce_nats_per_token': total/count if count else None,
            'supervised_tokens': sum(g['supervised_tokens'] for g in groups)}
    return {'target_tokens': tokens, 'format_ce': format_ce,
        'optimization_loss_sum': sum(r['optimization_loss_sum'] for r in rows),
        'full_token_loss_sum': sum(r['full_token_loss_sum'] for r in rows),
        'optimization_nats_per_target_token': sum(r['optimization_loss_sum'] for r in rows)/tokens,
        'full_ce_nats_per_token': sum(r['full_token_loss_sum'] for r in rows)/tokens,
        'question_exposures': len(rows), 'optimizer_step_applied': applied,
        'skipped_no_gradient': not applied, 'writer_gradient_norm_before_clip': total_norm,
        'no_gradient_questions': sum(not r['writer_gradient_nonzero'] for r in rows),
        'action_gradient_questions': sum(r['optimized_action_gradient_nonzero'] is True for r in rows),
        'action_path_questions': sum(r['action_path_nonzero'] is True for r in rows),
        'action_gradient_audited_questions': sum(r['action_gradient_audited'] for r in rows), 'questions': rows}

def train_cycle(runner,optimizer,qa_batches,raw_episodes,*,clip_norm=1.):
    """One complete four-question-update then one natural-text-update cycle."""
    from .raw import raw_train_update
    if len(qa_batches)!=4:raise ValueError('a cycle contains exactly four QA updates')
    result=[train_update(runner,optimizer,batch,arm=runner.readout_arm,clip_norm=clip_norm) for batch in qa_batches]
    result.append(raw_train_update(runner,optimizer,raw_episodes,arm=runner.readout_arm,clip_norm=clip_norm))
    return result
