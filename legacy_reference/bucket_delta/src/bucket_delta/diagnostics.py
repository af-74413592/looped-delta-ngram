"""Small detached write accumulators; never retain an episode's graph."""
from __future__ import annotations

import math

import torch

from .key_diagnostics import merge_training_key_cosines


def _beta_configuration(values, *, heads=None):
    """Detach configuration from caller-owned lists and normalize JSON forms."""
    if values is None:
        return None
    if (not isinstance(values, (list, tuple)) or not values
            or heads is not None and len(values) != heads
            or any(type(value) not in (int, float) or not math.isfinite(value)
                   or not 0 < value <= 1 for value in values)):
        raise ValueError('beta_configured must contain one finite value in (0,1] per head')
    return tuple(float(value) for value in values)


class WriteMetrics:
    def __init__(self, heads, device, *, beta_mode=None, beta_configured=None):
        self.heads, self.device = heads, device
        self.initial_beta_metadata = ((beta_mode, _beta_configuration(beta_configured, heads=heads))
            if beta_mode is not None or beta_configured is not None else None)
        self.reset()

    def reset(self):
        self.events = 0
        self.blocks = 0
        self.bounded = 0
        self.beta_metadata = self.initial_beta_metadata
        self.logit_events = 0
        self.beta_totals = torch.zeros(4, self.heads, device=self.device, dtype=torch.float64)
        self.beta_min = self.beta_max = None
        self.logit_max = torch.zeros(self.heads, device=self.device)
        self.value_events = 0
        self.value_totals = torch.zeros(3, device=self.device, dtype=torch.float64)
        self.value_max = torch.zeros(2, device=self.device, dtype=torch.float64)
        self.budget_totals = torch.zeros(4, device=self.device, dtype=torch.float64)
        self.budget_max = torch.zeros(4, device=self.device, dtype=torch.float64)
        self.budget_last = None

    @torch.no_grad()
    def add(self, write):
        metadata = (write.beta_mode, _beta_configuration(write.beta_configured, heads=self.heads))
        if self.beta_metadata is not None and metadata != self.beta_metadata:
            raise ValueError('write summaries have differing beta modes or configured values')
        self.beta_metadata = metadata
        beta = write.beta.detach()
        if beta.numel():
            self.events += len(beta)
            low, high = torch.aminmax(beta, dim=0)
            self.beta_min = low if self.beta_min is None else torch.minimum(self.beta_min, low)
            self.beta_max = high if self.beta_max is None else torch.maximum(self.beta_max, high)
            # Compare in the observed dtype: FP32 .99 promoted to FP64 is
            # slightly above the Python .99 threshold, despite being equal
            # to the configured value in the writer's arithmetic.
            self.beta_totals += torch.stack((beta.double().sum(0),
                (beta > beta.new_tensor(.99)).sum(0), (beta < beta.new_tensor(.01)).sum(0),
                ((beta == 0) | (beta == 1)).sum(0)))
            if write.beta_mode != 'fixed' and write.beta_logits is not None:
                logits = write.beta_logits.detach()
                self.logit_events += len(beta)
                self.logit_max = torch.maximum(self.logit_max, logits.abs().amax(0))
        diagnostics = write.value_diagnostics
        if diagnostics is not None:
            raw = diagnostics['raw_ratio'].detach()
            capped = diagnostics['capped_ratio'].detach()
            if raw.ndim != 1 or capped.shape != raw.shape:
                raise ValueError('write value ratios must be matching event vectors')
            if len(raw):
                self.value_events += len(raw)
                self.value_totals += torch.stack((raw.double().sum(), capped.double().sum(),
                                                  (raw > 1).sum()))
                self.value_max = torch.maximum(self.value_max, torch.stack((raw.max(), capped.max())).double())
        budget = write.budget
        if budget is not None:
            self.blocks += 1
            self.bounded += int(budget.bound)
            values = torch.stack((budget.q.detach(), budget.T.detach(),
                                  budget.weighted_sum.detach(),
                                  budget.q.new_tensor(len(write.state.rows)))).double()
            self.budget_totals += values
            self.budget_max = torch.maximum(self.budget_max, values)
            self.budget_last = values

    def summary(self):
        names = ('beta_mean', 'beta_gt_099_fraction', 'beta_lt_001_fraction',
                 'beta_exact_0_or_1_fraction')
        values = (self.beta_totals / self.events).cpu().tolist() if self.events else [None] * 4
        result = {'write_events_measured': self.events, 'write_budget_blocks': self.blocks,
                  'beta_mode': self.beta_metadata[0] if self.beta_metadata is not None else None,
                  'beta_configured': list(self.beta_metadata[1]) if self.beta_metadata is not None
                                     and self.beta_metadata[1] is not None else None,
                  **dict(zip(names, values)),
                  'beta_min': self.beta_min.cpu().tolist() if self.events else None,
                  'beta_max': self.beta_max.cpu().tolist() if self.events else None,
                  'beta_logit_abs_max': self.logit_max.cpu().tolist() if self.events and self.logit_events == self.events else None,
                  'write_value_events': self.value_events,
                  'budget_bound_fraction': self.bounded / self.blocks if self.blocks else None}
        for index, name in enumerate(('raw_ratio', 'capped_ratio')):
            result['write_value_' + name + '_mean'] = float(self.value_totals[index] / self.value_events) if self.value_events else None
            result['write_value_' + name + '_max'] = float(self.value_max[index]) if self.value_events else None
        result['write_value_above_cap_fraction'] = float(self.value_totals[2] / self.value_events) if self.value_events else None
        for name, index in (('q', 0), ('T', 1), ('mass', 2), ('active_rows', 3)):
            result['budget_' + name + '_mean'] = float(self.budget_totals[index] / self.blocks) if self.blocks else None
            result['budget_' + name + '_max'] = float(self.budget_max[index]) if self.blocks else None
            result['budget_' + name + '_last'] = float(self.budget_last[index]) if self.blocks else None
        return result


def _values_op(left, right, operation):
    if isinstance(left, list):
        if not isinstance(right, list) or len(left) != len(right):
            raise ValueError('metric vector widths differ')
        return [operation(a, b) for a, b in zip(left, right)]
    return operation(left, right)


def _scale(value, scale):
    return [item * scale for item in value] if isinstance(value, list) else value * scale


def _finish_statistics(stats):
    count = stats['count']
    if count:
        stats['mean'] = _scale(stats['sum'], 1 / count)
        second = _scale(stats['sum_squares'], 1 / count)
        stats['std'] = _values_op(second, stats['mean'], lambda s, m: math.sqrt(max(0., s - m * m)))
    else:
        stats['mean'] = stats['std'] = None
    return stats


@torch.no_grad()
def _tensor_statistics(values):
    values = values.detach().double()
    if values.ndim not in (1, 2):
        raise ValueError('read metrics require position scalars or vectors')
    count = len(values)
    stats = {'count': count, 'quantiles_available': bool(count)}
    if count:
        quantiles = torch.quantile(values, values.new_tensor([.01, .5, .99]), dim=0)
        reduced = torch.cat((torch.stack((values.sum(0), values.square().sum(0),
                              values.amin(0), values.amax(0))), quantiles)).cpu().tolist()
        stats.update(zip(('sum', 'sum_squares', 'min', 'max', 'p01', 'p50', 'p99'), reduced))
    else:
        stats.update(sum=values.sum(0).cpu().tolist(), sum_squares=values.sum(0).cpu().tolist(),
                     min=None, max=None)
    return _finish_statistics(stats)


@torch.no_grad()
def read_scopes(read, target_start, target_count, *, prompt_scope='prompt_hits'):
    """Detached per-forward summaries; target_start is prefix length minus one.

    The final prompt position predicts target token zero and belongs to
    target_all, not prompt_hits. Query norms include misses; row/cap statistics
    include only exact hits. No probe is invented from teacher-forcing tokens.
    """
    if prompt_scope not in ('prompt_hits', 'prefix_hits'):
        raise ValueError('unknown training prefix scope')
    count = len(read.hits)
    if (type(target_start) is not int or type(target_count) is not int
            or target_start < 0 or target_count < 1 or target_start + target_count != count):
        raise ValueError('read scopes must cover the complete prediction target span')
    device = read.hits.device
    positions = torch.arange(count, device=device)
    selections = {'all_positions': torch.ones(count, device=device, dtype=torch.bool),
                  prompt_scope: (positions < target_start) & read.hits,
                  'target_all': positions >= target_start}
    diagnostics = read.diagnostics
    head_norms = diagnostics.get('query_norms')
    read_gates = diagnostics.get('read_gates')
    state_norms = diagnostics.get('state_frobenius')
    ratio = diagnostics.get('precap_ratio')
    result = {}
    for scope, mask in selections.items():
        hits = mask & read.hits
        item = {'positions': int(mask.sum()), 'hits': int(hits.sum()),
                'query_measurements_available': torch.is_tensor(head_norms)}
        if torch.is_tensor(head_norms):
            norms = head_norms.detach()
            item['query_joint_norm'] = _tensor_statistics(norms[mask].square().sum(-1).sqrt())
            item['query_head_norms'] = _tensor_statistics(norms[mask])
        if torch.is_tensor(read_gates):
            item['volume_and_fast_mix'] = _tensor_statistics(read_gates.detach()[hits])
        if torch.is_tensor(state_norms):
            norms = state_norms.detach()[hits]
            item['state_frobenius'] = _tensor_statistics(norms)
            item['state_joint_frobenius'] = _tensor_statistics(norms.square().sum(-1).sqrt())
        if torch.is_tensor(ratio):
            values = ratio.detach()[hits]
            item['precap_ratio'] = _tensor_statistics(values)
            above = int((values > 1).sum())
            item['cap_ratio_above_one'] = {'count': len(values), 'sum': above,
                                          'fraction': above / len(values) if len(values) else None}
        result[scope] = item
    return result


def merge_read_scopes(records):
    """Combine sufficient statistics without retaining input rows or tensors.

    Quantiles cannot be combined exactly from summaries; they are deliberately
    omitted and marked unavailable rather than averaged across examples.
    """
    result = {}
    for scopes in records:
        for name, source in scopes.items():
            item = result.setdefault(name, {'positions': 0, 'hits': 0,
                                           'query_measurements_available': False})
            item['positions'] += source['positions']
            item['hits'] += source['hits']
            item['query_measurements_available'] |= source.get('query_measurements_available', False)
            for metric, row in source.items():
                if not isinstance(row, dict) or 'count' not in row:
                    continue
                if metric == 'cap_ratio_above_one':
                    value = item.setdefault(metric, {'count': 0, 'sum': 0})
                    value['count'] += row['count']
                    value['sum'] += row['sum']
                    value['fraction'] = value['sum'] / value['count'] if value['count'] else None
                    continue
                if metric not in item:
                    item[metric] = {key: list(row[key]) if isinstance(row[key], list) else row[key]
                                    for key in ('count', 'sum', 'sum_squares', 'min', 'max')}
                else:
                    value = item[metric]
                    previous_count = value['count']
                    value['count'] += row['count']
                    for key in ('sum', 'sum_squares'):
                        value[key] = _values_op(value[key], row[key], lambda a, b: a + b)
                    if row['count']:
                        for key, operation in (('min', min), ('max', max)):
                            value[key] = _values_op(value[key], row[key], operation) if previous_count else row[key]
                item[metric]['quantiles_available'] = False
                _finish_statistics(item[metric])
    return result


class TrainingWindowMetrics:
    """Constant-size CPU aggregates over one contiguous training-log segment.

    Windows are flushed at absolute 256-step boundaries and checkpoints. A
    resume always starts a new instance; old metrics files are never replayed.
    """
    interval = 256

    def __init__(self, *, next_step, segment_id, resume_step):
        self.next_step = next_step
        self.segment_id, self.resume_step = segment_id, resume_step
        self._reset()

    def _reset(self):
        self.first_step = None
        self.updates = self.events = self.blocks = 0
        self.beta_metadata = None
        self.logit_events = self.value_events = 0
        self.beta_range_events = 0
        self.beta = {}
        self.values = {}
        self.budget = {}
        self.read = {}
        self.key_cosines = None
        self.exposures = {}
        self.update_kinds = {}

    def add(self, step, metrics):
        if type(step) is not int or step != self.next_step:
            raise ValueError('window steps must be contiguous and never repeated')
        if self.first_step is not None and (step - 1) // self.interval != (self.first_step - 1) // self.interval:
            raise ValueError('flush the completed 256-step window before adding another update')
        events = metrics.get('write_events_measured', 0)
        if events or 'beta_mode' in metrics or 'beta_configured' in metrics:
            configured = _beta_configuration(metrics.get('beta_configured'),
                heads=len(metrics['beta_mean']) if events else None)
            metadata = (metrics.get('beta_mode'), configured)
            if self.beta_metadata is not None and metadata != self.beta_metadata:
                raise ValueError('write summaries have differing beta modes or configured values')
            self.beta_metadata = metadata
        self.next_step += 1
        self.first_step = step if self.first_step is None else self.first_step
        self.updates += 1
        kind = metrics['kind']
        self.update_kinds[kind] = self.update_kinds.get(kind, 0) + 1
        self.events += events
        if events:
            if metrics.get('beta_min') is not None and metrics.get('beta_max') is not None:
                self.beta_range_events += events
                for name, op in (('beta_min', min), ('beta_max', max)):
                    values = metrics[name]
                    self.beta[name] = _values_op(self.beta.get(name, values), values, op)
            for name in ('beta_mean', 'beta_gt_099_fraction', 'beta_lt_001_fraction', 'beta_exact_0_or_1_fraction'):
                values = _scale(metrics[name], events)
                self.beta[name] = _values_op(self.beta.get(name, [0.] * len(values)), values, lambda a, b: a + b)
            values = metrics.get('beta_logit_abs_max')
            if metrics.get('beta_mode') != 'fixed' and values is not None:
                self.logit_events += events
                self.beta['beta_logit_abs_max'] = _values_op(self.beta.get('beta_logit_abs_max', [0.] * len(values)), values, max)
        value_events = metrics.get('write_value_events', 0)
        self.value_events += value_events
        if value_events:
            for name in ('write_value_raw_ratio_mean', 'write_value_capped_ratio_mean', 'write_value_above_cap_fraction'):
                self.values[name] = self.values.get(name, 0.) + metrics[name] * value_events
            for name in ('write_value_raw_ratio_max', 'write_value_capped_ratio_max'):
                self.values[name] = max(self.values.get(name, metrics[name]), metrics[name])
        blocks = metrics.get('write_budget_blocks', 0)
        self.blocks += blocks
        if blocks:
            self.budget['budget_bound_fraction'] = self.budget.get('budget_bound_fraction', 0.) + metrics['budget_bound_fraction'] * blocks
            for field in ('q', 'T', 'mass', 'active_rows'):
                for suffix in ('mean', 'max', 'last'):
                    name = 'budget_' + field + '_' + suffix
                    value = metrics.get(name)
                    if value is None:
                        continue
                    if suffix == 'mean':
                        self.budget[name] = self.budget.get(name, 0.) + value * blocks
                    elif suffix == 'max':
                        self.budget[name] = max(self.budget.get(name, value), value)
                    else:
                        self.budget[name] = value
        for example in metrics.get('questions' if kind == 'qa' else 'episodes', []):
            group = example.get('question_kind', 'unclassified') if kind == 'qa' else 'raw'
            if group not in ('memory', 'absent', 'common', 'unclassified', 'raw'):
                group = 'unclassified'
            self.exposures[group] = self.exposures.get(group, 0) + 1
            self.read[group] = merge_read_scopes((self.read.get(group, {}), example.get('read_scopes', {})))
            if example.get('same_row_key_cosine') is not None:
                self.key_cosines = merge_training_key_cosines((self.key_cosines, example['same_row_key_cosine']))

    def flush(self, *, reasons):
        if not self.updates:
            return None
        last_step = self.next_step - 1
        nominal_start = ((self.first_step - 1) // self.interval) * self.interval + 1
        result = {'schema': 'bucket_delta_training_window_v1', 'segment_id': self.segment_id,
            'resume_step': self.resume_step, 'first_step': self.first_step, 'last_step': last_step,
            'updates': self.updates, 'nominal_window_start': nominal_start,
            'nominal_window_end': nominal_start + self.interval - 1,
            'complete_256_step_window': self.updates == self.interval,
            'flush_reasons': list(reasons), 'update_kinds': dict(self.update_kinds),
            'question_exposures_by_kind': dict(self.exposures),
            'write_events_measured': self.events, 'write_budget_blocks': self.blocks,
            'beta_mode': self.beta_metadata[0] if self.beta_metadata is not None else None,
            'beta_configured': list(self.beta_metadata[1]) if self.beta_metadata is not None
                               and self.beta_metadata[1] is not None else None,
            'write_value_events': self.value_events, 'write_value_weighting': 'write_value_event',
            'beta_weighting': 'write_event', 'budget_weighting': 'source_write_block',
            'read_scopes_by_kind': self.read,
            'same_row_key_cosine': self.key_cosines,
            'training_probe_status': 'not_collected; teacher-forcing positions are not controlled probes',
            'quantile_policy': 'exact per-forward quantiles remain in step logs; window quantiles are unavailable'}
        for name in ('beta_mean', 'beta_gt_099_fraction', 'beta_lt_001_fraction', 'beta_exact_0_or_1_fraction'):
            result[name] = _scale(self.beta[name], 1 / self.events) if self.events else None
        result['beta_logit_abs_max'] = self.beta.get('beta_logit_abs_max') if self.events and self.logit_events == self.events else None
        for name in ('beta_min', 'beta_max'):
            result[name] = self.beta.get(name) if self.beta_range_events == self.events else None
        for name in ('write_value_raw_ratio_mean', 'write_value_capped_ratio_mean', 'write_value_above_cap_fraction'):
            result[name] = self.values[name] / self.value_events if self.value_events else None
        for name in ('write_value_raw_ratio_max', 'write_value_capped_ratio_max'):
            result[name] = self.values.get(name)
        result['budget_bound_fraction'] = None
        for field in ('q', 'T', 'mass', 'active_rows'):
            for suffix in ('mean', 'max', 'last'):
                result['budget_' + field + '_' + suffix] = None
        for name, value in self.budget.items():
            result[name] = value / self.blocks if name.endswith('_mean') or name == 'budget_bound_fraction' else value
        self._reset()
        return result
