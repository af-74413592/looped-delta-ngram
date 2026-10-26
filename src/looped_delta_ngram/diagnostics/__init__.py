"""Read-only diagnostic registry; provenance helpers never enter model computation."""
from importlib import import_module

from .provenance import add_source_rows, audit_retrieval, uniform_hit_probability

DIAGNOSTICS = {
    'gate_path': 'gate_path',
    'repetition': 'repetition',
    'distribution_gap': 'distribution_gap',
    'readout': 'readout',
    'rollout_shift': 'rollout_shift',
    'no_recall': 'no_recall',
    'retrieval_gradients': 'retrieval_gradients',
    'audit': 'audit',
    'distribution_comparison': 'distribution_comparison',
    'm1_compat': 'm1_compat',
}


def run_diagnostic(config: dict):
    """Dispatch the unified CLI's already path-resolved flat configuration.

    `diagnostic` selects the implementation. Remaining scalar/list/boolean fields
    map to its internal argparse adapter, retaining the historical defaults.
    Imports remain lazy so model imports of provenance never load another model.
    """
    if not isinstance(config, dict):
        raise TypeError('diagnostic configuration must be a dictionary')
    options = dict(config)
    kind = options.pop('diagnostic', None)
    if not isinstance(kind, str):
        raise ValueError('configuration requires diagnostic: <kind>')
    kind = kind.replace('-', '_')
    if kind not in DIAGNOSTICS:
        raise ValueError(f'unknown diagnostic {kind!r}; expected one of {tuple(DIAGNOSTICS)}')
    if kind == 'retrieval_gradients' and 'out' in options:
        if 'output' in options:
            raise ValueError('supply only out for the retrieval-gradient report')
        options['output'] = options.pop('out')
    if kind == 'm1_compat' and 'writer_bundle' in options:
        if 'bundle' in options:
            raise ValueError('supply only writer_bundle for the M1 parity diagnostic')
        options['bundle'] = options.pop('writer_bundle')
    argv = []
    for key, value in options.items():
        if not isinstance(key, str) or not key or key.startswith('-'):
            raise ValueError('diagnostic option names must be plain strings')
        if value is None or value is False:
            continue
        option = '--' + key.replace('_', '-')
        if value is True:
            argv.append(option)
        elif isinstance(value, (list, tuple)):
            if not value:
                raise ValueError(f'diagnostic list option {key!r} cannot be empty')
            argv.extend([option, *map(str, value)])
        elif isinstance(value, dict):
            raise TypeError(f'diagnostic option {key!r} must be scalar, not a nested mapping')
        else:
            argv.extend([option, str(value)])
    return import_module('looped_delta_ngram.diagnostics.' + DIAGNOSTICS[kind]).main(argv)


__all__ = ['DIAGNOSTICS', 'run_diagnostic', 'add_source_rows', 'audit_retrieval', 'uniform_hit_probability']
