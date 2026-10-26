"""Plot saved diagnostics only; never changes a model or run artifact."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', nargs='+', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), layout='constrained')
    palette = {'recompose': '#2368a2', 'hidden_feedback': '#ba5536'}
    labeled = set()
    for path in map(Path, args.runs):
        config = json.loads((path/'config.json').read_text(encoding='utf-8'))
        mode = config.get('input_mode', config.get('parent_args', {}).get('input_mode', path.name))
        records = [json.loads(s) for s in (path/'train.jsonl').read_text(encoding='utf-8').splitlines() if s]
        points = []
        for record in records:
            value = record.get('token_metrics', {}).get('question', {}).get('color_ce')
            if value is not None:
                points.append((record.get('global_step', record['step']), value))
        color = palette.get(mode)
        if points:
            steps, values = zip(*points)
            axes[0].plot(steps, values, color=color, alpha=.18, lw=.7)
            smooth = [sum(values[max(0,i-15):i+1])/len(values[max(0,i-15):i+1]) for i in range(len(values))]
            label = {'recompose': 'Recompose', 'hidden_feedback': 'H1 feedback'}.get(mode, mode) if mode not in labeled else None
            labeled.add(mode)
            axes[0].plot(steps, smooth, color=color, label=label, lw=1.8)
        if (path/'summary.json').is_file():
            summary = json.loads((path/'summary.json').read_text(encoding='utf-8'))
            step = config.get('steps', points[-1][0] if points else 0)
            for key, marker in [('train_fit','o'), ('train_counterfactual_aligned','^'), ('test','s')]:
                if key in summary:
                    axes[1].scatter([step], [100*summary[key]['color_accuracy']], color=color, marker=marker, s=55)
        if 'curriculum' in config:
            boundary = config['curriculum']['parent_global_step']
            for axis in axes:
                axis.axvline(boundary, color='#777', lw=.8, ls='--')
            axes[0].annotate('32 training worlds', (boundary, 5.2), xytext=(5,0), textcoords='offset points', fontsize=9)
        # Continuation checkpoints use full training-set free generation.
        for report in sorted(path.glob('train_pair_summary_step*.json')):
            data = json.loads(report.read_text(encoding='utf-8'))
            for key, marker in [('original','o'), ('counterfactual_aligned','^')]:
                if key in data:
                    axes[1].scatter([data['step']], [100*data[key]['color_accuracy']], color=color, marker=marker, s=55)
    axes[0].axhline(1.38629436112, color='#777', ls=':', lw=1, label='ln(4), uniform four-color reference')
    axes[0].set(ylabel='Question color-token CE', xlabel='Global optimizer step', title='Can the model fit the small, balanced training set?')
    axes[0].legend(fontsize=8)
    axes[1].axhline(25, color='#777', ls=':', lw=1)
    axes[1].set(xlabel='Global optimizer step', ylabel='Free-generation color accuracy (%)', ylim=(0,103), title='Circles: training; triangles: recolored training; squares: fixed test')
    for ax in axes:
        ax.grid(alpha=.18)
        ax.spines[['top','right']].set_visible(False)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    print(out.resolve())


if __name__ == '__main__':
    main()
