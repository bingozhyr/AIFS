"""Single-fold AIFS training plots and selected-panel biological analysis."""
import argparse
import json
from pathlib import Path
import re
import textwrap

import numpy as np
import pandas as pd

from aifs.checkpoint import file_hash, save_json
from .glm import TASKS
from .enrichment import NEURAL_PATTERN, profile


def read_json(path):
    return json.loads(Path(path).read_text())


def training_table(run, scenario, request):
    if scenario == 'neural':
        initial = read_json(run / 'initial_metrics.json')
        rows = [dict(step=0, phase='initialization', phase_step=0,
                     k=initial['k'], score=initial['validation']['r2'])]
        for i, row in enumerate(read_json(run / 'history.json'), 1):
            rows.append(dict(step=i, phase=row['phase'], phase_step=row['index'],
                             k=row['k'], score=row.get('validation', {}).get('r2', np.nan)))
    else:
        path = run / 'performance_history.json'
        if not path.exists():
            raise ValueError('Train this GLM example with --record-performance')
        history = read_json(path)
        trace = [json.loads(line) for line in (run / 'trajectory.jsonl').read_text().splitlines()]
        if [(r['iteration'], r['k']) for r in history] != [
                (r['iteration'], r['current_k']) for r in trace]:
            raise ValueError('Performance history does not match the complete training trajectory')
        metric = 'r2' if scenario == 'regression' else 'macro_f1'
        rows = [dict(step=r['iteration'], phase='alternating', phase_step=r['iteration'],
                     k=r['k'], score=r['internal'][metric]) for r in history]
    return pd.DataFrame(rows)


def panel_inputs(run, data, scenario):
    if scenario == 'neural':
        genes = np.load(run / 'selected_genes.npy', allow_pickle=False).astype(str)
        ids = np.load(data / 'feature_names.npy', allow_pickle=False).astype(str)
        symbols = np.load(data / 'gene_symbols.npy', allow_pickle=False).astype(str)
        if len(ids) != len(symbols) or len(set(ids)) != len(ids):
            raise ValueError('Invalid neural feature-to-symbol mapping')
        mapping = dict(zip(ids, symbols))
        if not set(genes) <= set(mapping):
            raise ValueError('Selected neural IDs are missing from biological data')
        selected = [mapping[g] for g in genes]
        background = list(symbols)
    else:
        with np.load(run / 'predictor.npz', allow_pickle=False) as model:
            ids = model['feature_names'].astype(str)
            genes = ids[model['support'].astype(bool)]
        original = np.load(data / 'feature_names.npy', allow_pickle=False).astype(str)
        if not np.array_equal(ids, original):
            raise ValueError('Training and analysis feature order differs')
        selected, background = list(genes), list(ids)
    if not len(genes) or len(set(genes)) != len(genes):
        raise ValueError('A nonempty unique selected panel is required')
    return genes, selected, sorted(set(background))


def enrichment_table(response):
    rows = []
    for term in response['result']:
        if term['query'] != 'AIFS':
            raise ValueError('The example response must contain only its AIFS query')
        q = float(term['p_value'])
        if term.get('significant') and q <= .05:
            rows.append(dict(source=term['source'], term_id=term['native'], name=term['name'],
                             q=q, neural_keyword=bool(re.search(NEURAL_PATTERN, term['name'], re.I))))
    return pd.DataFrame(rows, columns=['source', 'term_id', 'name', 'q', 'neural_keyword'])


def analyze(run, data, output, scenario, *, allow_network=False):
    run, data, out = Path(run), Path(data), Path(output)
    request, result = read_json(run / 'request.json'), read_json(run / 'result.json')
    cfg = request['config'] if scenario == 'neural' else request
    required = 'aifs' if scenario == 'neural' else 'aifs_l0'
    if cfg['method'] != required or cfg['backend'] != 'sa' or cfg['curvature'] != 'full':
        raise ValueError('Examples require full-curvature, full-precision AIFS with FastSA')
    if scenario != 'neural' and TASKS[cfg['task']] != scenario:
        raise ValueError('Scenario does not match the GLM task')
    fingerprint = dict(scenario=scenario, request_sha256=file_hash(run / 'request.json'),
                       result_sha256=file_hash(run / 'result.json'))
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / 'run_identity.json'
    if manifest.exists() and read_json(manifest) != fingerprint:
        raise ValueError('Output belongs to a different run; use a new directory')
    save_json(manifest, fingerprint)
    history = training_table(run, scenario, request)
    history.to_csv(out / 'training_curve.csv', index=False)
    genes, symbols, background = panel_inputs(run, data, scenario)
    pd.DataFrame(dict(gene=genes, symbol=symbols)).to_csv(out / 'selected_genes.csv', index=False)
    summary = dict(scenario=scenario, task=cfg.get('task', 'scRNA-to-MERFISH'),
                   fold=cfg['fold'], selected_genes=len(genes), background_genes=len(background),
                   metric='macro_f1' if scenario == 'classification' else 'r2',
                   curve_population='validation' if scenario == 'neural' else 'internal_test',
                   curve_x='training iteration; actual selected gene count',
                   evaluation={k: result[k] for k in ('internal', 'validation', 'external') if k in result},
                   enrichment_scope='Entire selected panel against this task/fold candidate background')
    if scenario == 'neural':
        from .spatial import analyze as spatial_analyze
        panel = pd.DataFrame(dict(task='neural', method='AIFS', fold=cfg['fold'],
                                  target_k=len(genes), gene=genes))
        panel.to_csv(out / 'panel.csv', index=False)
        summary['spatial'] = spatial_analyze(data, out / 'panel.csv', out / 'spatial',
                                            k=15, seeds=50)[0]
        summary['selected_step'] = result['selected']['index'] + (
            cfg['rounds'] if result['selected']['phase'] == 'fixed_support' else 0)
        summary['alternating_rounds'] = cfg['rounds']
        organism, sources = 'mmusculus', ['GO:BP', 'REAC', 'KEGG', 'WP']
    else:
        summary['selected_step'] = result['best_update']
        organism, sources = 'hsapiens', ['GO:BP', 'GO:MF', 'GO:CC', 'REAC']
    response = profile({'AIFS': symbols}, background, out / 'enrichment', organism=organism,
                       sources=sources, allow_network=allow_network)
    terms = enrichment_table(response)
    terms.to_csv(out / 'significant_terms.csv', index=False, float_format='%.8e')
    terms.loc[terms.neural_keyword.astype(bool)].to_csv(out / 'neural_terms.csv', index=False, float_format='%.8e')
    summary['enrichment'] = dict(database_version=response['meta']['version'],
                                significant_terms=len(terms), neural_terms=int(terms.neural_keyword.sum()),
                                threshold=.05, correction='g:Profiler FDR')
    save_json(out / 'summary.json', summary)
    render(out)
    return summary


def render(output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out = Path(output)
    summary = read_json(out / 'summary.json')
    curve = pd.read_csv(out / 'training_curve.csv')
    valid = curve.dropna(subset=['score'])
    score_label = ('Validation ' if summary['scenario'] == 'neural' else 'Internal-test ') + (
        'macro-F1' if summary['metric'] == 'macro_f1' else r'$R^2$')

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(out / (name + '.png'), dpi=180)
        fig.savefig(out / (name + '.pdf'))
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7))
    counts_line, = axes[0].plot(curve.step, curve.k, color='#aa8339', label='Selected genes')
    axes[0].set(xlabel='Training step', ylabel='Selected genes')
    axes[0].yaxis.label.set_color('#916c28')
    axes[0].tick_params(axis='y', colors='#916c28')
    right = axes[0].twinx()
    score_line, = right.plot(valid.step, valid.score, color='#447b96', label=score_label)
    right.set_ylabel(score_label, color='#447b96')
    right.tick_params(axis='y', colors='#447b96')
    axes[0].legend(handles=[counts_line, score_line], loc='upper right', fontsize=7, frameon=False)
    axes[0].set_title('A  Gene count and predictive performance')
    selected = curve[curve.step == summary['selected_step']]
    if len(selected) != 1:
        raise ValueError('Selected training step is missing')
    axes[1].plot(valid.k, valid.score, '.-', color='#447b96', alpha=.8, label='Training trajectory')
    axes[1].scatter(selected.k, selected.score, marker='*', s=130, color='#aa8339',
                    edgecolors='black', linewidths=.4, zorder=5, label='Selected model')
    axes[1].set(xlabel='Actual selected genes (k)', ylabel=score_label,
                title='B  Performance along the trajectory')
    if summary['scenario'] != 'neural':
        from matplotlib.ticker import ScalarFormatter
        axes[1].set_xscale('symlog', linthresh=1)
        axes[1].set_xticks([0, 1, 3, 10, 30, 100, 300, 1000])
        axes[1].xaxis.set_major_formatter(ScalarFormatter())
    axes[1].legend(frameon=False, fontsize=8)
    if summary['scenario'] == 'neural':
        boundary = summary['alternating_rounds']
        axes[0].axvline(boundary, color='gray', linestyle=':', linewidth=1)
        axes[0].set_xlabel('Training step (rounds, then fixed-support epochs)')
    save(fig, 'training_performance')

    terms = pd.read_csv(out / 'significant_terms.csv')
    if summary['scenario'] == 'neural':
        terms = terms.loc[terms.neural_keyword.astype(bool)]
    terms = terms.sort_values('q').head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, max(3, .38 * len(terms) + 1.4)))
    if len(terms):
        labels = [textwrap.fill(str(t), 55) for t in terms.name]
        ax.barh(np.arange(len(terms)), -np.log10(np.maximum(terms.q, np.finfo(float).tiny)),
                color='#aa985b')
        ax.set_yticks(np.arange(len(terms)), labels, fontsize=8)
        ax.set_xlabel(r'$-\log_{10}(q)$')
    else:
        ax.text(.5, .5, 'No significant terms at FDR q <= 0.05', ha='center', va='center',
                transform=ax.transAxes)
        ax.set_axis_off()
    ax.set_title('Neural-related enrichment' if summary['scenario'] == 'neural'
                 else 'Selected-panel functional enrichment')
    save(fig, 'enrichment_terms')

    if summary['scenario'] == 'neural':
        spatial = summary['spatial']
        per_gene = pd.read_csv(out / 'spatial/per_gene.csv')
        panel = pd.read_csv(out / 'selected_genes.csv')
        chosen = per_gene[per_gene.gene_id.isin(panel.gene)]
        if len(chosen) != summary['selected_genes']:
            raise ValueError('Spatial gene statistics do not match the selected panel')
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
        levels = ['class', 'subclass', 'supertype', 'cluster']
        axes[0].plot(levels, [spatial['eta2_' + level] for level in levels], 'o-', color='#447b96')
        axes[0].set(ylabel=r'Mean $\eta^2$', title='A  Cell-taxonomy association')
        axes[1].hist(chosen.moran_k15, bins=20, color='#aa985b', edgecolor='white')
        axes[1].axvline(spatial['moran'], color='#447b96', linestyle='--', label='Panel mean')
        axes[1].set(xlabel="Moran's I", ylabel='Selected genes', title='B  Spatial autocorrelation')
        axes[1].legend(frameon=False)
        save(fig, 'taxonomy_moran')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenario', choices=['regression', 'classification', 'neural'])
    parser.add_argument('--run', help='Completed single AIFS training directory')
    parser.add_argument('--data', help='Prepared GLM fold, or biology/neural for neural analysis')
    parser.add_argument('--output', required=True)
    parser.add_argument('--allow-network', action='store_true')
    parser.add_argument('--render-only', action='store_true', help='Redraw saved analysis tables offline')
    args = vars(parser.parse_args(argv))
    if args.pop('render_only'):
        render(args['output'])
    else:
        if any(args[k] is None for k in ('scenario', 'run', 'data')):
            parser.error('--scenario, --run and --data are required for analysis')
        print(json.dumps(analyze(**args), indent=2))


if __name__ == '__main__':
    main()
