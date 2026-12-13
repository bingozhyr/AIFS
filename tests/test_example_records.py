"""Validate the three distributed AIFS examples and documented training commands."""
import json
from pathlib import Path
import shlex
import pandas as pd

from aifs_experiments import cli, glm
from aifs_experiments.neural import training
from aifs_experiments.validation import validate_glm


ROOT = Path(__file__).resolve().parents[1]


def test_three_complete_aifs_records():
    examples = ROOT / 'examples'
    expected = {'regression_cbmc_fold3', 'classification_pancreas_fold0',
                'neural_reconstruction_fold3'}
    assert {p.stem for p in examples.glob('*.json')} == expected
    for name in expected:
        record = json.loads((examples / (name + '.json')).read_text())
        assert record['status'] == 'complete'
        assert record['method'] == 'AIFS'
        if name.startswith('neural'):
            cfg = record['request']['config']
            assert cfg['method'] == 'aifs' and cfg['backend'] == 'sa'
            assert cfg['fold'] == 3 and cfg['threads'] == 1
            assert len(record['history']) == cfg['rounds'] + cfg['fixed_epochs']
            assert [(r['round'], r['update']) for r in record['qubo_updates']] == [
                (r, u) for r in range(1, cfg['rounds'] + 1)
                for u in range(1, cfg['qubo_batches'] + 1)]
            assert record['result']['selected'] in record['history']
        else:
            cfg = record['request']
            assert cfg['method'] == 'aifs_l0' and cfg['backend'] == 'sa'
            trajectory = record['trajectory']
            assert [r['iteration'] for r in trajectory] == list(range(len(trajectory)))
            assert trajectory[-1]['stale_iterations'] == 32
            assert trajectory[-1]['best_iteration'] == record['result']['best_update']


def test_documented_training_commands(monkeypatch):
    calls = []

    def glm_run(**kwargs):
        validate_glm(**{k: kwargs[k] for k in (
            'task', 'fold', 'method', 'backend', 'curvature', 'learning_rate', 'precision_size')})
        calls.append(('glm', kwargs))
        return {}

    def neural_run(data, output, cfg, initialization=None):
        assert cfg.fold in range(5)
        calls.append(('neural', vars(cfg)))
        return {}

    monkeypatch.setattr(glm, 'run', glm_run)
    monkeypatch.setattr(training, 'run', neural_run)
    monkeypatch.chdir(ROOT)
    for path in (ROOT / 'README.md', ROOT / 'examples/README.txt'):
        for line in path.read_text().replace('\\\n', ' ').splitlines():
            tokens = shlex.split(line.strip()) if line.strip().startswith('aifs ') else []
            if len(tokens) > 1 and tokens[1] in {'glm', 'neural'}:
                cli.main(tokens[1:])
    assert {'hc', 'lasso', 'lasso_refit', 'top_weight', 'mrmr'} <= {
        cfg['method'] for kind, cfg in calls if kind == 'glm'}
    assert {'fae', 'stg', 'reconst', 'lassonet', 'hvg'} <= {
        cfg['method'] for kind, cfg in calls if kind == 'neural'}


def test_downstream_results_match_single_runs():
    examples = ROOT / 'examples'
    cases = {'regression': 'regression_cbmc_fold3',
             'classification': 'classification_pancreas_fold0',
             'neural': 'neural_reconstruction_fold3'}
    assert {p.name for p in (examples / 'analysis').iterdir() if p.is_dir()} == set(cases)
    for scenario, name in cases.items():
        record = json.loads((examples / (name + '.json')).read_text())
        output = examples / 'analysis' / scenario
        summary = json.loads((output / 'summary.json').read_text())
        curve = pd.read_csv(output / 'training_curve.csv')
        chosen = curve[curve.step == summary['selected_step']].iloc[0]
        metric = summary['metric']
        population = 'validation' if scenario == 'neural' else 'internal'
        assert abs(chosen.score - record['result'][population][metric]) < 1e-12
        assert int(chosen.k) == summary['selected_genes']
        assert summary['evaluation'][population] == record['result'][population]
        response = json.loads((output / 'enrichment/response.json').read_text())
        request = json.loads((output / 'enrichment/request.json').read_text())
        assert set(request['query']) == {'AIFS'}
        assert set(response['meta']['query_metadata']['queries']) == {'AIFS'}
        assert len(request['background']) == summary['background_genes']
        terms = pd.read_csv(output / 'significant_terms.csv')
        assert len(terms) == summary['enrichment']['significant_terms']
        assert terms.q.le(.05).all()
        assert terms.neural_keyword.astype(bool).sum() == summary['enrichment']['neural_terms']
        if scenario != 'neural':
            assert len(record['performance_history']) == len(record['trajectory'])
        for figure in ('training_performance', 'enrichment_terms'):
            assert (output / (figure + '.png')).is_file()
            assert (output / (figure + '.pdf')).is_file()
