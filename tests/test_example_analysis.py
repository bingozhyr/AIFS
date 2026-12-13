import json

import numpy as np
import pandas as pd
import pytest

from aifs import AIFS, AIFSConfig, SAConfig
from aifs_experiments import example_analysis as example


@pytest.mark.parametrize('task', ['regression', 'classification'])
def test_observer_does_not_change_training(task):
    rng = np.random.default_rng(20)
    x = rng.normal(size=(30, 4))
    y = x[:, :2] if task == 'regression' else np.tile(['a', 'b', 'c'], 10)
    cfg = AIFSConfig(task=task, max_iter=2, sa=SAConfig(backend='exact'))
    ordinary = AIFS(cfg).fit(x, y)
    observations = []

    def observe(row, coef, intercept):
        observations.append(row.copy())
        coef[:] = 123
        intercept[:] = 456
        row['iteration'] = -1

    observed = AIFS(cfg).fit(x, y, observer=observe)
    np.testing.assert_array_equal(observed.coef_, ordinary.coef_)
    np.testing.assert_array_equal(observed.intercept_, ordinary.intercept_)
    assert observed.trajectory_ == ordinary.trajectory_
    assert observations == ordinary.trajectory_


@pytest.mark.parametrize('significant', [True, False])
def test_single_panel_analysis(tmp_path, monkeypatch, significant):
    run, data, out = [tmp_path / p for p in ('run', 'data', 'analysis')]
    run.mkdir(); data.mkdir()
    names = np.array(['GENE1', 'GENE2', 'GENE3'])
    np.save(data / 'feature_names.npy', names)
    np.savez(run / 'predictor.npz', feature_names=names, support=[True, False, True])
    request = dict(task='cbmc', fold=3, method='aifs_l0', backend='sa', curvature='full')
    result = dict(best_update=1, internal={'r2': .6}, external={})
    (run / 'request.json').write_text(json.dumps(request))
    (run / 'result.json').write_text(json.dumps(result))
    history = [dict(iteration=0, k=3, internal={'r2': .7}),
               dict(iteration=1, k=2, internal={'r2': .6})]
    (run / 'performance_history.json').write_text(json.dumps(history))
    (run / 'trajectory.jsonl').write_text('\n'.join(
        json.dumps(dict(iteration=r['iteration'], current_k=r['k'])) for r in history))

    def profile(query, background, output, **kwargs):
        assert query == {'AIFS': ['GENE1', 'GENE3']}
        assert background == list(names)
        assert kwargs['organism'] == 'hsapiens'
        return dict(meta={'version': 'synthetic-test'}, result=[dict(
            query='AIFS', significant=significant, p_value=.01 if significant else .8,
            source='GO:BP', native='GO:1', name='test process')])

    monkeypatch.setattr(example, 'profile', profile)
    summary = example.analyze(run, data, out, 'regression')
    assert summary['selected_genes'] == 2
    assert summary['background_genes'] == 3
    assert summary['enrichment']['significant_terms'] == int(significant)
    assert len(pd.read_csv(out / 'neural_terms.csv')) == 0
    assert (out / 'training_performance.png').stat().st_size > 1000
    assert (out / 'enrichment_terms.png').stat().st_size > 1000
    example.main(['--render-only', '--output', str(out)])
    request['fold'] = 4
    (run / 'request.json').write_text(json.dumps(request))
    with pytest.raises(ValueError, match='different run'):
        example.analyze(run, data, out, 'regression')


def test_missing_performance_is_not_invented(tmp_path):
    with pytest.raises(ValueError, match='record-performance'):
        example.training_table(tmp_path, 'regression', {})


def test_reject_unrelated_enrichment():
    response = {'result': [dict(query='baseline', significant=True, p_value=.01)]}
    with pytest.raises(ValueError, match='only its AIFS'):
        example.enrichment_table(response)
