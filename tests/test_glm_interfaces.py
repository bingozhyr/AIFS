import json
import numpy as np
import pandas as pd
import pytest
from aifs_experiments import GLM_METHODS
from aifs_experiments.cli import main
from aifs_experiments.soft_glm import SoftConfig, SoftGLM


@pytest.mark.parametrize("method", GLM_METHODS)
def test_glm_cli_methods(tmp_path, monkeypatch, method):
    from aifs_experiments import glm
    calls = []
    def run(**kwargs):
        calls.append(kwargs)
        return {}
    monkeypatch.setattr(glm, 'run', run)
    args = ['glm', '--data', 'data', '--output', str(tmp_path/'fit'),
            '--task', 'pancreas', '--fold', '0', '--method', method]
    if method == 'aifs_card':
        args += ['--cardinality-strength', '0.01']
    main(args)
    assert len(calls) == 1 and calls[0]['method'] == method


def test_hc_configuration():
    model = SoftGLM(SoftConfig())
    assert model.config.method == 'hard_concrete'


def test_plot_and_panel_export_validate_glm_methods(tmp_path):
    from aifs_experiments.plotting import plot_results
    from aifs_experiments.biology import export_panels
    root=tmp_path/'results'
    for method in ['hc','lasso']:
        folder=root/method
        folder.mkdir(parents=True)
        row=dict(task='cbmc',fold=0,method=method,backend='sa',curvature='full',
            train_score=.7,penalty=.01,k=1,learning_rate=.01,internal=dict(r2=.6),external={})
        (folder/'result.json').write_text(json.dumps(row))
        np.savez(folder/'predictor.npz',feature_names=np.array(['a','b']),support=np.array([True,False]))
    plot_results(root,tmp_path/'figures',targets=[1])
    rows=json.loads((tmp_path/'figures/selected_points.json').read_text())
    assert {r['method'] for r in rows} == {'hc_lr0.01', 'lasso'}
    export_panels(root,tmp_path/'panels.csv',target_k=1)
    assert set(pd.read_csv(tmp_path/'panels.csv').method) == {'hc_lr0.01', 'lasso'}
