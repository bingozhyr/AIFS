from dataclasses import asdict
import json
import numpy as np
import pytest
from aifs_experiments import GLM_METHODS
from aifs_experiments.validation import (
    TASKS, NEURAL_METHODS, CURVATURES, validate_glm, validate_neural, is_glm_result,
)
from aifs_experiments.neural.training import Config


@pytest.mark.parametrize("method", GLM_METHODS)
def test_glm_configurations(method):
    tasks = ("pancreas", "liver", "retina") if method == "mrmr" else TASKS
    for task in tasks:
        for fold in range(5):
            cfg = dict(task=task, method=method, fold=fold)
            validate_glm(**cfg)
            assert is_glm_result(cfg)


@pytest.mark.parametrize("fold", [-1, 5])
def test_glm_fold_bounds(fold):
    cfg = dict(task="pancreas", method="aifs_l0", fold=fold)
    with pytest.raises(ValueError):
        validate_glm(**cfg)
    assert not is_glm_result(cfg)


@pytest.mark.parametrize("method", NEURAL_METHODS)
def test_neural_configurations(method):
    validate_neural(Config(method=method))


def test_aifs_solver_configurations():
    for curvature in CURVATURES:
        validate_glm(task="pancreas", method="aifs_l0", curvature=curvature)
        validate_neural(Config(curvature=curvature))
    validate_glm(task="pancreas", method="aifs_l0", backend="cim")
    validate_neural(Config(backend="split_sa"))


def test_cim_requires_explicit_authorization(tmp_path):
    from aifs_experiments.cli import main
    with pytest.raises(SystemExit) as error:
        main(['glm','--task','cbmc','--fold','0','--backend','cim',
              '--data','missing','--output',str(tmp_path/'fit')])
    assert error.value.code == 2
    assert not (tmp_path/'fit').exists()


def test_biology_export_names_match_analysis_defaults(tmp_path):
    import pandas as pd
    from aifs_experiments.biology import export_panels
    root=tmp_path/'results'
    for method in ('aifs_l0','aifs_card','top_weight','mrmr'):
        path=root/method; path.mkdir(parents=True)
        (path/'result.json').write_text(json.dumps(dict(task='liver',fold=0,method=method,
            backend='sa',curvature='full',train_score=.5,k=1,penalty=.1,internal={},external={})))
        np.savez(path/'predictor.npz',feature_names=['a'],support=[True])
    export_panels(root,tmp_path/'panels.csv',1)
    assert set(pd.read_csv(tmp_path/'panels.csv').method)=={
        'aifs_penalty_full','aifs_card_full','full_weight_topk_refit','mrmr_mid_refit'}


def test_neural_cap_report_validation_metrics(tmp_path):
    from aifs_experiments.neural.report import summarize
    for cap in (3,None):
        for fold in range(5):
            out=tmp_path/str(cap)/str(fold);out.mkdir(parents=True)
            cfg=asdict(Config(fold=fold,support_cap=cap))
            (out/'request.json').write_text(json.dumps(dict(config=cfg)))
            (out/'result.json').write_text(json.dumps(dict(method='aifs',fold=fold,
                selected=dict(k=201),validation=dict(r2=.78),external=dict(r2=.42))))
            (out/'history.json').write_text(json.dumps([dict(phase='alternating',index=1,k=201,validation=dict(r2=.7))]))
    rows,trajectories=summarize(tmp_path,'cap')
    assert len(rows)==2 and len(trajectories)==2
    assert all('external_r2' not in r and r['validation_r2']==pytest.approx(.78) for r in rows)
