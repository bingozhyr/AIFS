import json
import sys
from types import SimpleNamespace
import numpy as np
import pytest
from aifs import SAConfig, CIMConfig, RuntimeConfig
from aifs.arrays import Arrays
from aifs_experiments.data import validate_partition


def test_cim_official_signature_and_excess_samples(tmp_path,monkeypatch):
    from aifs.solvers import solve
    manager=SimpleNamespace(save_dir="previous")
    class CIM:
        def __init__(self,task_name,wait,interval,project_no,task_mode,sample_number,
                     sample_sort_mode,priority):
            assert task_mode=="sample" and sample_number==32
            assert project_no=="test-project"
            assert wait is True
        def solve(self,matrix,**kwargs):
            return np.ones((35,len(matrix)),dtype=np.int8)
    monkeypatch.setitem(sys.modules,"kaiwu",SimpleNamespace(
        cim=SimpleNamespace(CIMOptimizer=CIM),common=SimpleNamespace(CheckpointManager=manager)))
    monkeypatch.delenv("KAIWU_USER_ID",raising=False)
    monkeypatch.delenv("KAIWU_SDK_CODE",raising=False)
    cfg=SAConfig(backend="cim",cim=CIMConfig(project_no="test-project",save_dir=str(tmp_path)))
    chosen,info=solve(np.eye(3),np.array([-.1,.4,-.5]),np.ones(3),10,Arrays(RuntimeConfig()),cfg)
    assert info["sample_count_mismatch"] and info["returned_candidates"]==35
    assert manager.save_dir=="previous"
    assert chosen.shape==(3,)


def test_plot_completed_results(tmp_path):
    from aifs_experiments.plotting import plot_results
    root=tmp_path/"results"
    for i,(method,lr) in enumerate([("aifs_l0",.01),("hc",.01),("hc",.1)]):
        folder=root/str(i); folder.mkdir(parents=True)
        row=dict(task="cbmc",fold=0,method=method,backend="sa",curvature="full",
            train_score=.7,penalty=.01,k=3,learning_rate=lr,
            internal=dict(r2=.6),external={})
        (folder/"result.json").write_text(json.dumps(row))
    plot_results(root,tmp_path/"figures",targets=[3])
    assert (tmp_path/"figures/cbmc.pdf").stat().st_size>1000
    rows=json.loads((tmp_path/"figures/selected_points.json").read_text())
    assert set(r["method"] for r in rows)=={"aifs_l0_sa_full","hc_lr0.01"}
    plot_results(root,tmp_path/"no_external",targets=[3],external="missing")
    assert not (tmp_path/"no_external/cbmc.pdf").exists()


@pytest.mark.parametrize("indices",[np.array([-1,1]),np.array([0,0]),np.array([0.,1.]),np.array([0,5])])
def test_invalid_partition(indices):
    with pytest.raises(ValueError):
        validate_partition(indices,np.array([2,3]),5)
