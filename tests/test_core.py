import itertools
import sys
import types
import numpy as np
import pytest
from aifs import AIFS, AIFSConfig, RuntimeConfig, SAConfig
from aifs.arrays import Arrays
from aifs.solvers import solve, separable, fastsa
from aifs.config import resolve_solver_backend
from aifs_experiments.data import seed_for
from aifs_experiments.evaluation import metrics, nearest


def test_seed_and_routing():
    assert seed_for("liver", 0) == seed_for("liver", 0)
    assert len({seed_for(t,f) for t in ["liver","retina"] for f in range(5)}) == 10
    assert resolve_solver_backend("sa", "cuda:0") == "kaiwu"
    assert resolve_solver_backend("split_sa", "cuda:0") == "kaiwu_split_fast_sa"
    with pytest.raises(ValueError):
        resolve_solver_backend("unknown", "cpu")


@pytest.mark.parametrize("task,expected", [
    ("cbmc", (1112720931, 1637782500, 138853566, 427367561, 1676423109)),
    ("pbmc", (1761382043, 763281469, 1240623155, 1730097711, 1461564154)),
    ("pancreas", (1852604614, 1296624976, 89047166, 1164276664, 647493284)),
    ("liver", (1166321221, 1123275487, 1436077859, 1507134164, 171490001)),
    ("retina", (1460143543, 1708414384, 2089329338, 1845902338, 1607440527)),
])
def test_benchmark_fold_seeds(task, expected):
    assert tuple(seed_for(task, fold) for fold in range(5)) == expected


def test_custom_seed_namespace_and_aliases():
    import hashlib
    import json

    for task, alias in (("cbmc", "cbmc_seurat"), ("pbmc", "pbmc_protein")):
        for base in (0, 7):
            for fold in range(5):
                assert seed_for(task, fold, base) == seed_for(alias, fold, base)
        payload = json.dumps([7, alias, 3, "aifs-sa"], sort_keys=True)
        expected = int(hashlib.sha256(payload.encode()).hexdigest()[:8], 16) % (2**31 - 1)
        assert seed_for(task, 3, 7) == expected


def test_separable_matches_enumeration():
    ops = Arrays(RuntimeConfig())
    rng = np.random.default_rng(3)
    q, c = np.diag(rng.normal(size=6)), rng.normal(size=6)
    initial = np.ones(6)
    a, _ = separable(q,c,initial,0,ops,SAConfig())
    b, _ = solve(q,c,initial,0,ops,SAConfig(backend="exact"))
    np.testing.assert_array_equal(a,b)
    q[0,1] = .5
    with pytest.raises(ValueError):
        separable(q,c,initial,0,ops,SAConfig())


def test_fit_roundtrip_and_scaling(tmp_path):
    rng = np.random.default_rng(4)
    x = rng.normal(size=(35,5))
    y = x[:,:2] @ np.array([[1.,2.],[3.,-1.]]) + rng.normal(size=(35,2))*.02
    cfg = AIFSConfig(max_iter=4, patience=2, sa=SAConfig(backend="exact"))
    model = AIFS(cfg).fit(x,y)
    model.save(tmp_path / "model")
    restored = AIFS.load(tmp_path / "model")
    np.testing.assert_allclose(model.predict(x), restored.predict(x))
    assert model.metadata_["effective_ridge"] == pytest.approx(len(x)*cfg.ridge_alpha)
    np.testing.assert_allclose(model.coef_[~model.get_support()],0)
    assert np.isfinite(model.latent_coef_).all()


def test_multiclass_fit():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(36,4)); y = np.tile(["a","b","c"],12)
    model = AIFS(AIFSConfig(task="classification", max_iter=1, sa=SAConfig(backend="exact"))).fit(x,y)
    np.testing.assert_allclose(model.predict_proba(x).sum(1), 1)


def test_external_labels_and_train_only_selection():
    m = metrics(np.array(["a","b","unseen"]), np.array(["a","c","a"]),
                "classification", classes=np.array(["a","b","c"]), external=True)
    assert m["excluded_cells"] == 1 and m["evaluated_cells"] == 2
    rows = [dict(k=9,train_score=.8,penalty=.1,internal={"r2":-10}),
            dict(k=11,train_score=.7,penalty=.01,internal={"r2":1})]
    assert nearest(rows,10) is rows[0]


def test_fastsa_contract(monkeypatch):
    seen = {}
    class Optimizer:
        def __init__(self, **kw): seen.update(kw)
        def solve(self, matrix, **kw):
            seen.update(kw)
            return np.ones((3,len(matrix)),dtype="int8")
    monkeypatch.delenv("KAIWU_USER_ID", raising=False)
    monkeypatch.delenv("KAIWU_SDK_CODE", raising=False)
    monkeypatch.setitem(sys.modules,"kaiwu",types.SimpleNamespace(
        classical=types.SimpleNamespace(FastSimulatedAnnealingOptimizer=Optimizer)))
    matrix = np.array([[0.,.2,.1],[.2,0.,-.3],[.1,-.3,0.]])
    spins, info = fastsa(matrix,np.array([1,-1,1]),123,SAConfig())
    assert seen["size_limit"] == 32 and seen["rand_seed"] == 123
    assert seen["process_num"] == seen["thread_num"] == 1
    assert seen["init_solution"].shape == (32,2)
    assert info["returned_candidates"] == 3


def test_round_split_energy_consistency():
    import torch
    from precision_split import adapt_precision, PrecisionConfig
    matrix = torch.tensor([[0.,.2,-.7],[.2,0.,.1],[-.7,.1,0.]], dtype=torch.float64)
    plan = adapt_precision(matrix, PrecisionConfig(target_precision=4, max_size=40,
        max_precision=7, quantization_mode="round", planning_backend="cpu"))
    spins = torch.tensor(list(itertools.product([-1,1],repeat=3)),dtype=torch.int8)
    expanded = plan.expand_spins(spins)
    restored = plan.restore_spins(expanded)
    assert torch.equal(spins, restored)
    assert len(plan.matrix) <= 40
    assert torch.isfinite(plan.matrix).all()
