import json
import numpy as np
import pytest
from aifs_experiments.glm import run
from aifs_experiments.soft_glm import SoftGLM
from aifs_experiments.neural.training import Config, run as neural_run, load_model, evaluate


def prepared(tmp_path, classification=False):
    d = tmp_path / "data"; d.mkdir()
    rng = np.random.default_rng(4)
    x = rng.normal(size=(36,4))
    y = np.tile([0,1,2],12) if classification else x[:,:2]
    for key, a in dict(x_train=x[:24], y_train=y[:24], x_test=x[24:],y_test=y[24:],
                      feature_names=np.array(["a","b","c","d"])).items():
        np.save(d/f"{key}.npy",a)
    return d


@pytest.mark.parametrize("method",["top_weight","lasso","lasso_refit","hc","aifs_l0"])
@pytest.mark.parametrize("classification",[False,True])
def test_glm_entrypoints(tmp_path,method,classification):
    d = prepared(tmp_path,classification)
    r = run(d,tmp_path/"fit",task="liver" if classification else "cbmc",fold=0,
        method=method,target_k=2,curvature="diagonal" if method=="aifs_l0" else "full",
        max_iter=2,gate_max_epochs=2)
    assert r["k"] <= 4
    assert (tmp_path/"fit/predictor.npz").exists()
    if method == "hc":
        m = SoftGLM.load_checkpoint(tmp_path/"fit/model.pt")
        assert np.isfinite(m.predict(np.load(d/"x_test.npy"))).all()
        m.save_checkpoint(tmp_path/"fit/roundtrip.pt")
        restored = SoftGLM.load_checkpoint(tmp_path/"fit/roundtrip.pt")
        np.testing.assert_array_equal(restored.predict(np.load(d/"x_test.npy")),m.predict(np.load(d/"x_test.npy")))


def test_mrmr(tmp_path):
    d = prepared(tmp_path,True)
    assert run(d,tmp_path/"fit",task="liver",fold=0,method="mrmr",target_k=2)["k"]==2


def test_neural_stg_model():
    from aifs_experiments.neural.stg import STGFeatureSelection
    from aifs_experiments.neural.training import Autoencoder, build_model
    cfg = Config(method='stg', hidden=(8, 6), latent=3)
    model = build_model(4, cfg, Autoencoder(4, cfg))
    assert isinstance(model.feature_selector, STGFeatureSelection)


def enumeration_fastsa(matrix, initial_spins, seed, config):
    # Enumerate small test matrices to check neural training independently.
    import itertools
    states = np.array(list(itertools.product([-1,1],repeat=len(matrix))))
    energies = np.sum((states@matrix)*states,axis=1)
    return states[np.argsort(-energies)[:config.reads]], {"backend":"test_double"}


@pytest.mark.parametrize("method",["aifs","fae","stg","reconst","lassonet","hvg"])
def test_neural_entrypoints(tmp_path,method,monkeypatch):
    import aifs.solvers
    monkeypatch.setattr(aifs.solvers,"fastsa",enumeration_fastsa)
    d = tmp_path/"data"; d.mkdir()
    rng = np.random.default_rng(4)
    for name, n in [("x_train",12),("x_validation",6),("x_external",6)]:
        np.save(d/f"{name}.npy",rng.normal(size=(n,4)).astype("float32"))
    np.save(d/"feature_names.npy",np.array(["a","b","c","d"]))
    np.save(d/"hvg_order.npy",np.arange(4))
    cfg = Config(method=method,hidden=(8,6),latent=3,batch_size=4,pretrain_epochs=1,
        rounds=1,theta_batches=1,qubo_batches=1,fixed_epochs=1,baseline_epochs=2,
        eval_every=1,target_k=2,temperature_points=5)
    result = neural_run(d,tmp_path/"fit",cfg)
    assert np.isfinite(result["external"]["r2"])
    assert json.loads((tmp_path/"fit/history.json").read_text())
    if method == "aifs":
        updates = [json.loads(line) for line in (tmp_path/"fit/qubo_updates.jsonl").read_text().splitlines()]
        assert updates and "capped_energy" in updates[0]
    assert (tmp_path/"fit/model.pt").exists()
    model, loaded_cfg, names = load_model(tmp_path/"fit/model.pt")
    external = evaluate(model,np.load(d/"x_external.npy"),loaded_cfg)
    assert external["r2"] == pytest.approx(result["external"]["r2"])
