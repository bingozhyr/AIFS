import itertools
import numpy as np
import pytest
import torch
from aifs import RuntimeConfig
from aifs.arrays import Arrays
from aifs.curvature import gradient_curvature
from aifs.quantized import augmented_ising
from aifs_experiments.neural.training import training_seed, Config


@pytest.mark.parametrize("task",["regression","classification"])
def test_glm_hessian_matches_autograd(task):
    rng = np.random.default_rng(10)
    x, w = rng.normal(size=(12,4)), rng.normal(size=(4,3))
    b, s = rng.normal(size=3), np.array([1.,0.,1.,0.])
    y = rng.normal(size=(12,3)) if task=="regression" else np.arange(12)%3
    ops = Arrays(RuntimeConfig())
    g, h = gradient_curvature(x,y,w,b,s,task,"full",ops,x.T@x/len(x))
    z = torch.tensor(s,requires_grad=True)
    xt, wt, bt = map(torch.tensor,[x,w,b])
    def loss(z):
        pred = xt@(wt*z[:,None])+bt
        return (.5*(pred-torch.tensor(y)).square().sum(1).mean() if task=="regression"
                else torch.nn.functional.cross_entropy(pred,torch.tensor(y)))
    gh = torch.autograd.functional.hessian(loss,z).detach().numpy()
    gg = torch.autograd.grad(loss(z),z)[0].detach().numpy()
    np.testing.assert_allclose(h,gh,atol=1e-12,rtol=1e-12)
    np.testing.assert_allclose(g,gg,atol=1e-12,rtol=1e-12)


def test_ising_original_energy_ranking():
    rng=np.random.default_rng(2)
    q=rng.normal(size=(5,5)); q=(q+q.T)/2
    c=rng.normal(size=5)
    matrix=augmented_ising(q,c).numpy()
    bits=np.array(list(itertools.product([0.,1.],repeat=5)))
    spins=np.column_stack((bits*2-1,np.ones(len(bits))))
    binary=.5*np.sum((bits@q)*bits,1)+bits@c
    ising=-np.sum((spins@matrix)*spins,1)
    np.testing.assert_allclose(binary-binary[0],ising-ising[0],atol=1e-12)


def test_split_energy_differences():
    from precision_split import split_ising
    m=torch.tensor([[0.,21.,-31.],[21.,0.,5.],[-31.,5.,0.]],dtype=torch.float64)
    plan=split_ising(m,target_precision=3,max_size=100,min_increment=1.)
    s=torch.tensor(list(itertools.product([-1.,1.],repeat=3)),dtype=torch.float64)
    expanded=plan.expand_spins(s).double()
    a=torch.sum((s@m)*s,1)
    b=torch.sum((expanded@plan.matrix)*expanded,1)
    torch.testing.assert_close(a-a[0],b-b[0],atol=1e-10,rtol=1e-10)


def test_legacy_increment_rounding_is_reported():
    from precision_split import adapt_precision, PrecisionConfig
    m=torch.tensor([[0.,.5,-.75],[.5,0.,.125],[-.75,.125,0.]],dtype=torch.float64)
    plan=adapt_precision(m,PrecisionConfig(target_precision=3,max_size=100,max_precision=6,
                                          quantization_mode="round"))
    s=torch.tensor(list(itertools.product([-1.,1.],repeat=3)),dtype=torch.float64)
    expanded=plan.expand_spins(s).double()
    assert not plan.metadata()["adjusted_on_increment_grid"]
    rounded=torch.round(plan.adjusted_matrix.double()/plan.increment)*plan.increment
    a=torch.sum((s@rounded)*s,1)
    b=torch.sum((expanded@plan.matrix)*expanded,1)
    torch.testing.assert_close(a-a[0],b-b[0],atol=1e-10,rtol=1e-10)


def test_neural_seed_matches_retained_fold():
    assert training_seed(Config(fold=0)) == 1419157371


def test_neural_aifs_plugin_and_optimizer_groups():
    from aifs_experiments.neural.aifs import AIFSFeatureSelection
    from aifs_experiments.neural.training import Autoencoder, build_model

    cfg = Config(hidden=(8, 6), latent=3, target_k=2)
    model = build_model(4, cfg, Autoencoder(4, cfg))
    assert isinstance(model.feature_selector, AIFSFeatureSelection)
    assert model.feature_selector.method_name == "AIFS"
    groups = model.parameter_groups(downstream_lr=cfg.learning_rate,
                                    plugin_lr=cfg.learning_rate)
    assert [group["name"] for group in groups] == ["aifs_replacement", "downstream"]
    assert "feature_selector.replacement" in model.state_dict()


def test_glm_preprocess_ignores_test_values(tmp_path):
    from aifs_experiments.data import prepare_glm
    rng=np.random.default_rng(20)
    x=rng.poisson(5,size=(30,40)); y=rng.normal(size=(30,2))
    values=dict(x=x,y=y,gene_names=np.array([f"g{i}" for i in range(40)]),
                train=np.arange(20),test=np.arange(20,30))
    np.savez(tmp_path/"raw1.npz",**values)
    values["x"]=x.copy(); values["x"][20:]*=100
    values["y"]=y.copy(); values["y"][20:]+=999
    np.savez(tmp_path/"raw2.npz",**values)
    for i in [1,2]:
        prepare_glm(tmp_path/f"raw{i}.npz",tmp_path/f"prep{i}",task="regression",hvg=10)
    for name in ["x_train","y_train","feature_names","feature_mean","feature_scale"]:
        np.testing.assert_array_equal(np.load(tmp_path/f"prep1/{name}.npy"),
                                      np.load(tmp_path/f"prep2/{name}.npy"))
