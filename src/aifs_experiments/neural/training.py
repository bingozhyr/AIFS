"""Shared scRNA-to-MERFISH training, selection, and evaluation workflow."""
from dataclasses import asdict, dataclass
from pathlib import Path
import copy
import hashlib
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from aifs.checkpoint import save_json, file_hash
from .base import BaseFeatureSelectionPlugin, FeatureSelectionOutput
from .wrapper import FeatureSelectionModelWrapper
from .aifs import AIFSFeatureSelection
from .aifs_solver import QUBOSolverConfig
from .stg import STGFeatureSelection
from .reconst import ReconSTFeatureSelection
from .fae import FractalAutoencoderFeatureSelection, FractalAutoencoderModel


@dataclass
class Config:
    method: str = "aifs"
    fold: int = 0
    seed: int = 7
    cv_seed: int = 20260714
    device: str = "cpu"
    threads: int = 1
    hidden: tuple = (512, 256)
    latent: int = 200
    dropout: float = .05
    batch_size: int = 256
    learning_rate: float = .001
    weight_decay: float = 1e-5
    pretrain_epochs: int = 1800
    rounds: int = 50
    theta_batches: int = 48
    qubo_batches: int = 48
    fixed_epochs: int = 250
    baseline_epochs: int = 300
    eval_every: int = 10
    target_k: int = 200
    cardinality_penalty: float = .001
    ema: float = .95
    support_cap: int | None = 3
    curvature: str = "full"
    backend: str = "sa"
    reads: int = 32
    temperature_points: int = 300
    precision_size: int = 1123
    quantization_mode: str = "standard"
    precision_search: str = "legacy"
    penalty: float | None = None
    gate_learning_rate: float = .01
    fae_lambda1: float = 4.
    fae_lambda2: float = .01
    lassonet_M: float = 10.
    lassonet_momentum: float = .9
    lassonet_grad_clip: float = 5.


def training_seed(cfg):
    payload = dict(algorithm="sha256-v1", root_seed=cfg.seed,
        namespace="scrna_merfish.cv.training", components=[cfg.cv_seed, 5, cfg.fold])
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    return int.from_bytes(hashlib.sha256(encoded).digest()[:8], "big") % (2**31-1)


class Autoencoder(nn.Module):
    def __init__(self, d, cfg):
        super().__init__()
        a, b = cfg.hidden
        self.encoder = nn.Sequential(nn.Linear(d,a), nn.LeakyReLU(.3, inplace=True),
            nn.Dropout(cfg.dropout), nn.Linear(a,b), nn.LeakyReLU(.3, inplace=True),
            nn.Dropout(cfg.dropout), nn.Linear(b,cfg.latent))
        self.decoder = nn.Sequential(nn.Linear(cfg.latent,b), nn.LeakyReLU(.3, inplace=True),
            nn.Dropout(cfg.dropout), nn.Linear(b,a), nn.LeakyReLU(.3, inplace=True), nn.Linear(a,d))

    def forward(self, x):
        return self.decoder(self.encoder(x))


class FixedMask(BaseFeatureSelectionPlugin):
    def __init__(self, mask):
        super().__init__(len(mask))
        self.register_buffer("mask", torch.as_tensor(mask, dtype=torch.float32))

    def scores(self):
        return self.mask

    def select(self, x, *, training=None):
        return FeatureSelectionOutput(x=x*self.mask, mask=self.mask)


def build_model(d, cfg, downstream, hvg_order=None):
    if cfg.method == "aifs":
        selector = AIFSFeatureSelection(d, cardinality_penalty=cfg.cardinality_penalty,
            target_k=cfg.target_k, qubo_ema_decay=cfg.ema, curvature=cfg.curvature)
    elif cfg.method == "stg":
        selector = STGFeatureSelection(d, penalty=cfg.penalty if cfg.penalty is not None else .00166666333333333)
    elif cfg.method == "reconst":
        selector = ReconSTFeatureSelection(d, l1_lambda=cfg.penalty if cfg.penalty is not None else .133333333333333)
    elif cfg.method == "fae":
        selector = FractalAutoencoderFeatureSelection(d, target_k=cfg.target_k, lambda2=cfg.fae_lambda2)
        return FractalAutoencoderModel(selector, downstream, lambda1=cfg.fae_lambda1)
    elif cfg.method == "lassonet":
        from .lassonet import LassoNetFeatureSelection, LassoNetModel
        return LassoNetModel(LassoNetFeatureSelection(d, output_dim=d), downstream)
    elif cfg.method == "hvg":
        if hvg_order is None or not np.array_equal(np.sort(hvg_order), np.arange(d)):
            raise ValueError("HVG requires a complete train-only hvg_order.npy ranking")
        mask = np.zeros(d)
        mask[hvg_order[:cfg.target_k]] = 1
        selector = FixedMask(mask)
    else:
        raise ValueError("Unknown neural method")
    return FeatureSelectionModelWrapper(selector, downstream)


@torch.no_grad()
def evaluate(model, x, cfg):
    """Global R2 computed over all cell-by-gene entries in the neural experiment."""
    model.eval()
    sx = sy = xx = yy = xy = sse = 0.
    n = 0
    with model.feature_selector.use_eval_mode("hard"):
        for start in range(0, len(x), cfg.batch_size):
            target = torch.as_tensor(np.array(x[start:start+cfg.batch_size]), device=cfg.device)
            predicted = model(target)
            a, b = predicted.double(), target.double()
            n += b.numel()
            sx += float(a.sum()); sy += float(b.sum())
            xx += float((a*a).sum()); yy += float((b*b).sum())
            xy += float((a*b).sum()); sse += float(((a-b)**2).sum())
    denom = max((xx-sx*sx/n)*(yy-sy*sy/n), 0)**.5
    return dict(mse=sse/n, r2=1-sse/max(yy-sy*sy/n, 1e-30),
                pearsonr=(xy-sx*sy/n)/denom if denom else None)


def selected_mask(selector):
    if isinstance(selector, ReconSTFeatureSelection):
        return selector.hard_mask(threshold=selector.hard_threshold)
    return selector.hard_mask()


def cycle(loader):
    while True:
        yield from loader


def run(data, output, cfg, *, initialization=None):
    from ..validation import validate_neural
    validate_neural(cfg)
    if not 0 <= cfg.fold < 5 or min(cfg.batch_size, cfg.eval_every, cfg.threads) < 1:
        raise ValueError("Invalid fold, batch size, evaluation interval or thread count")
    data, out = Path(data), Path(output)
    if out.exists() and any(out.iterdir()):
        raise ValueError("Training requires an empty output directory")
    out.mkdir(parents=True, exist_ok=True)
    from ..data import load_neural_fold
    x, val, ext, names, train_hash, data_hashes = load_neural_fold(data)
    x = np.array(x, dtype=np.float32)
    for matrix in (x, val, ext):
        if (matrix.ndim != 2 or not len(matrix) or matrix.shape[1] != len(names)
                or matrix.dtype != np.float32 or not np.isfinite(matrix).all()):
            raise ValueError("Neural matrices must be finite nonempty float32 arrays with aligned genes")
    if x.shape[1] != len(names) or not 1 <= cfg.target_k <= x.shape[1]:
        raise ValueError("Invalid feature ordering or target_k")
    effective = training_seed(cfg)
    torch.set_num_threads(cfg.threads)
    torch.manual_seed(effective)
    np.random.seed(effective)
    if cfg.device.startswith("cuda"):
        torch.cuda.manual_seed_all(effective)
    save_json(out / "request.json", dict(config=asdict(cfg), effective_seed=effective,
        data=data_hashes,
        initialization_sha256=file_hash(initialization) if initialization else None))
    loader = DataLoader(torch.from_numpy(x), batch_size=cfg.batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(effective), num_workers=0)
    downstream = Autoencoder(x.shape[1], cfg).to(cfg.device)
    if initialization:
        state = torch.load(initialization, map_location="cpu", weights_only=True)
        if state.get("feature_names") != names.tolist():
            raise ValueError("Initialization has a different feature ordering")
        if state.get("fold") != cfg.fold or state.get("train_sha256") != train_hash:
            raise ValueError("Initialization belongs to different training cells or fold")
        downstream.load_state_dict(state["state"])
    else:
        opt = torch.optim.Adam(downstream.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
        downstream.train()
        for _ in range(cfg.pretrain_epochs):
            for batch in loader:
                batch = batch.to(cfg.device)
                opt.zero_grad(set_to_none=True)
                F.mse_loss(downstream(batch), batch).backward()
                opt.step()
        initial_state = {k:v.detach().cpu().clone() for k,v in downstream.state_dict().items()}
        torch.save(dict(state=initial_state, feature_names=names.tolist(), fold=cfg.fold,
                        train_sha256=train_hash), out / "initialization.pt")
        # Selection is an independently seeded run from the same pretrained head.
        torch.manual_seed(effective)
        if cfg.device.startswith("cuda"):
            torch.cuda.manual_seed_all(effective)
        downstream = Autoencoder(x.shape[1], cfg).to(cfg.device)
        downstream.load_state_dict(initial_state)
        loader = DataLoader(torch.from_numpy(x), batch_size=cfg.batch_size, shuffle=True,
                            generator=torch.Generator().manual_seed(effective), num_workers=0)
    order = np.load(data / "hvg_order.npy", allow_pickle=False) if (data / "hvg_order.npy").exists() else None
    model = build_model(x.shape[1], cfg, downstream, order).to(cfg.device)
    if cfg.method == "lassonet":
        groups = model.parameters()
    else:
        plugin_args = {"gate_lr":cfg.gate_learning_rate} if cfg.method == "stg" else {}
        groups = model.parameter_groups(downstream_lr=cfg.learning_rate,
            downstream_weight_decay=cfg.weight_decay, plugin_lr=cfg.learning_rate,
            plugin_weight_decay=cfg.weight_decay, plugin_group_kwargs=plugin_args)
    opt = (torch.optim.SGD(groups, lr=cfg.learning_rate, momentum=cfg.lassonet_momentum,
                          weight_decay=cfg.weight_decay) if cfg.method == "lassonet" else
           torch.optim.Adam(groups, lr=cfg.learning_rate, weight_decay=cfg.weight_decay))

    def step(batch):
        model.train()
        batch = batch.to(cfg.device)
        opt.zero_grad(set_to_none=True)
        loss = F.mse_loss(model(batch), batch) if cfg.method=="lassonet" else model.compute_loss(batch,batch)[0]
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite neural training loss")
        loss.backward()
        if cfg.method == "lassonet":
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.lassonet_grad_clip)
        opt.step()
        if cfg.method == "lassonet":
            model.prox(lambda_=cfg.learning_rate*(cfg.penalty if cfg.penalty is not None else 50), M=cfg.lassonet_M)
        model.feature_selector.after_optimizer_step()

    history = []
    if cfg.method == "aifs":
        save_json(out / "initial_metrics.json", dict(
            k=int(selected_mask(model.feature_selector).sum()), validation=evaluate(model,val,cfg)))
    def record(phase, index, final=False):
        k = int(selected_mask(model.feature_selector).sum())
        row = dict(phase=phase, index=index, k=k)
        candidate = index % cfg.eval_every == 0 or final
        if phase == "alternating" or candidate:
            row["validation"] = evaluate(model, val, cfg)
        if candidate:
            dest = f"candidate_{len(history):05d}.pt"
            row["checkpoint"] = dest
            state = {k:v.detach().cpu().clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v)
                     for k,v in model.state_dict().items()}
            torch.save(dict(state=state, config=asdict(cfg),
                            feature_names=names.tolist()), out / dest)
        history.append(row)
        save_json(out / "history.json", history)

    if cfg.method == "aifs":
        theta = cycle(loader)
        qloader = DataLoader(torch.from_numpy(x), batch_size=cfg.batch_size, shuffle=True,
            generator=torch.Generator().manual_seed(effective+7919), num_workers=0)
        qubo = cycle(qloader)
        solver_cfg = QUBOSolverConfig(backend=cfg.backend, sa_num_reads=cfg.reads,
            sa_num_sweeps=cfg.temperature_points, max_size=cfg.precision_size,
            quantization_mode=cfg.quantization_mode, precision_search=cfg.precision_search)
        for iteration in range(1, cfg.rounds+1):
            for _ in range(cfg.theta_batches):
                step(next(theta))
            model.train()
            flags = [(p, p.requires_grad) for p in model.parameters()]
            try:
                for p, _ in flags:
                    p.requires_grad_(False)
                for update in range(1, cfg.qubo_batches+1):
                    batch = next(qubo).to(cfg.device)
                    terms = model.feature_selector.build_qubo_terms(
                        lambda s:F.mse_loss(model.downstream(model.feature_selector.apply_mask(batch,s)),batch))
                    solution = model.feature_selector.solve_qubo(terms,
                        max_support_changes=cfg.support_cap, solver_config=solver_cfg,
                        seed=effective+(iteration-1)*cfg.qubo_batches+update)
                    with torch.no_grad():
                        proposed_loss = float(F.mse_loss(model.downstream(
                            model.feature_selector.apply_mask(batch, solution.mask)), batch))
                    with (out / "qubo_updates.jsonl").open("a") as stream:
                        stream.write(json.dumps(dict(round=iteration, update=update,
                            k=int(solution.mask.sum()), changed=solution.changed,
                            seed=solution.seed, base_loss=terms.base_loss,
                            proposed_loss=proposed_loss, raw_energy=solution.raw_energy,
                            capped_energy=solution.energy))+"\n")
                    model.feature_selector.apply_solution(solution)
            finally:
                for p, flag in flags:
                    p.requires_grad_(flag)
            record("alternating", iteration, iteration==cfg.rounds)
        epochs, phase = cfg.fixed_epochs, "fixed_support"
    else:
        epochs, phase = cfg.baseline_epochs, "baseline"
    for epoch in range(1, epochs+1):
        for batch in loader:
            step(batch)
        record(phase, epoch, epoch==epochs)
    anchor = float(np.median([r["k"] for r in history]))
    eligible = [r for r in history if "checkpoint" in r and abs(r["k"]-anchor)<=5]
    if not eligible:
        raise RuntimeError("No periodic checkpoint satisfies the training-stability rule")
    selected = max(eligible, key=lambda r:r["validation"]["r2"])
    payload = torch.load(out / selected["checkpoint"], weights_only=True, map_location="cpu")
    model.load_state_dict(payload["state"])
    model.to(cfg.device)
    torch.save(payload, out / "model.pt")
    mask = selected_mask(model.feature_selector).detach().cpu().numpy().astype(bool)
    np.save(out / "selected_genes.npy", names[mask], allow_pickle=False)
    result = dict(method=cfg.method, fold=cfg.fold, selected=selected, stability_median_k=anchor,
        validation=evaluate(model,val,cfg), external=evaluate(model,ext,cfg), effective_seed=effective)
    save_json(out / "result.json", result)
    return result


def load_model(path, device="cpu"):
    """Load a final neural predictor without needing any training matrix."""
    from dataclasses import replace
    payload = torch.load(path, weights_only=True, map_location="cpu")
    cfg = replace(Config(**payload["config"]), device=device)
    d = len(payload["feature_names"])
    order = None
    if cfg.method == "hvg":
        mask = payload["state"]["feature_selector.mask"].numpy().astype(bool)
        order = np.r_[np.flatnonzero(mask), np.flatnonzero(~mask)]
    model = build_model(d,cfg,Autoencoder(d,cfg),order)
    model.load_state_dict(payload["state"])
    model.to(device).eval()
    model.feature_selector.eval_mode = "hard"
    return model, cfg, payload["feature_names"]
