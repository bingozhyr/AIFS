"""Upstream L0Dense: stochastic training, deterministic soft evaluation."""
from dataclasses import dataclass, asdict
from pathlib import Path
import copy
import math
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics import accuracy_score, f1_score, r2_score
from .full_feature import fit_full_feature_head
from . import l0_dense as upstream

UPSTREAM_COMMIT = "39a5fe68062c9b8540dba732339c1f5def451f1b"


@dataclass(frozen=True)
class SoftConfig:
    method: str = "hard_concrete"
    task: str = "regression"
    optimizer: str = "adam"
    initialization: str = "full_fit"
    full_fit_max_iter: int = 512
    full_fit_tol: float = 1e-4
    penalty: float = 0.
    temperature: float = 2/3
    droprate_init: float = .1
    local_rep: bool = True
    learning_rate: float = .01
    gate_learning_rate: float | None = None
    ridge_alpha: float = 1e-5
    max_epochs: int | None = None
    patience: int = 128
    tol: float = 1e-6
    seed: int = 0
    dtype: str = "float64"
    device: str = "cpu"
    batch_size: int | None = 512

    def validate(self):
        if self.batch_size is not None and (not isinstance(self.batch_size, int) or self.batch_size < 1):
            raise ValueError("batch_size must be positive or None")
        if self.method != "hard_concrete" or self.task not in ("regression", "classification"):
            raise ValueError("Unknown method or task")
        if self.optimizer not in ("adam", "sgd") or self.initialization not in ("full_fit", "random"):
            raise ValueError("Unknown optimizer or initialization")
        for name in ("penalty", "ridge_alpha", "tol"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(name)
        for name in ("temperature", "learning_rate", "full_fit_tol"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(name)
        if self.gate_learning_rate is not None and (not math.isfinite(self.gate_learning_rate) or self.gate_learning_rate <= 0):
            raise ValueError("gate_learning_rate")
        if not 0 <= self.droprate_init < 1:
            raise ValueError("Gate initialization")
        if not isinstance(self.patience, int) or self.patience < 1 or self.full_fit_max_iter < 1:
            raise ValueError("Iteration counts must be positive")
        if self.max_epochs is not None and (not isinstance(self.max_epochs, int) or self.max_epochs < 1):
            raise ValueError("max_epochs")
        if not isinstance(self.local_rep, bool) or not isinstance(self.seed, int) or not 0 <= self.seed < 2**63-2:
            raise ValueError("local_rep or seed")
        if self.dtype not in ("float32", "float64") or torch.device(self.device).type not in ("cpu", "cuda"):
            raise ValueError("dtype or device")


class NativeL0Dense(upstream.L0Dense):
    """Upstream hard-concrete layer with device-aware, seeded sampling."""
    def get_eps(self, size):
        shape = tuple(size.shape) if isinstance(size, torch.Tensor) else tuple(size)
        return torch.empty(shape, dtype=self.weights.dtype, device="cpu").uniform_(
            upstream.epsilon, 1-upstream.epsilon, generator=self.generator).to(self.weights.device)


class SoftGLM:
    def __init__(self, config=None):
        self.config = config or SoftConfig()
        self.config.validate()

    def _initialize(self, n_features, n_outputs):
        self.n_features_in_, self.n_outputs_ = n_features, n_outputs
        old_dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(getattr(torch, self.config.dtype))
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(self.config.seed)
                self.layer_ = NativeL0Dense(n_features, n_outputs, bias=True,
                    weight_decay=self.config.ridge_alpha, droprate_init=self.config.droprate_init,
                    temperature=self.config.temperature, local_rep=self.config.local_rep,
                    lamba=self.config.penalty*self.n_train_/n_outputs)
                generator = torch.Generator(device="cpu").manual_seed(self.config.seed+1)
                drop = self.config.droprate_init or .5
                with torch.no_grad():
                    self.layer_.qz_loga.normal_(math.log1p(-drop)-math.log(drop), .01, generator=generator)
        finally:
            torch.set_default_dtype(old_dtype)
        self.layer_.to(device=self.config.device, dtype=getattr(torch, self.config.dtype))
        self.layer_.generator = torch.Generator(device="cpu").manual_seed(self.config.seed+2)
        self.layer_.floatTensor = lambda *shape: self.layer_.weights.new_empty(shape)

    def gate_parameter(self):
        return self.layer_.qz_loga

    def deterministic_gates(self):
        return self.layer_.sample_z(1, sample=False)[0]

    def open_probabilities(self):
        return 1-self.layer_.cdf_qz(0.)

    def regularization_loss(self):
        return -self.layer_.regularization()/self.n_train_

    def weight_penalty(self):
        weights = self.layer_.weights.square()
        return self.config.ridge_alpha/(2*self.n_train_)*(
            (weights*self.open_probabilities()[:, None]).sum()+self.layer_.bias.square().sum())

    def _task_loss(self, prediction, y):
        return .5*(prediction-y).square().sum(1).mean() if self.config.task == "regression" else F.cross_entropy(prediction, y)

    def _x_tensor(self, x):
        x = np.asarray(x)
        if x.ndim != 2 or x.shape[1] != self.n_features_in_ or not np.isfinite(x).all():
            raise ValueError("Invalid feature matrix")
        return torch.as_tensor(np.array(x, copy=True, order="C"), dtype=self.layer_.weights.dtype, device=self.layer_.weights.device)

    @torch.no_grad()
    def _soft_evaluation(self, x, y):
        prior = self.layer_.training
        try:
            self.layer_.eval()
            prediction = self.layer_(x)
        finally:
            self.layer_.train(prior)
        gates = self.deterministic_gates()
        loss, reg = float(self._task_loss(prediction, y)), float(self.regularization_loss())
        row = dict(soft_loss=loss, regularization=reg, soft_objective=loss+reg,
                   weight_penalty=float(self.weight_penalty()),
                   expected_selection_penalty=float(self.config.penalty*self.open_probabilities().sum()),
                   k=int((gates>0).sum()), expected_k=float(self.open_probabilities().sum()),
                   soft_gate_sum=float(gates.sum()), saturated_zero=int((gates==0).sum()),
                   saturated_one=int((gates==1).sum()))
        if not math.isfinite(row['soft_objective']):
            raise FloatingPointError("Non-finite soft objective")
        if self.config.task == "regression":
            row['train_r2'] = float(r2_score(y.cpu().numpy(), prediction.cpu().numpy()))
        else:
            pred = prediction.argmax(1).cpu().numpy()
            row['train_accuracy'] = float(accuracy_score(y.cpu().numpy(), pred))
            row['train_macro_f1'] = float(f1_score(y.cpu().numpy(), pred, labels=np.arange(len(self.classes_)), average='macro', zero_division=0))
        return row

    def fit(self, x, y, *, callback=None, initial_head=None):
        self.config.validate()
        x, target = np.array(x, copy=True), np.array(y, copy=True)
        if x.ndim != 2 or min(x.shape)<1 or len(x)<2 or len(x)!=len(target) or target.ndim not in (1, 2):
            raise ValueError("Invalid X/y")
        self.n_train_, self.target_was_1d_ = len(x), target.ndim==1
        if self.config.task == "classification":
            if target.ndim != 1:
                raise ValueError("Classification target must be one-dimensional")
            self.classes_, codes = np.unique(target, return_inverse=True)
            if len(self.classes_)<2:
                raise ValueError("At least two training classes are required")
            self._initialize(x.shape[1], len(self.classes_))
            yt = torch.as_tensor(codes, dtype=torch.long, device=self.config.device)
        else:
            if not np.isfinite(target).all():
                raise ValueError("Non-finite regression target")
            target = target[:, None] if target.ndim==1 else target
            self._initialize(x.shape[1], target.shape[1])
            yt = torch.as_tensor(target, dtype=self.layer_.weights.dtype, device=self.config.device)
        xt = self._x_tensor(x)
        if self.config.initialization == "full_fit":
            initial = initial_head or fit_full_feature_head(x, y, self.config)
            w, b = np.asarray(initial['coef']), np.asarray(initial['intercept'])
            if w.shape != (self.n_outputs_, self.n_features_in_) or b.shape != (self.n_outputs_,):
                raise ValueError("Full-fit shape mismatch")
            if not np.isfinite(w).all() or not np.isfinite(b).all():
                raise ValueError("Non-finite full-fit parameters")
            if self.config.task == "classification" and not np.array_equal(initial['classes'], self.classes_):
                raise ValueError("Full-fit class order mismatch")
            with torch.no_grad():
                self.layer_.weights.copy_(torch.as_tensor(w.T, dtype=self.layer_.weights.dtype))
                self.layer_.bias.copy_(torch.as_tensor(b, dtype=self.layer_.bias.dtype))
            self.initialization_ = copy.deepcopy(initial['metadata'])
        else:
            if initial_head is not None:
                raise ValueError("initial_head requires full_fit initialization")
            self.initialization_ = dict(method='random')
        groups = [dict(params=[self.layer_.weights, self.layer_.bias], lr=self.config.learning_rate),
                  dict(params=[self.gate_parameter()], lr=self.config.gate_learning_rate or self.config.learning_rate)]
        optimizer = (torch.optim.Adam(groups, weight_decay=0., foreach=False) if self.config.optimizer=='adam'
                     else torch.optim.SGD(groups, momentum=0., weight_decay=0.))
        initial = self._soft_evaluation(xt, yt)
        self.best_objective_, self.best_epoch_, self.n_epochs_ = initial['soft_objective'], 0, 0
        best = copy.deepcopy(self.layer_.state_dict())
        self.history_, stale = [], 0
        previous = (self.deterministic_gates()>0).detach().clone()

        def record(row):
            self.history_.append(dict(row))
            if callback:
                callback(dict(row))

        record(dict(initial, epoch=0, stale_epochs=0, support_changes=0, best_epoch=0,
                    optimizer_steps=0, batches_this_epoch=0, samples_this_epoch=0,
                    stochastic_objective_before_step=None))
        batch_size = self.config.batch_size or self.n_train_
        shuffle = torch.Generator(device='cpu').manual_seed(self.config.seed + 1009)
        self.optimizer_steps_ = 0
        self.layer_.train()
        while self.config.max_epochs is None or self.n_epochs_ < self.config.max_epochs:
            order = (torch.randperm(self.n_train_, generator=shuffle).to(xt.device)
                     if self.config.batch_size is not None else torch.arange(self.n_train_, device=xt.device))
            stochastic_mean = torch.zeros((), dtype=xt.dtype, device=xt.device)
            batches = 0
            for start in range(0, self.n_train_, batch_size):
                index = order[start:start + batch_size]
                optimizer.zero_grad(set_to_none=True)
                # Each batch estimates the same mean-loss + full regularizer objective.
                # Keep n_train_ unchanged: HC/ridge scaling must not use batch size.
                objective = self._task_loss(self.layer_(xt[index]), yt[index]) + self.regularization_loss()
                if not torch.isfinite(objective):
                    raise FloatingPointError("Non-finite stochastic objective")
                objective.backward()
                if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in self.layer_.parameters()):
                    raise FloatingPointError("Non-finite gradient")
                optimizer.step()
                self.layer_.constrain_parameters()
                self.optimizer_steps_ += 1
                batches += 1
                stochastic_mean += objective.detach() * (len(index) / self.n_train_)
            self.n_epochs_ += 1
            values = self._soft_evaluation(xt, yt)
            improvement = self.best_objective_-values['soft_objective']
            stale = 0 if improvement>0 and improvement>=self.config.tol else stale+1
            if improvement>0:
                self.best_objective_, self.best_epoch_ = values['soft_objective'], self.n_epochs_
                best = copy.deepcopy(self.layer_.state_dict())
            current = (self.deterministic_gates()>0).detach()
            changes = int((current != previous).sum())
            previous = current.clone()
            record(dict(values, epoch=self.n_epochs_, stale_epochs=stale, support_changes=changes,
                        best_epoch=self.best_epoch_, optimizer_steps=self.optimizer_steps_,
                        batches_this_epoch=batches, samples_this_epoch=self.n_train_,
                        stochastic_objective_before_step=float(stochastic_mean)))
            if stale >= self.config.patience:
                self.stop_reason_ = 'soft_objective_patience'
                break
        else:
            self.stop_reason_ = 'max_epochs'
        self.layer_.load_state_dict(best)
        self.layer_.eval()
        self._export_parameters()
        self.final_training_metrics_ = self._soft_evaluation(xt, yt)
        return self

    def _export_parameters(self):
        self.gate_values_ = self.deterministic_gates().detach().cpu().numpy().copy()
        self.support_ = self.gate_values_>0
        self.raw_coef_ = self.layer_.weights.detach().cpu().numpy().T.copy()
        # Export effective weights, so standalone predictions preserve soft scaling.
        self.coef_ = self.raw_coef_*self.gate_values_[None, :]
        self.intercept_ = self.layer_.bias.detach().cpu().numpy().copy()

    def get_support(self):
        return self.support_.copy()

    @torch.no_grad()
    def decision_function(self, x):
        if not hasattr(self, 'support_'):
            raise RuntimeError("Fit or load a checkpoint first")
        self.layer_.eval()
        return self.layer_(self._x_tensor(x)).cpu().numpy()

    def predict(self, x):
        scores = self.decision_function(x)
        if self.config.task == 'classification':
            return self.classes_[scores.argmax(1)]
        return scores[:, 0] if self.target_was_1d_ else scores

    def predict_proba(self, x):
        if self.config.task != 'classification':
            raise ValueError('Only classification has probabilities')
        return torch.softmax(torch.from_numpy(self.decision_function(x)), 1).numpy()

    def implementation(self):
        return dict(name='native_soft_gate_glm', method=self.config.method,
            training_batch_size=self.config.batch_size, epoch_definition='one shuffled pass over all training samples; no dropped tail',
            shuffle_seed=self.config.seed+1009, evaluation='full training set at epoch end',
            hc_upstream_commit=UPSTREAM_COMMIT,
            deterministic_gate='clip(1.2*sigmoid(log_alpha)-0.1,0,1)',
            support_rule='deterministic_gate > 0, strictly; no epsilon threshold',
            early_stop='deterministic soft training loss + native expected regularization',
            prediction='deterministic soft gates; no thresholding and no refit',
            feature_penalty=self.config.penalty, n_train=self.n_train_, n_outputs=self.n_outputs_,
            l0dense_lamba=self.layer_.lamba)

    def save_checkpoint(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(format_version=1, model_type='native_soft_gate_glm',
            config={k:v for k,v in asdict(self.config).items() if k!='device'},
            execution_device=self.config.device, n_train=self.n_train_, n_features=self.n_features_in_,
            n_outputs=self.n_outputs_, target_was_1d=self.target_was_1d_,
            classes=self.classes_.tolist() if self.config.task=='classification' else None,
            state={k:v.detach().cpu() for k,v in self.layer_.state_dict().items()},
            best_epoch=self.best_epoch_, n_epochs=self.n_epochs_, best_objective=self.best_objective_,
            optimizer_steps=self.optimizer_steps_,
            stop_reason=self.stop_reason_, training_metrics=self.final_training_metrics_,
            initialization=self.initialization_, implementation=self.implementation())
        tmp = path.with_name(path.name+'.tmp')
        torch.save(payload, tmp)
        tmp.replace(path)

    @classmethod
    def load_checkpoint(cls, path, device='cpu'):
        payload = torch.load(path, weights_only=True, map_location='cpu')
        if payload.get('model_type')!='native_soft_gate_glm':
            raise ValueError('Not a native soft-gate checkpoint')
        config = dict(payload['config'], device=device)
        model = cls(SoftConfig(**config))
        model.n_train_ = payload['n_train']
        model._initialize(payload['n_features'], payload['n_outputs'])
        model.layer_.load_state_dict(payload['state'])
        model.layer_.eval()
        model.target_was_1d_ = payload['target_was_1d']
        if model.config.task=='classification':
            model.classes_ = np.asarray(payload['classes'])
        for name in ('best_epoch','n_epochs','best_objective','stop_reason','optimizer_steps'):
            setattr(model, name+'_', payload[name])
        model.final_training_metrics_ = payload['training_metrics']
        model.initialization_ = payload['initialization']
        model.history_ = []
        model._export_parameters()
        return model
