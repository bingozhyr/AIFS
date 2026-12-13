"""Small estimator surface; checkpoints are data-only and portable across devices."""

import numpy as np
from threadpoolctl import threadpool_limits
from .config import AIFSConfig, QUANTIZED_BACKENDS
from .trainer import Trainer
from .provenance import runtime_report


class AIFS:
    def __init__(self, config=None):
        self.config = (config or AIFSConfig()).resolved().validate()

    def fit(self, x, y, *, trace_path=None, solver=None, observer=None):
        from sklearn.utils.validation import check_array
        from sklearn.preprocessing import LabelEncoder
        from sklearn.utils.multiclass import check_classification_targets

        x = check_array(x, dtype=np.float64, ensure_2d=True)
        y = np.asarray(y)
        if len(y) != len(x):
            raise ValueError("X and Y sample counts differ")
        self.config.validate(x.shape[1])
        self.classes_ = None
        self.single_output_ = False
        if self.config.task == "classification":
            if y.ndim != 1:
                raise ValueError("Classification labels must be one-dimensional")
            check_classification_targets(y)
            encoder = LabelEncoder().fit(y)
            if len(encoder.classes_) < 3:
                raise ValueError("This release implements multinomial models (>=3 classes)")
            self.classes_ = encoder.classes_
            y = encoder.transform(y)
        else:
            self.single_output_ = y.ndim == 1
            if self.single_output_:
                y = y[:, None]
            y = check_array(y, dtype=np.float64)
        threads = self.config.runtime.cpu_threads
        torch, old_threads, old_tf32 = None, None, None
        if (self.config.runtime.numerical_backend == "torch"
                or self.config.sa.backend in QUANTIZED_BACKENDS):
            import torch

            old_threads = torch.get_num_threads()
            torch.set_num_threads(threads)
            old_tf32 = torch.backends.cuda.matmul.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = False
        try:
            with threadpool_limits(limits=threads):
                trainer = Trainer(self.config) if solver is None else Trainer(self.config, solver)
                arrays, self.metadata_, self.trajectory_ = trainer.fit(
                    x, y, trace_path, observer=observer
                )
        finally:
            if torch is not None:
                torch.set_num_threads(old_threads)
                torch.backends.cuda.matmul.allow_tf32 = old_tf32
        self.coef_ = arrays["coef"]
        self.latent_coef_ = arrays["latent_coef"]
        self.intercept_ = arrays["intercept"]
        self.support_mask_ = arrays["support"]
        self.n_features_in_ = x.shape[1]
        self.metadata_["runtime"] = runtime_report(self.config)
        return self

    def decision_function(self, x):
        if not hasattr(self, "coef_"):
            raise RuntimeError("Estimator is not fitted")
        x = np.asarray(x)
        if x.ndim != 2 or x.shape[1] != self.n_features_in_ or not np.isfinite(x).all():
            raise ValueError("Invalid prediction design")
        return x @ self.coef_ + self.intercept_

    def predict_proba(self, x):
        if self.config.task != "classification":
            raise ValueError("predict_proba is classification-only")
        from scipy.special import softmax

        return softmax(self.decision_function(x), axis=1)

    def predict(self, x):
        values = self.decision_function(x)
        if self.config.task == "classification":
            return self.classes_[values.argmax(axis=1)]
        return values[:, 0] if self.single_output_ else values

    def get_support(self):
        return self.support_mask_.copy()

    def save(self, folder):
        from .checkpoint import save_model

        save_model(self, folder)

    @classmethod
    def load(cls, folder):
        from .checkpoint import load_model

        return load_model(folder)
