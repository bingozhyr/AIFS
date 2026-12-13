"""Atomic JSON/NPZ model artifacts with hashes and schema validation."""

import hashlib
import json
import os
from pathlib import Path
import numpy as np


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def read_json(path):
    return json.loads(Path(path).read_text())


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def save_model(model, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "model.npz"
    tmp = folder / f"model.{os.getpid()}.tmp.npz"
    np.savez_compressed(
        tmp,
        coef=model.coef_,
        intercept=model.intercept_,
        latent_coef=model.latent_coef_,
        support=model.support_mask_,
    )
    tmp.replace(path)
    save_json(
        folder / "model.json",
        dict(
            schema_version=1,
            config=model.config.to_dict(),
            model_sha256=file_hash(path),
            n_features=model.n_features_in_,
            single_output=model.single_output_,
            classes=None if model.classes_ is None else model.classes_.tolist(),
            metadata=model.metadata_,
        ),
    )


def load_model(folder):
    from .config import AIFSConfig
    from .estimator import AIFS

    folder = Path(folder)
    info = read_json(folder / "model.json")
    if info["schema_version"] != 1 or file_hash(folder / "model.npz") != info["model_sha256"]:
        raise ValueError("Unsupported or corrupt checkpoint")
    model = AIFS(AIFSConfig.from_dict(info["config"]))
    with np.load(folder / "model.npz", allow_pickle=False) as bundle:
        if set(bundle.files) != {"coef", "intercept", "latent_coef", "support"}:
            raise ValueError("Unexpected checkpoint arrays")
        model.coef_, model.intercept_, model.latent_coef_, model.support_mask_ = (
            bundle[k].copy() for k in ("coef", "intercept", "latent_coef", "support")
        )
    model.n_features_in_ = int(info["n_features"])
    model.classes_ = None if info["classes"] is None else np.asarray(info["classes"])
    model.single_output_ = bool(info["single_output"])
    model.metadata_ = info["metadata"]
    if (
        model.coef_.ndim != 2
        or model.coef_.shape[0] != model.n_features_in_
        or model.latent_coef_.shape != model.coef_.shape
        or model.support_mask_.shape != (model.n_features_in_,)
        or model.support_mask_.dtype != np.bool_
        or model.intercept_.shape != (model.coef_.shape[1],)
        or not all(
            np.isfinite(a).all() for a in (model.coef_, model.intercept_, model.latent_coef_)
        )
    ):
        raise ValueError("Malformed checkpoint dimensions/values")
    if model.config.task == "classification" and (
        model.classes_ is None or len(model.classes_) != model.coef_.shape[1]
    ):
        raise ValueError("Checkpoint class labels and coefficient columns disagree")
    if not np.array_equal(model.coef_, model.latent_coef_ * model.support_mask_[:, None]):
        raise ValueError("Checkpoint support/coefficients disagree")
    return model
