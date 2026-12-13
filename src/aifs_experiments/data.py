"""Explicit prepared-fold contract and train-only preprocessing.

GLM HVG selection calls Scanpy: https://github.com/scverse/scanpy.
Neural folds carry a supplied training-only ranking. See THIRD_PARTY_NOTICES.txt.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
from sklearn.preprocessing import StandardScaler


# Fixed seeds for the five-fold benchmark, indexed by fold.
_GLM_FOLD_SEEDS = {
    "cbmc_seurat": (1112720931, 1637782500, 138853566, 427367561, 1676423109),
    "pbmc_protein": (1761382043, 763281469, 1240623155, 1730097711, 1461564154),
    "pancreas": (1852604614, 1296624976, 89047166, 1164276664, 647493284),
    "liver": (1166321221, 1123275487, 1436077859, 1507134164, 171490001),
    "retina": (1460143543, 1708414384, 2089329338, 1845902338, 1607440527),
}


def seed_for(task, fold, base=0):
    """Use benchmark seeds at base zero; derive custom seeds with the AIFS namespace."""
    task = {"cbmc": "cbmc_seurat", "pbmc": "pbmc_protein"}.get(task, task)
    base, fold = int(base), int(fold)
    if base == 0 and task in _GLM_FOLD_SEEDS and 0 <= fold < 5:
        return _GLM_FOLD_SEEDS[task][fold]
    payload = json.dumps([base, str(task), fold, "aifs-sa"], sort_keys=True)
    return int(hashlib.sha256(payload.encode()).hexdigest()[:8], 16) % (2**31 - 1)


def validate_partition(first, second, n):
    for values in (first, second):
        if (values.ndim != 1 or not np.issubdtype(values.dtype, np.integer)
                or not len(values) or len(np.unique(values)) != len(values)
                or (values < 0).any() or (values >= n).any()):
            raise ValueError("Partitions require nonempty, unique, in-range integer indices")
    if len(np.intersect1d(first, second)):
        raise ValueError("Training and evaluation cells overlap")


def load_fold(path):
    path = Path(path)
    arrays = {p.stem: np.load(p, allow_pickle=False, mmap_mode="r") for p in path.glob("*.npy")}
    if {"x", "y", "train", "test"} <= arrays.keys():
        validate_partition(arrays["train"], arrays["test"], len(arrays["x"]))
        arrays.update(x_train=arrays["x"][arrays["train"]], y_train=arrays["y"][arrays["train"]],
                      x_test=arrays["x"][arrays["test"]], y_test=arrays["y"][arrays["test"]])
    for name in ("x_train", "y_train", "x_test", "y_test", "feature_names"):
        if name not in arrays:
            raise ValueError(f"Missing prepared array: {name}.npy")
    d = arrays["x_train"].shape[1]
    if len(arrays["feature_names"]) != d or len(set(arrays["feature_names"].tolist())) != d:
        raise ValueError("Feature names must be unique and match the design matrix")
    for prefix in ["train", "test"]:
        design = arrays[f"x_{prefix}"]
        if design.ndim != 2 or design.shape[1] != d or not len(design) or not np.isfinite(design).all():
            raise ValueError("Invalid prepared design matrix")
        if len(arrays[f"x_{prefix}"]) != len(arrays[f"y_{prefix}"]):
            raise ValueError("Feature/target sample mismatch")
    return arrays


def normalize_rna(counts):
    from scipy import sparse
    x = counts.toarray() if sparse.issparse(counts) else np.asarray(counts)
    x = x.astype(np.float64, copy=True)
    if x.ndim != 2 or not np.isfinite(x).all() or (x < 0).any():
        raise ValueError("Expected finite nonnegative cell-by-gene counts")
    return np.log1p(x * (1e4 / np.maximum(x.sum(axis=1), 1))[:, None])


def prepare_glm(raw_path, output, *, task, hvg=1000):
    """NPZ input requires source x/y, gene_names and disjoint train/test indices.

    Optional external_<name>_x/y arrays must use the same gene/output ordering.
    Targets are already harmonized (e.g. CLR ADT); label mapping is explicit upstream.
    """
    import anndata
    import scanpy as sc
    if task not in {"regression", "classification"} or hvg < 1:
        raise ValueError("Invalid preprocessing task or candidate count")
    with np.load(raw_path, allow_pickle=False) as raw:
        train, test = raw["train"], raw["test"]
        validate_partition(train, test, len(raw["x"]))
        x = normalize_rna(raw["x"])
        names = raw["gene_names"].astype(str)
        if len(names) != x.shape[1] or len(np.unique(names)) != len(names):
            raise ValueError("Gene names must be aligned and unique")
        adata = anndata.AnnData(x[train].copy())
        sc.pp.highly_variable_genes(adata, flavor="seurat", n_top_genes=min(hvg, x.shape[1]))
        selected = np.flatnonzero(adata.var["highly_variable"].to_numpy())
        scale = StandardScaler().fit(x[train][:, selected])
        y = raw["y"]
        if task == "regression":
            y = y[:, None] if y.ndim == 1 else y
            ys = StandardScaler().fit(y[train])
            y = ys.transform(y)
        out = Path(output)
        if out.exists() and any(out.iterdir()):
            raise ValueError("Use a new output directory for preprocessing")
        out.mkdir(parents=True, exist_ok=True)
        arrays = dict(x_train=scale.transform(x[train][:, selected]),
            x_test=scale.transform(x[test][:, selected]), y_train=y[train], y_test=y[test],
            feature_names=names[selected], train_indices=train, test_indices=test,
            feature_mean=scale.mean_, feature_scale=scale.scale_)
        if task == "regression":
            arrays.update(target_mean=ys.mean_, target_scale=ys.scale_)
        for key in raw.files:
            if key.startswith("external_") and key.endswith("_x"):
                cohort = key[:-2]
                arrays[key] = scale.transform(normalize_rna(raw[key])[:, selected])
                arrays[cohort+"_y"] = raw[cohort+"_y"]
        for name, array in arrays.items():
            np.save(out / f"{name}.npy", array, allow_pickle=False)


def prepare_neural(raw_path, output):
    """Aligned scRNA/MERFISH log2(1+count) matrices, plus supplied CV indices."""
    with np.load(raw_path, allow_pickle=False) as data:
        source = np.minimum(normalize_rna(np.expm1(data["scrna"] * np.log(2))), 10).astype("float32")
        external = np.minimum(normalize_rna(np.expm1(data["merfish"] * np.log(2))), 10).astype("float32")
        if source.shape[1] != external.shape[1]:
            raise ValueError("Align scRNA/MERFISH to their shared genes first")
        validate_partition(data["train"], data["validation"], len(source))
        names = data["gene_names"].astype(str)
        if len(names) != source.shape[1] or len(np.unique(names)) != len(names):
            raise ValueError("Gene names must be aligned and unique")
        out = Path(output)
        if out.exists() and any(out.iterdir()):
            raise ValueError("Use a new output directory for preprocessing")
        out.mkdir(parents=True, exist_ok=True)
        for name, value in dict(x_train=source[data["train"]],
                x_validation=source[data["validation"]], x_external=external,
                feature_names=names).items():
            np.save(out / f"{name}.npy", value, allow_pickle=False)
        if "hvg_order" in data:
            order = data["hvg_order"]
            if not np.array_equal(np.sort(order), np.arange(len(names))):
                raise ValueError("Invalid supplied HVG ranking")
            np.save(out / "hvg_order.npy", order, allow_pickle=False)


def load_neural_fold(path):
    """Accept regular folds or the losslessly deduplicated paper data bundle."""
    path = Path(path)
    if (path/'shared.json').exists():
        shared = (path/json.loads((path/'shared.json').read_text())['directory']).resolve()
        x = np.load(shared/'x.npy',allow_pickle=False,mmap_mode='r')
        train = np.load(path/'train.npy',allow_pickle=False)
        val = np.load(path/'validation.npy',allow_pickle=False)
        validate_partition(train,val,len(x))
        arrays = (np.asarray(x[train],dtype=np.float32),np.asarray(x[val],dtype=np.float32),
            np.load(shared/'x_external.npy',allow_pickle=False,mmap_mode='r'),
            np.load(shared/'feature_names.npy',allow_pickle=False))
        from aifs.checkpoint import file_hash
        fingerprint = hashlib.sha256((file_hash(shared/'x.npy')+file_hash(path/'train.npy')).encode()).hexdigest()
        provenance = {f'shared/{p.name}':file_hash(p) for p in shared.glob('*.npy')}
    else:
        arrays = tuple(np.load(path/f'{key}.npy',allow_pickle=False,mmap_mode='r')
            for key in ['x_train','x_validation','x_external','feature_names'])
        from aifs.checkpoint import file_hash
        fingerprint = file_hash(path/'x_train.npy')
        provenance = {}
    provenance.update({p.name:file_hash(p) for p in path.glob('*.npy')})
    return (*arrays,fingerprint,provenance)


def verify_data(root):
    from aifs.checkpoint import file_hash
    root = Path(root).resolve()
    manifest = json.loads((root/'DATA_SHA256.json').read_text())
    errors = []
    for name,record in manifest.items():
        path = (root/name).resolve()
        if not path.is_relative_to(root):
            raise ValueError('Unsafe path in data manifest')
        if not path.is_file() or path.stat().st_size != record['bytes'] or file_hash(path) != record['sha256']:
            errors.append(name)
    if errors:
        raise ValueError(f'Data verification failed: {errors}')
    return dict(files=len(manifest),bytes=sum(r['bytes'] for r in manifest.values()),verified=True)
