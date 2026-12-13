"""One fixed-configuration GLM fit; each process owns one output directory."""
from pathlib import Path
import json
import numpy as np
from threadpoolctl import threadpool_limits
from aifs import AIFS, AIFSConfig, SAConfig, SplitConfig, CIMConfig, RuntimeConfig
from aifs.checkpoint import save_json, file_hash
from aifs.solvers import separable
from .data import load_fold, seed_for
from .baselines import fit_baseline, full_fit
from .evaluation import metrics
from .validation import validate_glm


TASKS = {"cbmc": "regression", "pbmc": "regression", "pancreas": "classification",
         "liver": "classification", "retina": "classification"}


def run(data, output, **kwargs):
    import fcntl
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _run(data, output, **kwargs)


def _run(data, output, *, task, fold, method="aifs_l0", penalty=.001, target_k=10,
        backend="sa", curvature="full", alpha=1e-5, base_seed=0, seed=None,
        learning_rate=.01, threads=1, max_iter=None, gate_max_epochs=None,
        precision_size=1001, resume=False, cardinality_strength=None, record_performance=False):
    validate_glm(task=task, fold=fold, method=method, backend=backend,
                 curvature=curvature, learning_rate=learning_rate, precision_size=precision_size)
    if record_performance and method not in {'aifs_l0', 'aifs_card'}:
        raise ValueError('Per-iteration performance recording is an AIFS option')
    if method == "aifs_card":
        if cardinality_strength is None or not np.isfinite(cardinality_strength) or cardinality_strength < 0:
            raise ValueError("aifs_card requires a finite nonnegative cardinality_strength")
    elif cardinality_strength is not None:
        raise ValueError("cardinality_strength applies only to aifs_card")
    out, data = Path(output), Path(data)
    out.mkdir(parents=True, exist_ok=True)
    kind = TASKS[task]
    seed = seed_for(task, fold, base_seed) if seed is None else seed
    request = dict(task=task, fold=fold, method=method, penalty=penalty, target_k=target_k,
        backend=backend, curvature=curvature, alpha=alpha, seed=seed, learning_rate=learning_rate,
        threads=threads, max_iter=max_iter, gate_max_epochs=gate_max_epochs,
        precision_size=precision_size,
        training_dtype="float64",
        data={p.name: file_hash(p) for p in sorted(data.glob("*.npy"))})
    if method == "aifs_card":
        request["cardinality_strength"] = cardinality_strength
    if record_performance:
        request['record_performance'] = True
    request_file = out / "request.json"
    if request_file.exists():
        if json.loads(request_file.read_text()) != request:
            raise ValueError("Output already belongs to a different configuration or dataset")
        if not resume:
            raise ValueError("Output already exists; use --resume or a new directory")
        if (out / "result.json").exists():
            result = json.loads((out / "result.json").read_text())
            for name, expected in result.get("artifacts_sha256", {}).items():
                if file_hash(out / name) != expected:
                    raise ValueError("Completed model integrity check failed")
            return result
    save_json(request_file, request)
    arrays = load_fold(data)
    # Prepared storage can be float32; the paper's GLM fits used float64 inputs.
    x = np.array(arrays["x_train"], dtype=np.float64)
    y = np.array(arrays["y_train"])
    with threadpool_limits(limits=threads):
        if method in {"aifs_l0", "aifs_card"}:
            cfg = AIFSConfig(task=kind, selection="card" if method=="aifs_card" else "penalty",
                penalty=penalty, target_k=target_k, ridge_alpha=alpha, curvature=curvature,
                **({"cardinality_strength": cardinality_strength} if method == "aifs_card" else {}),
                max_iter=max_iter, runtime=RuntimeConfig(cpu_threads=threads, curvature_chunk_rows=2048),
                sa=SAConfig(backend=backend, seed=seed, thread_num=threads,
                    precision=SplitConfig(max_size=precision_size, start_precision=14, max_precision=14),
                    cim=CIMConfig(save_dir=str(out / "cloud_cache"),
                                  task_name_prefix=f"{task}_f{fold}_{method}")))
            solver = separable if curvature in {"diagonal", "first_order"} else None
            model = AIFS(cfg)
            performance = []

            def observe(row, coef, intercept):
                values = arrays['x_test'] @ coef + intercept
                prediction = model.classes_[values.argmax(1)] if kind == 'classification' else values
                performance.append(dict(iteration=row['iteration'], k=row['current_k'],
                    internal=metrics(arrays['y_test'], prediction, kind, classes=model.classes_)))
                save_json(out / 'performance_history.json', performance)

            model.fit(x, y, trace_path=out / "trajectory.jsonl", solver=solver,
                      observer=observe if record_performance else None)
            model.save(out / "model")
            coef, intercept, classes = model.coef_, model.intercept_, model.classes_
            detail = model.metadata_
            n_updates = detail["best_iteration"]
            actual_penalty = model.config.cardinality_strength if method == "aifs_card" else penalty
        elif method == "hc":
            import torch
            from .soft_glm import SoftGLM, SoftConfig
            torch.set_num_threads(threads)
            full = full_fit(x, y, kind, alpha,
                            numerical_backend="numpy" if task=="cbmc" else "torch")
            initial = dict(coef=full.coef_.T, intercept=full.intercept_, classes=full.classes_,
                           metadata=dict(method="full_fit", ridge_alpha=alpha))
            model = SoftGLM(SoftConfig(method="hard_concrete",
                task=kind, ridge_alpha=len(x)*alpha, penalty=penalty, seed=seed,
                learning_rate=learning_rate, max_epochs=gate_max_epochs)).fit(x, y, initial_head=initial)
            model.save_checkpoint(out / "model.pt")
            save_json(out / "history.json", model.history_)
            coef, intercept = model.coef_.T, model.intercept_
            classes = model.classes_ if kind=="classification" else None
            n_updates, actual_penalty = model.best_epoch_, penalty
            detail = dict(implementation=model.implementation(), stop_reason=model.stop_reason_,
                          total_epochs=model.n_epochs_, best_epoch=model.best_epoch_)
        else:
            model = fit_baseline(method, x, y, task=kind, alpha=alpha, penalty=penalty,
                                 k=target_k, seed=seed)
            coef, intercept, classes = model.coef_, model.intercept_, model.classes_
            detail, n_updates, actual_penalty = {}, None, penalty
    support = model.get_support()
    train = metrics(y, model.predict(x), kind, classes=classes)
    result = dict(task=task, fold=fold, method=method, backend=backend, curvature=curvature,
        seed=seed, k=int(support.sum()), penalty=actual_penalty, learning_rate=learning_rate,
        train_score=train["r2" if kind=="regression" else "macro_f1"], train=train,
        internal=metrics(arrays["y_test"], model.predict(arrays["x_test"]), kind, classes=classes),
        external={}, best_update=n_updates, detail=detail)
    if hasattr(model, "selection_model_"):
        parent = metrics(y, model.selection_model_.predict(x), kind, classes=classes)
        result["selection_train_score"] = parent["r2" if kind=="regression" else "macro_f1"]
    for key in sorted(arrays):
        if key.startswith("external_") and key.endswith("_x"):
            cohort = key[9:-2]
            result["external"][cohort] = metrics(arrays[key[:-2]+"_y"], model.predict(arrays[key]),
                                                    kind, classes=classes, external=True)
    np.savez_compressed(out / "predictor.npz", coef=coef, intercept=intercept, support=support,
        feature_names=arrays["feature_names"], classes=np.asarray([]) if classes is None else classes)
    artifacts = [out / "predictor.npz", out / "model.pt", out / "model/model.npz", out / "model/model.json"]
    result["artifacts_sha256"] = {str(p.relative_to(out)):file_hash(p) for p in artifacts if p.exists()}
    save_json(out / "result.json", result)
    return result
