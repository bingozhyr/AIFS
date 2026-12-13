from dataclasses import asdict
import json
from pathlib import Path

import pytest
import numpy as np

from aifs import AIFS
from aifs_experiments.cli import main
from aifs_experiments.glm import run
from aifs_experiments.neural.training import Config
from aifs_experiments.neural.report import summarize, report
from test_workflows import prepared, enumeration_fastsa


@pytest.mark.parametrize("method", ["lasso", "lasso_refit"])
@pytest.mark.parametrize("classification", [False, True])
def test_float32_storage_uses_float64_glm_training(tmp_path, monkeypatch, method, classification):
    import aifs_experiments.glm as glm
    data = prepared(tmp_path, classification)
    for name in ("x_train", "x_test"):
        path = data/f"{name}.npy"
        np.save(path, np.load(path).astype(np.float32))
    original = glm.fit_baseline
    seen = []

    def fit(method, x, y, **kwargs):
        seen.append(x.dtype)
        return original(method, x, y, **kwargs)

    monkeypatch.setattr(glm, "fit_baseline", fit)
    output = tmp_path/"fit"
    result = run(data, output, task="liver" if classification else "cbmc",
                 fold=0, method=method, penalty=.01, seed=5)
    assert seen == [np.dtype("float64")]
    expected = original(method, np.load(data/"x_train.npy").astype(np.float64),
        np.load(data/"y_train.npy"), task="classification" if classification else "regression",
        penalty=.01, seed=5)
    with np.load(output/"predictor.npz") as actual:
        np.testing.assert_allclose(actual["coef"], expected.coef_, rtol=0, atol=1e-12)
    assert result["k"] == int(expected.get_support().sum())
    assert json.loads((output/"request.json").read_text())["training_dtype"] == "float64"


def test_glm_resume_requires_matching_input_precision(tmp_path):
    data = prepared(tmp_path)
    output = tmp_path/"fit"
    kwargs = dict(task="cbmc", fold=0, method="lasso", penalty=.01)
    run(data, output, **kwargs)
    path = output/"request.json"
    request = json.loads(path.read_text())
    del request["training_dtype"]
    path.write_text(json.dumps(request))
    with pytest.raises(ValueError, match="different configuration"):
        run(data, output, resume=True, **kwargs)


def test_cli_entry_points():
    import tomllib
    root = Path(__file__).resolve().parents[1]
    metadata = tomllib.loads((root/"pyproject.toml").read_text())
    assert set(metadata["project"]["scripts"]) == {"aifs", "aifs-bio", "aifs-neural-report", "aifs-example"}


def test_cli_help_uses_project_name(capsys):
    with pytest.raises(SystemExit) as error:
        main(['--help'])
    assert error.value.code == 0
    help_text = capsys.readouterr().out
    assert 'usage: aifs ' in help_text
    assert 'Train one generalized-linear model on one fold' in help_text


@pytest.mark.parametrize("strength", [None, -1, float("nan"), float("inf")])
def test_card_requires_fixed_strength(tmp_path, strength):
    with pytest.raises(ValueError, match="cardinality_strength"):
        run("missing", tmp_path/"fit", task="cbmc", fold=0,
            method="aifs_card", cardinality_strength=strength)
    assert not (tmp_path/"fit/request.json").exists()


@pytest.mark.parametrize("classification", [False, True])
def test_card_fits_once_and_resumes_only_identical_run(tmp_path, monkeypatch, classification):
    import aifs.solvers
    monkeypatch.setattr(aifs.solvers, "fastsa", enumeration_fastsa)
    original = AIFS.fit
    calls = []

    def fit(model, *args, **kwargs):
        calls.append(model.config.cardinality_strength)
        return original(model, *args, **kwargs)

    monkeypatch.setattr(AIFS, "fit", fit)
    data = prepared(tmp_path, classification)
    kwargs = dict(task="liver" if classification else "cbmc", fold=0,
                  method="aifs_card", target_k=2, cardinality_strength=.02, max_iter=2)
    output = tmp_path/"fit"
    result = run(data, output, **kwargs)
    assert calls == [.02]
    assert result["penalty"] == .02
    assert AIFS.load(output/"model").config.cardinality_strength == .02
    assert json.loads((output/"request.json").read_text())["cardinality_strength"] == .02
    assert run(data, output, resume=True, **kwargs) == result
    assert calls == [.02]
    with pytest.raises(ValueError, match="different configuration"):
        run(data, output, resume=True, **dict(kwargs, cardinality_strength=.03))
    assert calls == [.02]


def test_card_cli_passes_fixed_strength_once(tmp_path, monkeypatch):
    import aifs_experiments.glm
    calls = []
    monkeypatch.setattr(aifs_experiments.glm, "run", lambda **kw: calls.append(kw))
    args = ["glm", "--data", "unused", "--output", str(tmp_path), "--task", "cbmc",
            "--fold", "0", "--method", "aifs_card"]
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 2 and not calls
    main([*args, "--cardinality-strength", "0.02"])
    assert len(calls) == 1 and calls[0]["cardinality_strength"] == .02


@pytest.mark.parametrize("method", ["aifs", "fae", "stg", "reconst", "lassonet", "hvg"])
def test_neural_cli_calls_one_configuration(tmp_path, monkeypatch, method):
    import aifs_experiments.neural.training
    calls = []
    def train(data, output, config, **kw):
        calls.append(config)
    monkeypatch.setattr(aifs_experiments.neural.training, "run", train)
    config = tmp_path/"config.json"
    config.write_text(json.dumps({"penalty": .123, "fold": 2}))
    main(["neural", "--data", "unused", "--output", str(tmp_path/"fit"),
          "--config", str(config), "--method", method])
    assert len(calls) == 1
    assert calls[0].method == method and calls[0].penalty == .123 and calls[0].fold == 2


def write_report_run(folder, fold, **overrides):
    folder.mkdir(parents=True)
    cfg = asdict(Config(fold=fold, **overrides))
    (folder/"request.json").write_text(json.dumps(dict(config=cfg)))
    (folder/"result.json").write_text(json.dumps(dict(method=cfg["method"], fold=fold,
        selected=dict(k=201), validation=dict(r2=.78), external=dict(r2=.42, mse=.1))))


def test_report_reads_completed_runs(tmp_path):
    root = tmp_path/"runs"
    for fold in range(5):
        write_report_run(root/str(fold), fold)
    rows = report(root, tmp_path/"plots")
    assert len(rows) == 1 and rows[0]["external_r2"] == pytest.approx(.42)
    assert "validation_r2" not in rows[0]
    assert (tmp_path/"plots/neural_benchmark.pdf").stat().st_size > 1000


@pytest.mark.parametrize("problem", ["missing_fold", "duplicate_fold", "mixed_config", "unfinished", "wrong_fold"])
def test_report_rejects_invalid_groups(tmp_path, problem):
    for fold in range(5):
        if problem == "missing_fold" and fold == 4:
            continue
        overrides = {"penalty": .5} if problem == "mixed_config" and fold == 4 else {}
        write_report_run(tmp_path/str(fold), fold, **overrides)
    if problem == "duplicate_fold":
        write_report_run(tmp_path/"duplicate", 0)
    elif problem == "unfinished":
        (tmp_path/"4/result.json").unlink()
    elif problem == "wrong_fold":
        path = tmp_path/"4/result.json"
        result = json.loads(path.read_text())
        result["fold"] = 3
        path.write_text(json.dumps(result))
    with pytest.raises(ValueError):
        summarize(tmp_path)


def test_ema_report_requires_other_parameters_fixed(tmp_path):
    for ema in (0, .95):
        for fold in range(5):
            write_report_run(tmp_path/str(ema)/str(fold), fold, ema=ema,
                             penalty=.1 if ema == 0 else .2)
    with pytest.raises(ValueError, match="only in the compared parameter"):
        summarize(tmp_path, "ema")
