import sys
from types import SimpleNamespace

import numpy as np
import pytest
import requests
import torch

from aifs import AIFS, AIFSConfig, CIMConfig, RuntimeConfig, SAConfig
from aifs.cim import solve_cim
from precision_split import PrecisionConfig, adapt_precision


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_fit_history_and_checkpoint_roundtrip(tmp_path, backend):
    rng = np.random.default_rng(12)
    x = rng.normal(size=(24, 4))
    y = x[:, :2]
    cfg = AIFSConfig(max_iter=2, sa=SAConfig(backend="exact"),
                     runtime=RuntimeConfig(numerical_backend=backend))
    model = AIFS(cfg).fit(x, y, trace_path=tmp_path / "history.jsonl")
    assert model.trajectory_ and model.metadata_["continuous_fits"]
    assert model.metadata_["solver_calls"]
    model.save(tmp_path / "model")
    restored = AIFS.load(tmp_path / "model")
    np.testing.assert_array_equal(restored.predict(x), model.predict(x))


@pytest.mark.parametrize("mode", ["standard", "round"])
def test_precision_metadata_and_history(mode):
    cfg = PrecisionConfig(target_precision=4, max_precision=4, max_size=3,
                          quantization_mode=mode)
    matrix = torch.tensor([[0., 2., 1.], [2., 0., -3.], [1., -3., 0.]], dtype=torch.float64)
    plan = adapt_precision(matrix, cfg)
    assert plan.metadata()
    assert plan.history and len(plan.matrix) == 3


def test_cim_retry_uses_same_request(tmp_path, monkeypatch):
    manager = SimpleNamespace(save_dir="previous")
    calls, sleeps = [], []

    class CIM:
        def __init__(self, request_timeout, **options):
            assert request_timeout == 7
            assert options["sample_number"] == 32
            self.name = options["task_name"]

        def solve(self, matrix, **options):
            calls.append(self.name)
            if len(calls) == 1:
                raise requests.Timeout("transient test failure")
            return np.ones((32, len(matrix)), dtype=np.int8)

    monkeypatch.setitem(sys.modules, "kaiwu", SimpleNamespace(
        cim=SimpleNamespace(CIMOptimizer=CIM),
        common=SimpleNamespace(CheckpointManager=manager)))
    monkeypatch.delenv("KAIWU_USER_ID", raising=False)
    monkeypatch.delenv("KAIWU_SDK_CODE", raising=False)
    monkeypatch.setattr("aifs.cim.time.sleep", sleeps.append)
    cfg = SAConfig(cim=CIMConfig(project_no="test-project", save_dir=str(tmp_path),
        request_timeout=7, interval=2, cleanup_records=False))
    spins, info = solve_cim(torch.eye(3), 42, cfg)
    assert spins.shape == (32, 3)
    assert calls == [info["task_name"], info["task_name"]]
    assert sleeps == [2] and info["adapter_network_retries"] == 1
    assert info["request_timeout_s"] == 7
    assert manager.save_dir == "previous"
