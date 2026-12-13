import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import aifs
import pytest


def test_package_version():
    import tomllib

    project = Path(__file__).resolve().parents[1] / 'pyproject.toml'
    assert aifs.__version__ == tomllib.loads(project.read_text())['project']['version']


def test_native_binary_manifest():
    root = Path(aifs.__file__).parents[1] / 'kaiwu'
    manifest = json.loads((root / 'BINARY_MANIFEST.json').read_text())
    assert len(manifest) == 19
    assert set(manifest) == {str(p.relative_to(root)) for p in root.rglob('*.so')}
    for name, digest in manifest.items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest


@pytest.mark.parametrize('backend', ['sa', 'split_sa'])
def test_offline_runtime_and_training(tmp_path, backend):
    source = str(Path(aifs.__file__).parents[1])
    home = tmp_path / 'home'
    home.mkdir()
    program = r'''
import sys, json
from pathlib import Path
sys.path.insert(0, sys.argv[1])
network_calls = []
def audit(event, args):
    if event in ('socket.connect', 'socket.getaddrinfo', 'socket.bind'):
        network_calls.append(event)
        raise RuntimeError('Network disabled in offline runtime test')
    if event == 'open' and isinstance(args[0], str):
        path = str(Path(args[0]).absolute())
        if path.startswith(sys.argv[3] + '/') and not path.startswith(
                (sys.argv[1] + '/', sys.base_prefix + '/', sys.prefix + '/')):
            raise RuntimeError('Original user directory access disabled')
sys.addaudithook(audit)
import numpy as np
import torch
import kaiwu
from aifs import AIFS, AIFSConfig, RuntimeConfig, SAConfig
from aifs.arrays import Arrays
from aifs.solvers import solve
from aifs_experiments.neural.aifs_solver import QUBOSolverConfig, solve_torch_qubo
assert kaiwu.__aifs_bundled__
assert Path(kaiwu.__file__).parents[1] == Path(sys.argv[1])
backend = sys.argv[2]
ops = Arrays(RuntimeConfig())
cfg = SAConfig(backend=backend, reads=4, temperatures=20)
q = np.array([[0., -.4, .2], [-.4, 0., .3], [.2, .3, 0.]])
c = np.array([-.2, .1, -.3])
chosen, info = solve(q, c, np.ones(3), 7, ops, cfg)
assert chosen.tolist() == [1., 1., 0.]
assert info['solver_device'] == 'cpu'
repeat, _ = solve(q, c, np.ones(3), 7, ops, cfg)
np.testing.assert_array_equal(chosen, repeat)
rng = np.random.default_rng(7)
x = rng.normal(size=(36, 5))
for task, y in [('regression', x[:, :2] @ np.array([[1., 2.], [3., -1.]])),
                ('classification', np.tile(['a', 'b', 'c'], 12))]:
    model = AIFS(AIFSConfig(task=task, max_iter=2, patience=2, sa=cfg)).fit(x, y)
    assert len(model.predict(x)) == len(x)
    assert model.metadata_['runtime']['bundled_kaiwu']
    assert model.metadata_['runtime']['packages']['kaiwu'] == '1.1.0a0'
    assert np.isfinite(model.coef_).all()
answer = solve_torch_qubo(linear=torch.from_numpy(c), quadratic=torch.from_numpy(q),
    initial_mask=torch.ones(3), seed=7,
    config=QUBOSolverConfig(backend=backend, sa_num_reads=4, sa_num_sweeps=20))
assert answer.tolist() == chosen.tolist()
assert not network_calls
assert not any(name == 'kaiwu.license' or name == 'kaiwu.cim'
               or name == 'kaiwu.preprocess' for name in sys.modules)
native = [name for name, module in sys.modules.items()
          if name.startswith('kaiwu.') and getattr(module, '__file__', '').endswith('.so')]
assert len(native) == 13
print(json.dumps({'backend': backend, 'native_modules': len(native), 'network_calls': 0}))
'''
    env = dict(HOME=str(home), PATH=os.defpath, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    result = subprocess.run([sys.executable, '-I', '-c', program, source, backend,
                             str(Path.home())], env=env, cwd=tmp_path, capture_output=True,
                            text=True, timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr


def test_cim_client_imports_without_submission(tmp_path):
    source = str(Path(aifs.__file__).parents[1])
    program = '''
import sys
sys.path.insert(0, sys.argv[1])
def audit(event, args):
    if event in ('socket.connect', 'socket.getaddrinfo', 'socket.bind'):
        raise RuntimeError('No cloud access during tests')
sys.addaudithook(audit)
import kaiwu
assert callable(kaiwu.cim.CIMOptimizer)
assert callable(kaiwu.license.init)
assert hasattr(kaiwu.common.CheckpointManager, 'save_dir')
'''
    result = subprocess.run([sys.executable, '-I', '-c', program, source],
                            cwd=tmp_path, env=dict(HOME=str(tmp_path), PATH=os.defpath),
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
