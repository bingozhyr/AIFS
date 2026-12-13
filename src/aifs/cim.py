"""Authorized CIM submission with credentials supplied through the environment."""

import hashlib
import inspect
import json
import logging
import os
from pathlib import Path
import shutil
import time
import uuid

LOGGER = logging.getLogger(__name__)


def retryable_transport(error):
    import requests

    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if isinstance(error, (requests.Timeout, requests.ConnectionError,
                              requests.exceptions.ChunkedEncodingError)):
            return True
        if isinstance(error, requests.HTTPError):
            return error.response is not None and error.response.status_code in (502, 503, 504)
        error = error.__cause__ or error.__context__
    return False


def pending_request(root, prefix, digest, seed, mode, samples):
    matches = []
    for path in root.glob(f"{prefix}_{digest[:10]}_s{seed}_*/request.json"):
        if (path.parent / "terminal_failure.json").exists():
            continue
        try:
            info = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if (info.get('matrix_sha256') == digest and info.get('task_mode') == mode
                and info.get('requested_samples') == samples
                and info.get('task_name') == path.parent.name):
            matches.append(path)
    return max(matches, key=lambda p: p.stat().st_mtime).parent if matches else None


def solve_cim(matrix, seed, config):
    import kaiwu as kw

    cim = config.cim
    project = cim.project_no or os.environ.get("KAIWU_PROJECT_NO")
    if not project:
        raise ValueError("Set cim.project_no or KAIWU_PROJECT_NO before submitting CIM tasks")
    if not cim.save_dir:
        raise ValueError("An explicit cim.save_dir is required")
    user, code = os.environ.get("KAIWU_USER_ID"), os.environ.get("KAIWU_SDK_CODE")
    if bool(user) != bool(code):
        raise ValueError("Provide both Kaiwu credential environment variables or neither")
    if user:
        kw.license.init(user, code)

    submit = matrix.detach().cpu().numpy()
    digest = hashlib.sha256(submit.tobytes()).hexdigest()
    root = Path(cim.save_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    cache = pending_request(root, cim.task_name_prefix, digest, seed,
                            cim.task_mode, config.reads)
    resumed = cache is not None
    if resumed:
        task_name = cache.name
        LOGGER.warning("Resuming existing CIM request %s; query before any submission", task_name)
    else:
        task_name = f"{cim.task_name_prefix}_{digest[:10]}_s{seed}_{uuid.uuid4().hex[:10]}"
        cache = root / task_name
        cache.mkdir(parents=True, exist_ok=False)
    # The SDK cache root is process-global. Each fit must own its own process.
    manager = kw.common.CheckpointManager
    previous = manager.save_dir
    manager.save_dir = str(cache)
    info = dict(task_name=task_name, matrix_sha256=digest, task_mode=cim.task_mode,
                requested_samples=config.reads, cache_dir=str(cache),
                resumed_request=resumed, request_timeout_s=cim.request_timeout,
                adapter_network_retries=0)
    succeeded = False
    try:
        (cache / "request.json").write_text(json.dumps(info, indent=2) + "\n")
        options = dict(
            task_name=task_name, wait=True, interval=cim.interval, project_no=str(project),
            task_mode=cim.task_mode, sample_number=config.reads,
            sample_sort_mode=cim.sample_sort_mode, priority=cim.priority,
        )
        signature = inspect.signature(kw.cim.CIMOptimizer)
        if "request_timeout" in signature.parameters:
            options["request_timeout"] = cim.request_timeout
        elif cim.request_timeout is not None:
            raise ValueError("This SDK does not expose request_timeout")
        if "retry_network_errors" in signature.parameters:
            options["retry_network_errors"] = cim.retry_network_errors
        optimizer = kw.cim.CIMOptimizer(**options)
        while True:
            try:
                result = optimizer.solve(submit, negtail_flip=False, sort_solution=False)
                break
            except Exception as exc:
                # Some SDK paths wrap network exceptions in ValueError.
                if (not cim.retry_network_errors or not retryable_transport(exc)
                        or info['adapter_network_retries'] >= 20):
                    raise
                info['adapter_network_retries'] += 1
                event = dict(time=time.time(), task_name=task_name,
                             retry=info['adapter_network_retries'],
                             exception_type=type(exc).__name__,
                             action='query_same_task_then_submit_only_if_absent')
                with (cache / 'network_retries.jsonl').open('a') as stream:
                    stream.write(json.dumps(event) + '\n')
                LOGGER.warning("CIM network failure (%s), retry %d for SAME task %s "
                               "after %ss; query first, submit only if absent",
                               type(exc).__name__, info['adapter_network_retries'],
                               task_name, cim.interval)
                time.sleep(cim.interval)
        if result is None:
            raise RuntimeError("CIM returned no solution despite wait=True")
        import numpy as np

        spins = np.asarray(result)
        if spins.ndim == 1:
            spins = spins.reshape(1, -1)
        if spins.ndim != 2 or not len(spins) or spins.shape[1] != len(submit):
            raise ValueError("CIM returned empty or malformed spin candidates")
        if not np.isin(spins, [-1, 1]).all():
            raise ValueError("CIM returned non-spin values")
        info["returned_candidates"] = len(spins)
        succeeded = True
        return spins, info
    except Exception as exc:
        if not retryable_transport(exc) and 'Verification failed' in str(exc):
            (cache / 'terminal_failure.json').write_text(json.dumps(dict(
                time=time.time(), reason='cloud_matrix_validation_failed')) + '\n')
        LOGGER.exception("CIM task %s failed; retaining its cache at %s", task_name, cache)
        raise
    finally:
        manager.save_dir = previous
        if succeeded and cim.cleanup_records:
            try:
                shutil.rmtree(cache)
                info["cache_cleaned"] = True
            except OSError:
                info["cache_cleaned"] = False
                LOGGER.warning("Could not clean this task's cache: %s", cache, exc_info=True)
        else:
            info["cache_cleaned"] = False
