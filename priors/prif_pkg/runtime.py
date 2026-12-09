"""Atomic artifacts, durable progress, resource limits and reproducible state."""
from __future__ import annotations
import contextlib
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import random
import signal
import tempfile
import time
from typing import Any
import numpy as np
import torch


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True, default=str).encode()).hexdigest()


def tensor_digest(value: torch.Tensor) -> str:
    v = value.detach().cpu().contiguous()
    return hashlib.sha256(str((v.dtype, v.shape)).encode()+v.numpy().tobytes()).hexdigest()


def _replace(path: Path, writer) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name+'.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as f:
            writer(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(name, path)
        if os.name != 'nt':
            fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def atomic_json(path: str | Path, value: Any) -> None:
    data = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False, default=str).encode('utf-8')
    _replace(Path(path), lambda f: f.write(data))


def atomic_torch(path: str | Path, value: Any) -> None:
    _replace(Path(path), lambda f: torch.save(value, f))


def safe_load(path: str | Path, device='cpu'):
    # Caches/checkpoints produced by this package contain only tensors and
    # built-in containers. External unsafe checkpoints require explicit opt-in.
    return torch.load(path, map_location=device, weights_only=True)


@contextlib.contextmanager
def exclusive_lock(path: str | Path, wait_seconds: float = 0.):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic()+wait_seconds
    while True:
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError as e:
            if time.monotonic() >= deadline:
                raise RuntimeError(f'Lock already exists: {path}. Confirm its owner has stopped before removing it.') from e
            time.sleep(.05)
    try:
        os.write(fd, json.dumps({'pid': os.getpid(), 'created': time.time()}).encode())
        os.close(fd)
        yield
    finally:
        path.unlink(missing_ok=True)


class EventLog:
    """Line-buffered JSONL, fsync progress and human-readable logger.

    A new session file avoids duplicate step ambiguity after a crash/resume.
    last.json is an atomic snapshot; checkpoints, not logs, commit training.
    """
    def __init__(self, root: str | Path, rank: int = 0, tensorboard: bool = False):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.rank = rank
        self.session = f'{time.time_ns()}_r{rank}_p{os.getpid()}'
        self.handle = (self.root/f'events_{self.session}.jsonl').open('a', encoding='utf-8', buffering=1)
        self.logger = logging.getLogger(f'prif.{self.session}')
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = False
        fh = logging.FileHandler(self.root/f'run_{self.session}.log', encoding='utf-8')
        sh = logging.StreamHandler()
        formatter = logging.Formatter('%(asctime)s %(levelname)s %(message)s')
        for h in (fh, sh):
            h.setFormatter(formatter)
            self.logger.addHandler(h)
        self.writer = None
        if tensorboard and rank == 0:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self.writer = SummaryWriter(str(self.root/'tensorboard'))
            except ImportError:
                self.logger.warning('TensorBoard not installed; JSONL/last.json logging remains active.')

    def emit(self, event: str, **fields):
        record = {'event': event, 'time_unix': time.time(), 'session': self.session, 'rank': self.rank, **fields}
        self.handle.write(json.dumps(record, allow_nan=False, default=str)+'\n')
        self.handle.flush()
        os.fsync(self.handle.fileno())
        atomic_json(self.root/f'last_rank{self.rank}.json', record)
        self.logger.info('%s %s', event, json.dumps(fields, default=str))
        if self.writer:
            step = int(fields.get('step', 0))
            for k, v in fields.items():
                if isinstance(v, (float, int)) and math.isfinite(float(v)):
                    self.writer.add_scalar(f'{event}/{k}', v, step)
            self.writer.flush()

    def close(self):
        if self.writer:
            self.writer.close()
        self.handle.close()
        for h in list(self.logger.handlers):
            h.close()
            self.logger.removeHandler(h)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rng_state() -> dict:
    state = np.random.get_state()
    return {'python': random.getstate(),
            'numpy': [state[0], state[1].tolist(), state[2], state[3], state[4]],
            'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state: dict):
    random.setstate(state['python'])
    n = state['numpy']
    np.random.set_state((n[0], np.asarray(n[1], dtype=np.uint32), n[2], n[3], n[4]))
    torch.set_rng_state(state['torch'].cpu())
    if state['cuda'] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda']])


def configure_threads(fraction: float = 0.7, processes: int = 1) -> int:
    if not 0 < fraction <= 1:
        raise ValueError('cpu_fraction must be in (0,1]')
    available = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1)
    count = max(1, int(available*fraction)//max(1, processes))
    torch.set_num_threads(count)
    os.environ['OMP_NUM_THREADS'] = str(count)
    os.environ['MKL_NUM_THREADS'] = str(count)
    return count


class StopFlag:
    """Signal handlers only set a flag; checkpoint at next optimizer boundary."""
    def __init__(self):
        self.requested = False
        self.previous = {}

    def _handler(self, signum, frame):
        self.requested = True

    def __enter__(self):
        for s in (signal.SIGINT, signal.SIGTERM):
            self.previous[s] = signal.signal(s, self._handler)
        return self

    def __exit__(self, *args):
        for s, old in self.previous.items():
            signal.signal(s, old)


def implementation_hash(files=None):
    """Path-independent source identity; prevents reuse after semantic edits."""
    base=Path(__file__).resolve().parent
    paths=sorted(base.rglob('*.py')) if files is None else [base/f for f in files]
    return digest({p.relative_to(base).as_posix():file_sha256(p) for p in paths})


def environment_info():
    import platform
    result={'python':platform.python_version(),'platform':platform.platform(),'torch':str(torch.__version__),
            'numpy':np.__version__,'cuda_available':torch.cuda.is_available(),'cuda_runtime':torch.version.cuda,
            'torch_threads':torch.get_num_threads()}
    if torch.cuda.is_available():
        result['gpus']=[{'name':torch.cuda.get_device_name(i),'bytes':torch.cuda.get_device_properties(i).total_memory}
                        for i in range(torch.cuda.device_count())]
    return result
