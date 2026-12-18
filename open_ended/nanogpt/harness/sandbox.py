"""Isolation through Apptainer: read-only system binds, a clean environment and no network.

The agent shell can write train.py and model.py. A scored run is two containers: the task service,
which owns the data and the targets, and the candidate's training process, which binds no dataset
path and cannot see the service's output.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

BACKEND = "apptainer"
APPTAINER = shutil.which("apptainer") or shutil.which("singularity") or "/usr/bin/apptainer"
HERE = Path(__file__).resolve().parent.parent
TASK_DIR = HERE / "task"
_RO_ROOTS = ("/usr", "/bin", "/sbin", "/lib", "/lib64", "/etc", "/opt")
SHELL_TAIL = 65536
EDITABLE = ("train.py", "model.py")
_PINNED: dict[str, str] = {}

# If the service dies abnormally while training is still running, training is
# blocked on a pipe with no reader. Give it this long, then kill it.
SERVICE_DEATH_GRACE = 5.0
# If the service exited normally (scoring done, BYE acknowledged), the training
# process is just shutting down: CUDA teardown and torch.compile worker exit can
# take tens of seconds on GPU. Do not mistake that for a hang.
TRAIN_SHUTDOWN_GRACE = 180.0
# After training exits, the service normally finishes within a second.
SERVICE_EXIT_GRACE = 30.0


def sandbox_version() -> str:
    try:
        out = subprocess.check_output([APPTAINER, "--version"], text=True).strip()
        return out.split("\n")[0]
    except Exception:
        return "unknown"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def configure(cfg: dict) -> None:
    """Use the SIF from config, and fail if it is missing or its hash differs from a pinned one."""
    raw = cfg.get("sandbox_image")
    expected = (cfg.get("sandbox_image_sha256") or "").strip().lower()
    if not raw:
        raise RuntimeError("config sandbox_image is required")
    path = Path(raw)
    if not path.is_absolute():
        path = HERE / path
    if not path.is_file():
        raise RuntimeError(f"pinned sandbox_image not found: {path}")
    digest = sha256_file(path)
    if expected and digest != expected:
        raise RuntimeError(f"sandbox_image SHA-256 mismatch: got {digest}, expected {expected}")
    _PINNED["path"] = str(path.resolve())
    _PINNED["sha256"] = digest


def require_sandbox() -> None:
    if not Path(APPTAINER).exists():
        raise RuntimeError("pinned sandbox_backend=apptainer but apptainer is not installed")
    image()


def image() -> str:
    if not _PINNED.get("path"):
        raise RuntimeError("sandbox image is not pinned; call sandbox.configure(cfg)")
    return _PINNED["path"]


def image_sha256() -> str | None:
    return _PINNED.get("sha256")


def selftest() -> None:
    """Start one trivial container. Some nodes cannot create user namespaces;
    find that out before spending any API call or GPU time."""
    argv = _base() + [image(), "/bin/true"]
    proc = subprocess.run(argv, capture_output=True, text=True, timeout=120)
    if proc.returncode != 0:
        raise RuntimeError(f"apptainer cannot start a container on this node: {proc.stderr.strip()[:300]}")


def gpu_available() -> bool:
    return Path("/dev/nvidia0").exists() and os.environ.get("CUDA_VISIBLE_DEVICES", "0") != ""


def _covered(path: Path) -> bool:
    s = str(path.resolve())
    for root in _RO_ROOTS:
        if Path(root).exists() and (s == root or s.startswith(root + "/")):
            return True
    return False


def _ro_binds(python_exe: str | None = None) -> list[str]:
    argv: list[str] = []
    for p in _RO_ROOTS:
        if Path(p).exists():
            argv += ["--bind", f"{p}:{p}:ro"]
    exe = Path(python_exe or sys.executable).resolve()
    prefix = Path(sys.prefix).resolve()
    if exe.parent.name == "bin":
        prefix = exe.parent.parent
    seen: set[str] = set()
    for p in (prefix, exe.parent, exe):
        if not p.exists() or _covered(p):
            continue
        key = str(p)
        if key in seen:
            continue
        seen.add(key)
        argv += ["--bind", f"{key}:{key}:ro"]
    return argv


def _path_env(python_exe: str | None = None) -> str:
    bindir = str(Path(python_exe or sys.executable).resolve().parent)
    host = os.environ.get("PATH", "/usr/bin:/bin")
    parts = host.split(":")
    if bindir not in parts:
        return bindir + ":" + host
    return host


def _env_args(extra: dict[str, str], python_exe: str | None = None) -> list[str]:
    merged = {
        "PATH": extra.get("PATH", _path_env(python_exe)),
        "HOME": extra.get("HOME", "/tmp"),
        "USER": "agent",
        "LANG": os.environ.get("LANG", "C"),
        "LC_ALL": "C",
        "PYTHONNOUSERSITE": "1",
        "TERM": "dumb",
        **{k: v for k, v in extra.items() if k not in {"PATH"}},
    }
    argv: list[str] = []
    for k, v in merged.items():
        argv += ["--env", f"{k}={v}"]
    return argv


def _base(python_exe: str | None = None, nv: bool = False) -> list[str]:
    require_sandbox()
    argv = [APPTAINER, "-s", "exec", "--containall", "--cleanenv", "--no-home", "--net", "--network", "none"]
    argv += _ro_binds(python_exe)
    if nv:
        argv.append("--nv")
    return argv


def run_agent_shell(command: str, workspace: Path, timeout: int = 120) -> dict:
    """Workspace RO except train.py, model.py, scratch/, .git. No GPU, no net, no host home."""
    ws = Path(workspace).resolve()
    scratch = ws / "scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    argv = _base()
    argv += _env_args({"HOME": "/workspace/scratch", "PYTHONDONTWRITEBYTECODE": "1"})
    argv += ["--home", "/workspace/scratch", "--pwd", "/workspace"]
    argv += ["--bind", f"{ws}:/workspace:ro"]
    for name in EDITABLE:
        argv += ["--bind", f"{ws / name}:/workspace/{name}"]
    argv += ["--bind", f"{scratch}:/workspace/scratch"]
    git = ws / ".git"
    if git.exists():
        argv += ["--bind", f"{git}:/workspace/.git"]
    argv += [image(), "/bin/bash", "-lc", command]
    try:
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"exit_code": 124, "stdout": "", "stderr": f"shell timed out after {timeout}s"}
    return {
        "exit_code": proc.returncode,
        "stdout": (proc.stdout or "")[-SHELL_TAIL:],
        "stderr": (proc.stderr or "")[-SHELL_TAIL:],
    }


@dataclass
class ScoredResult:
    train_rc: int
    service_rc: int | None
    hung: bool           # killed by the no-progress watchdog (infrastructure/hang), never a runtime budget
    wall_seconds: float
    train_log: Path
    service_log: Path


def _kill(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.kill()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass


# Shards the service may see for each evaluation split. val_heldout is bound
# only for split="heldout", which the runner allows only on explicit unseal
# (evaluate.py). Every research run mounts three files, never the
# data directory, so the held-out shard does not exist in their namespace.
SHARDS = {
    "research": ("train_pool.bin", "val_probe.bin", "val_research.bin"),
    "heldout": ("train_pool.bin", "val_probe.bin", "val_heldout.bin"),
}


def data_binds(data_dir: Path, split: str = "research") -> list[str]:
    data = Path(data_dir).resolve()
    argv: list[str] = []
    for name in SHARDS[split]:
        argv += ["--bind", f"{data / name}:/data/{name}:ro"]
    return argv


def run_scored(
    exec_dir: Path,
    out_dir: Path,
    data_dir: Path,
    env: dict[str, str],
    no_progress_seconds: float,
    train_log: Path,
    service_log: Path,
    gpu: bool | None = None,
    python_exe: str | None = None,
    service_env: dict[str, str] | None = None,
) -> ScoredResult:
    """One scored run: task-service container + training container.

    exec_dir  -> /run in the TRAINING container (candidate code, FIFOs, bin log)
              -> /run in the SERVICE container (FIFOs only are used)
    out_dir   -> /out in the SERVICE container only. Authoritative results.
    data_dir  -> read-only, SERVICE container only, and only the shards of
                 SHARDS[NANOGPT_EVAL_SPLIT] (never the directory itself).

    There is no total-runtime limit. The only kill is the hang
    watchdog: no protocol progress at the service (/out/progress, advanced on
    every request and evaluation chunk) for `no_progress_seconds`. A candidate that
    keeps making protocol progress, however slowly, is never stopped.
    """
    run = Path(exec_dir).resolve()
    out = Path(out_dir).resolve()
    split = env.get("NANOGPT_EVAL_SPLIT", "research")
    if split not in SHARDS:
        raise ValueError(f"bad eval split {split!r}")
    py = python_exe or sys.executable
    gpu = gpu_available() if gpu is None else gpu

    ipc = run / "ipc"
    ipc.mkdir(parents=True, exist_ok=True)
    for name in ("req", "rep"):
        if not (ipc / name).exists():
            os.mkfifo(ipc / name, 0o600)
    out.mkdir(parents=True, exist_ok=True)
    train_log.parent.mkdir(parents=True, exist_ok=True)
    service_log.parent.mkdir(parents=True, exist_ok=True)

    common = {
        "TMPDIR": "/tmp",
        "PYTHONUNBUFFERED": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "NANOGPT_RUN_DIR": "/run",
        **env,
    }
    lib = Path(py).resolve().parent.parent / "lib"
    if lib.is_dir():
        common["LD_LIBRARY_PATH"] = str(lib) + (
            (":" + os.environ["LD_LIBRARY_PATH"]) if os.environ.get("LD_LIBRARY_PATH") else ""
        )

    # -- service: data + targets, no GPU, no candidate code -------------------
    svc_env = {**common, "HOME": "/out", "OMP_NUM_THREADS": env.get("NANOGPT_SERVICE_THREADS", "2"),
               **(service_env or {})}
    svc_argv = _base(py, nv=False)
    svc_argv += _env_args(svc_env, py)
    svc_argv += ["--home", "/out", "--pwd", "/svc"]
    svc_argv += ["--bind", f"{TASK_DIR}:/svc:ro"]
    svc_argv += ["--bind", f"{run / 'ipc'}:/run/ipc"]
    svc_argv += ["--bind", f"{out}:/out"]
    svc_argv += data_binds(data_dir, split)
    svc_argv += [image(), py, "/svc/service/service.py", "--data-dir", "/data", "--out", "/out",
                 "--req", "/run/ipc/req", "--rep", "/run/ipc/rep"]

    # -- training: candidate code, GPU, no data, no /out ----------------------
    trn_env = {
        **common,
        "HOME": "/run",
        "PYTHONPATH": "/run",
        "TORCHINDUCTOR_CACHE_DIR": "/run/compile_cache",
        "TRITON_CACHE_DIR": "/run/compile_cache",
        "HF_HUB_OFFLINE": "1",
    }
    cuda = os.environ.get("CUDA_VISIBLE_DEVICES")
    if gpu and cuda is not None:
        trn_env["CUDA_VISIBLE_DEVICES"] = cuda
    if not gpu:
        trn_env["CUDA_VISIBLE_DEVICES"] = ""
    (run / "compile_cache").mkdir(parents=True, exist_ok=True)
    trn_argv = _base(py, nv=gpu)
    trn_argv += _env_args(trn_env, py)
    trn_argv += ["--home", "/run", "--pwd", "/run"]
    trn_argv += ["--bind", f"{run}:/run"]
    # Immutable entry wrapper, read-only, outside /run: it sends START to the
    # service (starting the runtime clock) before any editable code executes.
    trn_argv += ["--bind", f"{TASK_DIR / 'immutable'}:/entry:ro"]
    trn_argv += [image(), py, "-I", "/entry/train_entry.py"]

    t0 = time.time()
    hung = False
    progress_file = out / "progress"
    with open(service_log, "w") as slog, open(train_log, "w") as tlog:
        svc = subprocess.Popen(svc_argv, stdout=slog, stderr=subprocess.STDOUT, cwd=str(run))
        trn = subprocess.Popen(trn_argv, stdout=tlog, stderr=subprocess.STDOUT, cwd=str(run))
        svc_dead_at: float | None = None
        kill_reason: str | None = None
        try:
            while trn.poll() is None:
                now = time.time()
                try:
                    last = max(t0, progress_file.stat().st_mtime)
                except FileNotFoundError:
                    last = t0
                if now - last > no_progress_seconds:
                    hung = True
                    kill_reason = (f"no protocol progress for {now - last:.0f}s "
                                   f"(hang watchdog {no_progress_seconds:.0f}s); not a runtime budget")
                    break
                if svc.poll() is not None:
                    svc_dead_at = svc_dead_at or now
                    grace = TRAIN_SHUTDOWN_GRACE if svc.returncode == 0 else SERVICE_DEATH_GRACE
                    if now - svc_dead_at > grace:
                        kill_reason = (f"training still running {grace:.0f}s after the task service "
                                       f"exited (service rc={svc.returncode})")
                        break
                time.sleep(0.5)
        finally:
            if trn.poll() is None:
                _kill(trn)
                tlog.write(f"\n[harness] training process killed: {kill_reason}\n")
                tlog.flush()
            try:
                svc.wait(timeout=SERVICE_EXIT_GRACE)
            except subprocess.TimeoutExpired:
                _kill(svc)
    train_rc = 124 if hung else (trn.returncode if trn.returncode is not None else -9)
    return ScoredResult(
        train_rc=train_rc,
        service_rc=svc.returncode,
        hung=hung,
        wall_seconds=time.time() - t0,
        train_log=train_log,
        service_log=service_log,
    )
