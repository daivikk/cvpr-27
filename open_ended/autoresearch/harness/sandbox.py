"""Isolation through Apptainer: no network, no API keys, and only train.py writable."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

BACKEND = "apptainer"
APPTAINER = shutil.which("apptainer") or shutil.which("singularity") or "/usr/bin/apptainer"
HERE = Path(__file__).resolve().parent.parent
_RO_ROOTS = ("/usr", "/bin", "/sbin", "/lib", "/lib64", "/etc", "/opt")
SHELL_TAIL = 65536
_PINNED: dict[str, str] = {}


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
    """train.py is the only writable, persistent file. HOME is the container's private tmpfs, so
    nothing else the agent writes survives the call: no notes, no git reflog past a rollback."""
    ws = Path(workspace).resolve()
    argv = _base()
    argv += _env_args({"HOME": "/tmp"})
    argv += ["--home", "/tmp", "--pwd", "/workspace"]
    argv += ["--bind", f"{ws}:/workspace:ro"]
    argv += ["--bind", f"{ws / 'train.py'}:/workspace/train.py"]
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


def run_scored_training(
    exec_dir: Path,
    env: dict[str, str],
    timeout: int,
    python_exe: str | None = None,
) -> subprocess.CompletedProcess:
    """GPU allowed. No agent workspace. No API keys. Fresh compile cache under exec_dir."""
    run = Path(exec_dir).resolve()
    py = python_exe or sys.executable
    extra = {
        "HOME": "/run",
        "TMPDIR": "/tmp",
        "PYTHONUNBUFFERED": "1",
        "TORCHINDUCTOR_CACHE_DIR": "/run/compile_cache",
        "TRITON_CACHE_DIR": "/run/compile_cache",
        "HF_HUB_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        **env,
    }
    cuda = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cuda is not None:
        extra["CUDA_VISIBLE_DEVICES"] = cuda
    lib = Path(py).resolve().parent.parent / "lib"
    if lib.is_dir():
        extra["LD_LIBRARY_PATH"] = str(lib) + ((":" + os.environ["LD_LIBRARY_PATH"]) if os.environ.get("LD_LIBRARY_PATH") else "")
    cache = env.get("AUTORESEARCH_CACHE_DIR")
    if cache:
        extra["HF_HOME"] = str(Path(cache) / "hf")
    (run / "compile_cache").mkdir(parents=True, exist_ok=True)
    argv = _base(py, nv=True)
    argv += _env_args(extra, py)
    argv += ["--home", "/run", "--pwd", "/run"]
    argv += ["--bind", f"{run}:/run"]
    if cache and Path(cache).exists():
        argv += ["--bind", f"{cache}:{cache}:ro"]
    argv += [image(), py, "/run/train.py"]
    return subprocess.run(argv, cwd=str(run), capture_output=True, text=True, timeout=timeout)
