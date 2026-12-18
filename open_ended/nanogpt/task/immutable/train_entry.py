"""Immutable training entry point. Runs BEFORE any editable code.

The training container executes `python -I /entry/train_entry.py`, with /entry a
read-only bind of task/immutable. `-I` ignores PYTHONPATH and the user site, so
nothing in the writable run directory can shadow what this file imports. It:

  1. opens the service pipes (the service opens them only after data preload);
  2. sends START once -- the service starts the runtime clock (telemetry only);
  3. only then puts the run directory on sys.path and executes editable train.py
     in this process, handing the open pipe descriptors to stream.py.

Everything train.py and model.py do -- imports, model construction, compilation,
any computation before or between data requests, training, probes, final
scoring -- therefore happens after START and is included in runtime_seconds.
"""

import os
import runpy
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wire  # noqa: E402  (the read-only copy beside this file)

RUN_DIR = os.environ.get("NANOGPT_RUN_DIR", "/run")


def main() -> None:
    fout = open(os.path.join(RUN_DIR, "ipc", "req"), "wb", buffering=0)
    fin = open(os.path.join(RUN_DIR, "ipc", "rep"), "rb", buffering=0)
    wire.write_json(fout, wire.OP_START, {})
    wire.expect(fin, wire.OP_START_OK)
    os.environ["NANOGPT_IPC_FDS"] = f"{fout.fileno()}:{fin.fileno()}"
    # the pipe objects must outlive train.py
    main.pipes = (fout, fin)

    script = os.environ.get("NANOGPT_TRAIN_SCRIPT") or os.path.join(RUN_DIR, "train.py")
    extra = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    sys.path[:0] = [os.path.dirname(os.path.abspath(script))] + extra
    sys.argv = [script]
    try:
        sys.stdout.reconfigure(line_buffering=True)
        sys.stderr.reconfigure(line_buffering=True)
    except Exception:
        pass
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
