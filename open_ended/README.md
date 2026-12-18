# Open-ended research

In these two environments the agent edits training code instead of picking from a grid. As in the
search spaces, Text and Vision differ only in how each run's results are shown: `inspect_run` returns
the same record as tables or as plots. This is the code behind Section 5 of the paper. The
final scores of every pair and the replayed edit categories are in
[VisX-traces](https://huggingface.co/datasets/zlab-princeton/VisX-traces) (`open_ended_pairs`,
`open_ended_replay`); this code runs new pairs.

| | NanoGPT | Autoresearch |
|---|---|---|
| Task | edit `model.py` and `train.py` of nanoGPT on FineWeb-Edu | edit `train.py` of [karpathy/autoresearch](https://github.com/karpathy/autoresearch) |
| Score | validation loss after 70M training tokens | validation bits per byte after 300 s of training |
| Attempts per arm | 50 | 25 |
| Paper pairs | 4–9 | 17–21 |
| Per arm in the paper | about 9 h on one L40, 8.5M input tokens | about 3 h on one L40, 7M input tokens |

A pair is two arms, Text and Vision, with the same research seed and the same baseline run. A
held-out score retrains the best program on five unseen seeds.

## What a run needs

- One NVIDIA GPU, [Apptainer](https://apptainer.org), and `OPENAI_API_KEY` (optionally `OPENAI_BASE_URL`).
- The sandbox image, built once: `apptainer build sandbox.sif sandbox.def`.
- A Python environment with PyTorch, `openai`, `pyyaml`, `numpy` and `matplotlib`. The sandbox binds
  this environment read-only into every container; the agent shell has no network and no API key.

## Autoresearch

```bash
cd autoresearch
python fetch_upstream.py                         # karpathy/autoresearch at the pinned commit
python -c "from harness.runner import apply_upstream_patch; apply_upstream_patch('/tmp/ar')"
python /tmp/ar/prepare.py --num-shards 10        # data in ~/.cache/autoresearch
python run.py --pair 17                          # Text and Vision, in the pair's order
python evaluate.py --run runs/pair17_text --artifact best
```

`upstream.patch` makes upstream's time budget, data path and evaluation readable by the harness and
lowers the device batch size from 128 to 64 so compilation fits on an L40 (the total batch is unchanged).

## NanoGPT

```bash
cd nanogpt
export NANOGPT_DATA_DIR=$PWD/data/r2
python task/prepare.py fineweb --out data/r1 --salt $(printf fineweb-edu-v1 | xxd -p) \
    --pool-tokens 1000000000 --research-tokens 9000000 --probe-tokens 1200000 \
    --heldout-tokens 35000000 --max-files 3
python task/split_manifest.py --data data/r1 --salt fineweb-edu-v1 --files PARQUET... --out data/r1.split
python task/extend_split.py --old data/r1 --new data/r2 --salt fineweb-edu-v1 --split val_research \
    --tokens 20000000 --split-ids data/r1.split --files PARQUET...
python run.py --pair 4
python audit.py runs/pair04_text                 # one-pass audit of the selected program
python evaluate.py --run runs/pair04_text --artifact best --unseal-heldout
```

`PARQUET...` are the FineWeb-Edu files `prepare.py` downloaded. Every run checks the data against
the hashes in `config.yaml` and refuses a mismatch. The agent never sees `val_heldout`; only
`evaluate.py --unseal-heldout` reads it, and each access is logged.

## Tests

```bash
cd autoresearch && python -m pytest tests -q
cd nanogpt && python -m pytest tests -q
```

The tests need Apptainer but no GPU, data or API key. The few that need them are skipped:
set `NANOGPT_DATA_DIR` or `NANOGPT_TEST_DATA` to run them.
