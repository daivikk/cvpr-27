"""Build the four dataset shards. Offline; never inside any sandbox.

Splits are assigned by deterministic document-level hashing, not by taking a
contiguous prefix of the corpus: a contiguous cut would correlate the splits
with dump order and document length. Whole documents are assigned, so no
document contributes tokens to two splits.

    bucket = blake2b(doc_id, key=SPLIT_SALT) % 1000
      0-899  train_pool       930-939  val_probe
    900-929  val_research     940-999  val_heldout

Validation buckets total 10% so one streaming pass fills the held-out shard;
train_pool stops at its target regardless.

    python task/prepare.py fineweb --out DIR --salt HEX --pool-tokens N
    python task/prepare.py parquet --out DIR --salt HEX --pool-tokens N --files a.parquet ...
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

SPLITS = ("train_pool", "val_research", "val_probe", "val_heldout")
BUCKETS = (("train_pool", 900), ("val_research", 930), ("val_probe", 940), ("val_heldout", 1000))


def assign_split(doc_id: str, salt: bytes) -> str:
    h = hashlib.blake2b(doc_id.encode(), key=salt, digest_size=8).digest()
    bucket = int.from_bytes(h, "big") % 1000
    for name, upper in BUCKETS:
        if bucket < upper:
            return name
    raise AssertionError("unreachable")


def parquet_docs(files: list[Path], text_col: str = "text", id_col: str | None = "id"):
    import pyarrow.parquet as pq

    for f in files:
        pf = pq.ParquetFile(f)
        cols = [text_col] + ([id_col] if id_col and id_col in pf.schema.names else [])
        for rg in range(pf.num_row_groups):
            table = pf.read_row_group(rg, columns=cols)
            texts = table.column(text_col).to_pylist()
            ids = table.column(id_col).to_pylist() if len(cols) > 1 else [None] * len(texts)
            for i, (doc_id, text) in enumerate(zip(ids, texts)):
                if text:
                    yield (str(doc_id) if doc_id is not None else f"{f.name}:{rg}:{i}"), text


def fineweb_files(repo: str, subdir: str, cache: Path, max_files: int, revision: str):
    from huggingface_hub import HfApi, hf_hub_download

    names = sorted(
        e.path for e in HfApi().list_repo_tree(repo, path_in_repo=subdir, repo_type="dataset", revision=revision)
        if e.path.endswith(".parquet")
    )[:max_files]
    for n in names:
        print(f"download {n}", file=sys.stderr, flush=True)
        yield Path(hf_hub_download(repo, n, repo_type="dataset", cache_dir=str(cache), revision=revision))


def build(docs, out: Path, salt: bytes, targets: dict[str, int], source: dict) -> dict:
    import tiktoken

    enc = tiktoken.get_encoding("gpt2")
    eot = enc.eot_token
    out.mkdir(parents=True, exist_ok=True)
    handles = {s: open(out / f"{s}.bin", "wb") for s in SPLITS}
    tokens = dict.fromkeys(SPLITS, 0)
    nbytes = dict.fromkeys(SPLITS, 0)
    ndocs = dict.fromkeys(SPLITS, 0)
    seen = 0
    try:
        for doc_id, text in docs:
            if all(tokens[s] >= targets[s] for s in SPLITS):
                break
            split = assign_split(doc_id, salt)
            seen += 1
            if tokens[split] >= targets[split]:
                continue
            ids = enc.encode_ordinary(text)
            ids.append(eot)
            handles[split].write(np.asarray(ids, dtype=np.uint16).tobytes())
            tokens[split] += len(ids)
            nbytes[split] += len(text.encode("utf-8"))
            ndocs[split] += 1
            if seen % 100_000 == 0:
                print({s: f"{tokens[s]/1e6:.1f}/{targets[s]/1e6:.1f}M" for s in SPLITS},
                      file=sys.stderr, flush=True)
    finally:
        for fh in handles.values():
            fh.close()

    def sha(p: Path) -> str:
        h = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                h.update(chunk)
        return h.hexdigest()

    meta = {
        **source,
        "tokenizer": "tiktoken/gpt2",
        "eot_token": eot,
        "buckets": dict(BUCKETS),
        "split_salt_sha256": hashlib.sha256(salt).hexdigest(),
        "targets": targets,
        "tokens": tokens,
        "documents": ndocs,
        "bytes": nbytes,
        "bytes_per_token": {s: (nbytes[s] / tokens[s] if tokens[s] else None) for s in SPLITS},
        "sha256": {s: sha(out / f"{s}.bin") for s in SPLITS},
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True))
    return meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("source", choices=["fineweb", "parquet"])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--salt", required=True, help="SPLIT_SALT as hex; frozen in config.yaml")
    ap.add_argument("--pool-tokens", type=int, required=True)
    ap.add_argument("--research-tokens", type=int, default=9_000_000)
    ap.add_argument("--probe-tokens", type=int, default=1_200_000)
    ap.add_argument("--heldout-tokens", type=int, default=35_000_000)
    ap.add_argument("--files", nargs="*", type=Path, default=[])
    ap.add_argument("--repo", default="HuggingFaceFW/fineweb-edu")
    ap.add_argument("--subdir", default="sample/10BT")
    ap.add_argument("--revision", default="87f09149ef4734204d70ed1d046ddc9ca3f2b8f9", help="the snapshot the paper used")
    ap.add_argument("--cache", type=Path, default=Path("~/.cache/huggingface/hub").expanduser())
    ap.add_argument("--max-files", type=int, default=6)
    args = ap.parse_args()

    salt = bytes.fromhex(args.salt)
    targets = {"train_pool": args.pool_tokens, "val_research": args.research_tokens,
               "val_probe": args.probe_tokens, "val_heldout": args.heldout_tokens}
    if args.source == "fineweb":
        files = fineweb_files(args.repo, args.subdir, args.cache, args.max_files, args.revision)
        source = {"dataset": args.repo, "subdir": args.subdir}
    else:
        files = iter(args.files)
        source = {"dataset": "local_parquet", "files": [str(f) for f in args.files]}
    docs = (d for f in files for d in parquet_docs([f]))
    meta = build(docs, args.out, salt, targets, source)
    print(json.dumps(meta["tokens"], indent=2))
    short = [s for s in SPLITS if meta["tokens"][s] < targets[s]]
    if short:
        print(f"WARNING: under target for {short}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
