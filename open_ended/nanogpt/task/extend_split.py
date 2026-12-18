"""Extend ONE evaluation shard with more documents of the same frozen split.

Offline, CPU, never inside any sandbox. Writes a new dataset revision directory;
the existing dataset directory is never modified.

Nothing about membership changes: the salt, the bucket rule, the tokenizer and
the source stream order are exactly those of prepare.py. prepare.py writes a
split's documents in stream order until its token target is met, so a larger
target yields the SAME prefix followed by the next documents of that split.
This tool reproduces precisely that: it copies the old shard bytes, skips the
split's documents already written (their count comes from the old meta.json),
and appends the following documents of the same split until the new target.
Other shards are hard-linked unchanged. A test proves extend(T1 -> T2) is
byte-identical to prepare(T2).

    python task/extend_split.py --old DIR --new DIR --salt fineweb-edu-v1 --split val_research \
        --tokens 20000000 --files A.parquet B.parquet --split-ids DIR_WITH_*.doc_ids.txt.gz
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare import SPLITS, assign_split, parquet_docs  # noqa: E402


def _sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha_prefix(p: Path, nbytes: int) -> str:
    h = hashlib.sha256()
    left = nbytes
    with p.open("rb") as f:
        while left:
            chunk = f.read(min(1 << 22, left))
            if not chunk:
                break
            h.update(chunk)
            left -= len(chunk)
    return h.hexdigest()


def extend(old: Path, new: Path, salt: bytes, split: str, tokens: int, files: list[Path],
           split_ids: Path | None = None, block: int = 512) -> dict:
    import tiktoken

    if split not in SPLITS or split == "train_pool":
        raise SystemExit(f"refusing to extend {split!r}")
    meta = json.loads((old / "meta.json").read_text())
    if hashlib.sha256(salt).hexdigest() != meta["split_salt_sha256"]:
        raise SystemExit("salt does not match the dataset")
    old_tokens = int(meta["tokens"][split])
    if tokens <= old_tokens:
        raise SystemExit(f"{split} already has {old_tokens} tokens")
    if new.exists():
        raise SystemExit(f"refusing to overwrite {new}")
    new.mkdir(parents=True)
    for s in SPLITS:
        if s != split:
            os.link(old / f"{s}.bin", new / f"{s}.bin")   # unchanged bytes, not read
    shutil.copyfile(old / f"{split}.bin", new / f"{split}.bin")

    enc = tiktoken.get_encoding("gpt2")
    skip = int(meta["documents"][split])
    seen = 0
    added_tokens = 0
    added_bytes = 0
    appended: list[dict] = []
    ids_hash = hashlib.sha256()
    with open(new / f"{split}.bin", "ab") as out:
        for doc_id, text in (d for f in files for d in parquet_docs([f])):
            if assign_split(doc_id, salt) != split:
                continue
            seen += 1
            if seen <= skip:
                continue
            if old_tokens + added_tokens >= tokens:
                break
            ids = enc.encode_ordinary(text)
            ids.append(enc.eot_token)
            out.write(np.asarray(ids, dtype=np.uint16).tobytes())
            added_tokens += len(ids)
            added_bytes += len(text.encode("utf-8"))
            appended.append({"doc_id": doc_id, "tokens": len(ids)})
            ids_hash.update(doc_id.encode() + b"\n")
    if old_tokens + added_tokens < tokens:
        raise SystemExit(f"source exhausted: {old_tokens + added_tokens} < {tokens}")

    shard = new / f"{split}.bin"
    prefix_identical = _sha_prefix(shard, 2 * old_tokens) == meta["sha256"][split]

    # membership proof: every appended id is assigned to `split` by the frozen rule
    # and appears in no other split's written id list
    rule_ok = all(assign_split(a["doc_id"], salt) == split for a in appended)
    overlap = {}
    if split_ids is not None:
        added = {a["doc_id"] for a in appended}
        for s in SPLITS:
            p = Path(split_ids) / f"{s}.doc_ids.txt.gz"
            if p.exists():
                with gzip.open(p, "rt") as f:
                    written = {line.rstrip("\n") for line in f}
                overlap[s] = len(added & written)

    new_meta = json.loads(json.dumps(meta))
    new_meta["targets"][split] = tokens
    new_meta["tokens"][split] = old_tokens + added_tokens
    new_meta["documents"][split] = skip + len(appended)
    new_meta["bytes"][split] = int(meta["bytes"][split]) + added_bytes
    new_meta["bytes_per_token"][split] = new_meta["bytes"][split] / new_meta["tokens"][split]
    new_meta["sha256"][split] = _sha_file(shard)
    new_meta["revision"] = {"extends_meta_sha256": _sha_file(old / "meta.json"), "extended_split": split,
                            "old_tokens": old_tokens, "old_sha256": meta["sha256"][split]}
    (new / "meta.json").write_text(json.dumps(new_meta, indent=2, sort_keys=True))
    span = block + 1
    record = {
        "split": split,
        "split_salt_sha256": meta["split_salt_sha256"],
        "old": {"sha256": meta["sha256"][split], "tokens": old_tokens, "documents": skip,
                "contexts": old_tokens // span},
        "new": {"sha256": new_meta["sha256"][split], "tokens": new_meta["tokens"][split],
                "documents": new_meta["documents"][split], "contexts": new_meta["tokens"][split] // span},
        "old_shard_is_byte_prefix_of_new": prefix_identical,
        "appended_documents": len(appended),
        "appended_tokens": added_tokens,
        "appended_doc_ids_sha256": ids_hash.hexdigest(),
        "appended_all_assigned_to_split_by_frozen_rule": rule_ok,
        "appended_overlap_with_written_ids": overlap,
        "old_meta_sha256": new_meta["revision"]["extends_meta_sha256"],
        "new_meta_sha256": _sha_file(new / "meta.json"),
    }
    with gzip.open(new / f"{split}.appended_doc_ids.jsonl.gz", "wt") as f:
        for a in appended:
            f.write(json.dumps(a) + "\n")
    (new / "extension.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return record


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", required=True, type=Path)
    ap.add_argument("--new", required=True, type=Path)
    ap.add_argument("--salt", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--tokens", required=True, type=int)
    ap.add_argument("--files", nargs="+", required=True, type=Path)
    ap.add_argument("--split-ids", type=Path, default=None)
    args = ap.parse_args()
    rec = extend(args.old, args.new, args.salt.encode(), args.split, args.tokens, args.files, args.split_ids)
    print(json.dumps(rec, indent=2))
    ok = (rec["old_shard_is_byte_prefix_of_new"] and rec["appended_all_assigned_to_split_by_frozen_rule"]
          and not any(v for s, v in rec["appended_overlap_with_written_ids"].items() if s != args.split))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
