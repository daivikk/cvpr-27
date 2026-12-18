"""Freeze the document-level split. Offline, CPU, never inside any sandbox.

Re-reads the exact source parquet files prepare.py consumed, recomputes every
document's split with the frozen SPLIT_SALT, and records:

  source_assignment_sha256   sha256 over "doc_id<TAB>split" for EVERY document in
                             the source files, in stream order (partition membership)
  doc_ids_sha256[split]      sha256 over the ordered doc ids actually written to
                             each shard (prepare.py keeps a split's docs until its
                             token target is met, so these are a per-split prefix)
  document_assignment_sha256 one hash over the rule, salt hash, source files and
                             both of the above; this is the value frozen in config.yaml

It then VERIFIES the reconstruction against the shards without re-tokenising
everything: the first and last written documents of every split are tokenised
and compared to the first and last tokens of the shard. No loss is computed and
no model touches any shard.

    python task/split_manifest.py --data DIR --salt fineweb-edu-v1 --files A.parquet B.parquet --out MANIFEST_DIR
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare import BUCKETS, SPLITS, assign_split  # noqa: E402

RULE = "bucket = int.from_bytes(blake2b(doc_id.utf8, key=salt, digest_size=8), 'big') % 1000"


def source_docs(files: list[Path], text_col: str = "text", id_col: str = "id"):
    """Same order and the same empty-text filter as prepare.parquet_docs."""
    import pyarrow.parquet as pq

    for f in files:
        pf = pq.ParquetFile(f)
        has_id = id_col in pf.schema.names
        for rg in range(pf.num_row_groups):
            table = pf.read_row_group(rg, columns=[text_col] + ([id_col] if has_id else []))
            texts = table.column(text_col).to_pylist()
            ids = table.column(id_col).to_pylist() if has_id else [None] * len(texts)
            for i, (doc_id, text) in enumerate(zip(ids, texts)):
                if text:
                    yield (str(doc_id) if doc_id is not None else f"{f.name}:{rg}:{i}"), text


def _sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def build(data: Path, salt: bytes, files: list[Path], out: Path, hash_sources: bool = True) -> dict:
    import tiktoken

    enc = tiktoken.get_encoding("gpt2")
    meta_path = data / "meta.json"
    meta = json.loads(meta_path.read_text())
    if hashlib.sha256(salt).hexdigest() != meta["split_salt_sha256"]:
        raise SystemExit("salt does not match the salt this dataset was built with")
    want = meta["documents"]

    src_hash = hashlib.sha256()
    id_hash = {s: hashlib.sha256() for s in SPLITS}
    counts = dict.fromkeys(SPLITS, 0)       # all source docs per split
    written = dict.fromkeys(SPLITS, 0)      # docs that went into the shard
    first_text: dict[str, str] = {}
    last_text: dict[str, str] = {}
    first_id: dict[str, str] = {}
    last_id: dict[str, str] = {}
    seen: set[str] = set()
    duplicates = 0
    out.mkdir(parents=True, exist_ok=True)
    id_files = {s: gzip.open(out / f"{s}.doc_ids.txt.gz", "wt") for s in SPLITS}
    try:
        for n, (doc_id, text) in enumerate(source_docs(files)):
            if doc_id in seen:
                duplicates += 1
            seen.add(doc_id)
            split = assign_split(doc_id, salt)
            src_hash.update(f"{doc_id}\t{split}\n".encode())
            counts[split] += 1
            if written[split] < want[split]:
                written[split] += 1
                id_hash[split].update(doc_id.encode() + b"\n")
                id_files[split].write(doc_id + "\n")
                if split not in first_text:
                    first_text[split], first_id[split] = text, doc_id
                last_text[split], last_id[split] = text, doc_id
            if n % 250_000 == 0:
                print(f"{n} docs {written}", file=sys.stderr, flush=True)
    finally:
        for fh in id_files.values():
            fh.close()

    checks = {}
    for s in SPLITS:
        shard = data / f"{s}.bin"
        n_tok = shard.stat().st_size // 2
        head = enc.encode_ordinary(first_text[s]) + [enc.eot_token]
        tail = enc.encode_ordinary(last_text[s]) + [enc.eot_token]
        got_head = np.fromfile(shard, dtype=np.uint16, count=len(head))
        got_tail = np.fromfile(shard, dtype=np.uint16, count=len(tail), offset=2 * (n_tok - len(tail)))
        checks[s] = {
            "documents_expected": want[s], "documents_reconstructed": written[s],
            "head_tokens_match": bool(np.array_equal(got_head, np.asarray(head, dtype=np.uint16))),
            "tail_tokens_match": bool(np.array_equal(got_tail, np.asarray(tail, dtype=np.uint16))),
            "tokens_in_shard": int(n_tok), "tokens_in_meta": int(meta["tokens"][s]),
        }
    verified = duplicates == 0 and all(
        c["documents_expected"] == c["documents_reconstructed"] and c["head_tokens_match"]
        and c["tail_tokens_match"] and c["tokens_in_shard"] == c["tokens_in_meta"] for c in checks.values())

    sources = [{"name": f.name, "resolved": str(f.resolve().name), "bytes": f.stat().st_size,
                "sha256": _sha_file(f) if hash_sources else None} for f in files]
    core = {
        "rule": RULE,
        "buckets": dict(BUCKETS),
        "split_salt_sha256": hashlib.sha256(salt).hexdigest(),
        "sources": [{"name": x["name"], "sha256": x["sha256"]} for x in sources],
        "source_assignment_sha256": src_hash.hexdigest(),
        "doc_ids_sha256": {s: id_hash[s].hexdigest() for s in SPLITS},
    }
    manifest = {
        **core,
        "document_assignment_sha256": hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest(),
        "dataset_meta_sha256": _sha_file(meta_path),
        "shard_sha256": meta["sha256"],
        "source_documents": sum(counts.values()),
        "source_documents_per_split": counts,
        "duplicate_doc_ids": duplicates,
        "first_doc_id": first_id, "last_doc_id": last_id,
        "checks": checks,
        "verified": verified,
    }
    (out / "split_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--salt", required=True, help="the SPLIT_SALT string (utf-8), as in config.yaml")
    ap.add_argument("--files", nargs="+", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    m = build(args.data, args.salt.encode(), args.files, args.out)
    print(json.dumps({k: m[k] for k in ("document_assignment_sha256", "verified", "checks")}, indent=2))
    return 0 if m["verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
