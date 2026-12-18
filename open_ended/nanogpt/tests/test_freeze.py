"""The frozen document-level split and the held-out seal. No GPU, no containers."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "task"))

import prepare  # noqa: E402
import run as run_mod  # noqa: E402
from harness import runner, sandbox  # noqa: E402

CFG = yaml.safe_load((ROOT / "config.yaml").read_text())


# --- the split -------------------------------------------------------------------

def test_split_rule_is_pinned():
    """Golden buckets under the frozen salt. Any change to the hash, key, byte
    order or bucket table changes these and must fail loudly."""
    want = {"doc-1": 222, "doc-2": 981, "doc-3": 674, "doc-4": 402, "doc-7": 30, "doc-11": 10}
    for d, b in want.items():
        h = hashlib.blake2b(d.encode(), key=CFG["split_salt"].encode(), digest_size=8).digest()
        assert int.from_bytes(h, "big") % 1000 == b
    assert prepare.assign_split("doc-2", b"fineweb-edu-v1") == "val_heldout"
    assert prepare.assign_split("doc-1", b"fineweb-edu-v1") == "train_pool"
    assert dict(prepare.BUCKETS) == {"train_pool": 900, "val_research": 930, "val_probe": 940, "val_heldout": 1000}


def test_config_freezes_split_and_matches_the_manifest():
    assert CFG["split_salt"] == "fineweb-edu-v1"
    assert CFG["split_salt_sha256"] == hashlib.sha256(b"fineweb-edu-v1").hexdigest()
    man = json.loads((ROOT / CFG["split_manifest"]).read_text())
    assert man["verified"] is True and man["duplicate_doc_ids"] == 0
    assert man["document_assignment_sha256"] == CFG["document_assignment_sha256"]
    assert man["split_salt_sha256"] == CFG["split_salt_sha256"]
    assert man["shard_sha256"] == CFG["dataset_sha256"]
    assert man["dataset_meta_sha256"] == CFG["dataset_meta_sha256"]
    for s, c in man["checks"].items():
        assert c["head_tokens_match"] and c["tail_tokens_match"], s
        assert c["documents_expected"] == c["documents_reconstructed"], s


DATA = Path(CFG["data_dir"] or os.environ.get("NANOGPT_DATA_DIR", "/nonexistent"))


@pytest.mark.skipif(not (DATA / "meta.json").exists(), reason="set NANOGPT_DATA_DIR to the prepared dataset")
def test_real_dataset_is_the_frozen_one():
    runner.check_dataset_frozen({**CFG, "data_dir": str(DATA)})


def _tiny_source(tmp: Path, n_docs: int = 400):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    try:
        import tiktoken
        tiktoken.get_encoding("gpt2")
    except Exception:
        pytest.skip("tiktoken gpt2 encoding unavailable offline")
    ids = [f"<urn:uuid:{i:08d}>" for i in range(n_docs)]
    texts = [f"document {i} " + "word " * (5 + i % 17) for i in range(n_docs)]
    f = tmp / "000_00000.parquet"
    pq.write_table(pa.table({"text": texts, "id": ids}), f, row_group_size=64)
    return f


def test_split_manifest_reconstructs_and_verifies(tmp_path):
    import split_manifest as sm
    f = _tiny_source(tmp_path)
    data = tmp_path / "data"
    salt = b"fineweb-edu-v1"
    targets = {"train_pool": 3000, "val_research": 400, "val_probe": 150, "val_heldout": 600}
    prepare.build(prepare.parquet_docs([f]), data, salt, targets, {"dataset": "t"})
    m = sm.build(data, salt, [f], tmp_path / "man")
    assert m["verified"], m["checks"]
    m2 = sm.build(data, salt, [f], tmp_path / "man2")
    assert m2["document_assignment_sha256"] == m["document_assignment_sha256"], "not deterministic"
    with pytest.raises(SystemExit):
        sm.build(data, b"another-salt", [f], tmp_path / "man3")
    # a shard that does not match the reconstruction is caught
    shard = data / "val_probe.bin"
    shard.chmod(0o644)
    raw = np.fromfile(shard, dtype=np.uint16)
    raw[-2] ^= 1
    raw.tofile(shard)
    assert not sm.build(data, salt, [f], tmp_path / "man4")["verified"]


def _frozen_fixture(tmp: Path) -> dict:
    data = tmp / "data"
    data.mkdir()
    meta = {"split_salt_sha256": hashlib.sha256(b"s1").hexdigest(), "sha256": {"train_pool": "aa"}}
    (data / "meta.json").write_text(json.dumps(meta))
    man = {"document_assignment_sha256": "dd", "dataset_meta_sha256": runner.sha256_file(data / "meta.json"),
           "verified": True}
    (tmp / "m.json").write_text(json.dumps(man))
    return {"data_dir": str(data), "split_salt": "s1", "dataset_sha256": {"train_pool": "aa"},
            "dataset_meta_sha256": man["dataset_meta_sha256"], "split_manifest": str(tmp / "m.json"),
            "document_assignment_sha256": "dd"}


def test_check_dataset_frozen_catches_every_drift(tmp_path):
    cfg = _frozen_fixture(tmp_path)
    runner.check_dataset_frozen(cfg)
    for key, bad in (("split_salt", "s2"), ("split_salt", None), ("dataset_sha256", {"train_pool": "ab"}),
                     ("dataset_meta_sha256", "x"), ("document_assignment_sha256", "de"), ("split_manifest", None)):
        with pytest.raises(runner.DatasetNotFrozen):
            runner.check_dataset_frozen({**cfg, key: bad})


# --- the held-out seal --------------------------------------------------------------

def test_research_binds_never_include_heldout(tmp_path):
    argv = sandbox.data_binds(tmp_path, "research")
    joined = " ".join(argv)
    assert "val_heldout" not in joined and joined.count("--bind") == 3
    assert f"{tmp_path.resolve()}:/data" not in joined, "the data directory itself is never bound"
    assert "val_heldout.bin" in " ".join(sandbox.data_binds(tmp_path, "heldout"))
    assert "val_research" not in " ".join(sandbox.data_binds(tmp_path, "heldout"))


def test_execute_run_refuses_heldout_without_unseal(tmp_path, monkeypatch):
    called = []
    monkeypatch.setattr(sandbox, "run_scored", lambda *a, **k: called.append(1))
    cfg = {"data_dir": str(tmp_path / "data")}
    with pytest.raises(runner.HeldoutSealed):
        runner.execute_run(cfg, tmp_path, "r", 1, tmp_path / "l", tmp_path / "t", split="heldout")
    assert not called and not (tmp_path / "heldout_access.jsonl").exists()


def test_unsealed_access_is_logged(tmp_path):
    runner._log_heldout_access({"data_dir": str(tmp_path / "data")}, {"run_id": "best_seed_20001"})
    rows = [json.loads(l) for l in (tmp_path / "heldout_access.jsonl").read_text().splitlines()]
    assert rows[0]["run_id"] == "best_seed_20001" and "ts" in rows[0]


def test_evaluate_requires_explicit_unseal():
    proc = subprocess.run([sys.executable, str(ROOT / "evaluate.py"), "--sources", "/nonexistent"],
                          capture_output=True, text=True, timeout=120)
    assert proc.returncode != 0 and "sealed" in proc.stderr


def test_extending_a_split_equals_building_it_at_the_larger_target(tmp_path):
    """extend(T1 -> T2) must be byte-identical to prepare(T2): same membership,
    same order, old shard a byte prefix, other shards untouched."""
    import extend_split as es
    f = _tiny_source(tmp_path, n_docs=1200)
    salt = b"fineweb-edu-v1"
    small = {"train_pool": 3000, "val_research": 150, "val_probe": 150, "val_heldout": 600}
    large = {**small, "val_research": 500}   # the tiny source holds ~640 research tokens
    prepare.build(prepare.parquet_docs([f]), tmp_path / "direct", salt, large, {"dataset": "t"})
    prepare.build(prepare.parquet_docs([f]), tmp_path / "old", salt, small, {"dataset": "t"})
    rec = es.extend(tmp_path / "old", tmp_path / "new", salt, "val_research", 500, [f])
    for s in prepare.SPLITS:
        assert (tmp_path / "new" / f"{s}.bin").read_bytes() == (tmp_path / "direct" / f"{s}.bin").read_bytes(), s
    old = (tmp_path / "old" / "val_research.bin").read_bytes()
    assert (tmp_path / "new" / "val_research.bin").read_bytes()[:len(old)] == old
    assert rec["old_shard_is_byte_prefix_of_new"] and rec["appended_all_assigned_to_split_by_frozen_rule"]
    direct = json.loads((tmp_path / "direct" / "meta.json").read_text())
    new = json.loads((tmp_path / "new" / "meta.json").read_text())
    for k in ("tokens", "documents", "sha256"):
        assert new[k] == direct[k], k
    with pytest.raises(SystemExit):
        es.extend(tmp_path / "old", tmp_path / "new2", salt, "train_pool", 10 ** 6, [f])
