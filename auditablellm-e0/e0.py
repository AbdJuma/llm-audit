# -*- coding: utf-8 -*-
# AuditableLLM (MDPI Electronics) - Experiment E0 from scratch (local)
# - E0-A Technical Integrity: deletion / reordering / digest corruption (20 trials)
# - E0-B Audit Efficiency: baseline vs audited (5 runs)
# Core: SHA-256, JSONL, hash-chain, canonical (deterministic) serialization
#
# Usage:
#   python e0.py --download_data --steps 1000 --trials 20 --runs 5
#   python e0.py --steps 1000 --trials 20 --runs 5 --verify_mode chain_only
#
# Notes:
# - verify_mode=chain_only is the paper-style "offline verification" (fast).
# - verify_mode=full additionally recomputes param_digest from meta (slow if digest_bytes large).

import argparse
import gzip
import hashlib
import json
import random
import shutil
import sys
import time
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd

GENESIS = "0" * 64
MOVIELENS_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"


def canonical_json_bytes(obj) -> bytes:
    s = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return s.encode("utf-8")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def download_movielens(data_dir: Path) -> Path:
    ensure_dir(data_dir)
    zip_path = data_dir / "ml-latest-small.zip"
    target_folder = data_dir / "ml-latest-small"
    ratings_path = target_folder / "ratings.csv"

    if not zip_path.exists():
        print(f"[data] Downloading: {MOVIELENS_URL}")
        urlretrieve(MOVIELENS_URL, zip_path)

    if not ratings_path.exists():
        print(f"[data] Extracting: {zip_path}")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(data_dir)

    if not ratings_path.exists():
        raise FileNotFoundError(f"ratings.csv not found at {ratings_path.resolve()}")

    return ratings_path


def load_ratings(ratings_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(ratings_csv)
    required = {"userId", "movieId", "rating", "timestamp"}
    if not required.issubset(df.columns):
        raise ValueError(f"ratings.csv missing columns: {required - set(df.columns)}")
    df = df.sort_values("timestamp", ascending=True).reset_index(drop=True)
    return df


def deterministic_delta_bytes(step: int, row: dict, seed: int, digest_bytes: int) -> bytes:
    base_payload = {
        "seed": seed,
        "step": step,
        "userId": int(row["userId"]),
        "movieId": int(row["movieId"]),
        "rating": float(row["rating"]),
        "ts_data": int(row["timestamp"]),
    }
    base = canonical_json_bytes(base_payload)

    out = bytearray()
    counter = 0
    prev = base
    while len(out) < digest_bytes:
        block = hashlib.sha256(prev + counter.to_bytes(4, "little")).digest()
        out.extend(block)
        prev = block
        counter += 1

    return bytes(out[:digest_bytes])


def compute_param_digest(step: int, row: dict, seed: int, digest_bytes: int) -> str:
    delta = deterministic_delta_bytes(step, row, seed, digest_bytes)
    return sha256_hex(delta)


def compute_chain_hash(prev_hash: str, payload: dict) -> str:
    blob = (prev_hash + "|").encode("utf-8") + canonical_json_bytes(payload)
    return sha256_hex(blob)


def write_manifest(records, manifest_path: Path) -> None:
    ensure_dir(manifest_path.parent)
    with open(manifest_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def gzip_size_bytes(path: Path) -> int:
    gz_path = path.with_suffix(path.suffix + ".gz")
    with open(path, "rb") as fin, gzip.open(gz_path, "wb") as fout:
        shutil.copyfileobj(fin, fout)
    return gz_path.stat().st_size


def build_manifest(df: pd.DataFrame, steps: int, seed: int, digest_bytes: int, manifest_path: Path) -> None:
    rng = random.Random(seed)
    prev = GENESIS
    records = []
    n = len(df)

    for step in range(steps):
        row = df.iloc[step % n].to_dict()
        op_id = rng.choice(["train", "finetune", "compliance"])
        ts_wall = time.time()

        param_digest = compute_param_digest(step, row, seed, digest_bytes)

        payload = {
            "op_id": op_id,
            "meta": {
                "userId": int(row["userId"]),
                "movieId": int(row["movieId"]),
                "rating": float(row["rating"]),
                "ts_data": int(row["timestamp"]),
                "step": step,
            },
            "param_digest": param_digest,
            "ts": ts_wall,
        }

        chain_hash = compute_chain_hash(prev, payload)

        record = {"prev_hash": prev, "chain_hash": chain_hash, **payload}
        records.append(record)
        prev = chain_hash

    write_manifest(records, manifest_path)


def verify_manifest(manifest_path: Path, seed: int, digest_bytes: int, verify_mode: str) -> dict:
    t0 = time.perf_counter()
    expected_prev = GENESIS
    first_bad = None

    with open(manifest_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            rec = json.loads(line)

            if rec.get("prev_hash") != expected_prev:
                first_bad = i
                break

            payload = {
                "op_id": rec["op_id"],
                "meta": rec["meta"],
                "param_digest": rec["param_digest"],
                "ts": rec["ts"],
            }

            if verify_mode == "full":
                meta = rec["meta"]
                row = {
                    "userId": meta["userId"],
                    "movieId": meta["movieId"],
                    "rating": meta["rating"],
                    "timestamp": meta["ts_data"],
                }
                recomputed = compute_param_digest(meta["step"], row, seed, digest_bytes)
                if recomputed != rec["param_digest"]:
                    first_bad = i
                    break

            computed_chain = compute_chain_hash(expected_prev, payload)
            if computed_chain != rec.get("chain_hash"):
                first_bad = i
                break

            expected_prev = rec["chain_hash"]

    dt = time.perf_counter() - t0
    return {"detected": first_bad is not None, "first_bad_index": first_bad, "verify_time_sec": dt}


def tamper_delete(src: Path, dst: Path, seed: int) -> None:
    rng = random.Random(seed)
    lines = src.read_text(encoding="utf-8").splitlines(True)
    k = rng.randint(1, len(lines) - 2)
    del lines[k]
    dst.write_text("".join(lines), encoding="utf-8")


def tamper_reorder(src: Path, dst: Path, seed: int) -> None:
    rng = random.Random(seed)
    lines = src.read_text(encoding="utf-8").splitlines(True)
    k = rng.randint(1, len(lines) - 3)
    lines[k], lines[k + 1] = lines[k + 1], lines[k]
    dst.write_text("".join(lines), encoding="utf-8")


def tamper_digest_corrupt(src: Path, dst: Path, seed: int) -> None:
    rng = random.Random(seed)
    lines = src.read_text(encoding="utf-8").splitlines(True)
    k = rng.randint(1, len(lines) - 2)
    rec = json.loads(lines[k])
    d = rec["param_digest"]
    rec["param_digest"] = ("0" if d[0] != "0" else "1") + d[1:]
    lines[k] = json.dumps(rec, ensure_ascii=False) + "\n"
    dst.write_text("".join(lines), encoding="utf-8")


def run_e0a_integrity(manifest_path: Path, out_dir: Path, trials: int, seed: int, digest_bytes: int, verify_mode: str) -> None:
    ensure_dir(out_dir)
    results = []
    tamper_fns = [
        ("Record deletion", tamper_delete),
        ("Record reordering", tamper_reorder),
        ("Hash corruption", tamper_digest_corrupt),
    ]

    for name, fn in tamper_fns:
        detected = 0
        times = []
        for t in range(trials):
            tampered = out_dir / f"tampered_{name.replace(' ', '_').lower()}_{t}.jsonl"
            fn(manifest_path, tampered, seed=seed + 1000 + t)
            r = verify_manifest(tampered, seed=seed, digest_bytes=digest_bytes, verify_mode=verify_mode)
            if r["detected"]:
                detected += 1
            times.append(r["verify_time_sec"])
        results.append((name, detected / trials, float(np.mean(times))))

    print("\nE0-A Technical Integrity (Table-4-like)")
    print("-" * 72)
    print(f"{'Tamper Type':25s} | {'Detection Rate':14s} | {'Avg Verify Time (s)':18s}")
    print("-" * 72)
    for name, rate, avg_t in results:
        print(f"{name:25s} | {rate*100:12.1f}% | {avg_t:18.6f}")
    print("-" * 72)


def run_baseline(df: pd.DataFrame, steps: int, seed: int, work_bytes: int) -> float:
    n = len(df)
    t0 = time.perf_counter()
    for step in range(steps):
        row = df.iloc[step % n].to_dict()
        _ = deterministic_delta_bytes(step, row, seed, work_bytes)
    return time.perf_counter() - t0


def run_audited(df: pd.DataFrame, steps: int, seed: int, digest_bytes: int, manifest_path: Path) -> float:
    t0 = time.perf_counter()
    build_manifest(df, steps=steps, seed=seed, digest_bytes=digest_bytes, manifest_path=manifest_path)
    return time.perf_counter() - t0


def run_e0b_efficiency(df: pd.DataFrame, out_dir: Path, steps: int, runs: int, seed: int, digest_bytes: int, verify_mode: str) -> None:
    ensure_dir(out_dir)
    baseline_times = []
    audited_times = []
    verify_times = []
    raw_sizes = []
    gz_sizes = []

    for r in range(runs):
        run_seed = seed + r * 10_000
        manifest_path = out_dir / f"manifest_run{r}.jsonl"

        tb = run_baseline(df, steps=steps, seed=run_seed, work_bytes=digest_bytes)
        baseline_times.append(tb)

        ta = run_audited(df, steps=steps, seed=run_seed, digest_bytes=digest_bytes, manifest_path=manifest_path)
        audited_times.append(ta)

        raw_sizes.append(manifest_path.stat().st_size)
        gz_sizes.append(gzip_size_bytes(manifest_path))

        vr = verify_manifest(manifest_path, seed=run_seed, digest_bytes=digest_bytes, verify_mode=verify_mode)
        verify_times.append(vr["verify_time_sec"])

    baseline_mean = float(np.mean(baseline_times))
    audited_mean = float(np.mean(audited_times))
    overhead = audited_mean - baseline_mean
    per_step_ms = (overhead / steps) * 1000.0
    slowdown = (overhead / baseline_mean) * 100.0 if baseline_mean > 0 else float("nan")

    raw_mean = float(np.mean(raw_sizes))
    gz_mean = float(np.mean(gz_sizes))
    verify_mean = float(np.mean(verify_times))
    verify_per_1k = verify_mean / (steps / 1000.0)

    print("\nE0-B Audit Efficiency (Table-5-like)")
    print("-" * 72)
    print(f"Runs (avg):               {runs}")
    print(f"Steps:                    {steps}")
    print(f"Verify mode:              {verify_mode}")
    print(f"Baseline time (s):        {baseline_mean:.4f}")
    print(f"Audited time (s):         {audited_mean:.4f}")
    print(f"Overhead total (s):       {overhead:+.4f}")
    print(f"Overhead per step (ms):   {per_step_ms:.4f}")
    print(f"Slowdown (%):             {slowdown:.2f}")
    print(f"Log size raw (bytes):     {raw_mean:.1f}  (~{raw_mean/steps:.1f} B/record)")
    print(f"Log size gzip (bytes):    {gz_mean:.1f}   (~{gz_mean/steps:.1f} B/record)")
    print(f"Verify time (s):          {verify_mean:.6f}  (~{verify_per_1k:.6f} s/1k)")
    print("-" * 72)
    print("Note: your absolute timings will differ from the paper due to hardware & workload.")


def main():
    ap = argparse.ArgumentParser(description="AuditableLLM E0 from scratch (local)")
    ap.add_argument("--data_dir", type=str, default="data")
    ap.add_argument("--out_dir", type=str, default="outputs")
    ap.add_argument("--download_data", action="store_true")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--digest_bytes", type=int, default=256 * 1024)
    ap.add_argument("--verify_mode", choices=["chain_only", "full"], default="chain_only")
    args = ap.parse_args()

    base_dir = Path(__file__).resolve().parent
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    if not data_dir.is_absolute():
        data_dir = base_dir / data_dir
    if not out_dir.is_absolute():
        out_dir = base_dir / out_dir

    ensure_dir(out_dir)

    ratings_path = data_dir / "ml-latest-small" / "ratings.csv"
    if args.download_data or (not ratings_path.exists()):
        if not ratings_path.exists():
            print(f"[warn] ratings.csv not found at: {ratings_path.resolve()}")
            print("[warn] Downloading MovieLens latest-small...")
        ratings_path = download_movielens(data_dir)

    if not ratings_path.exists():
        print(f"[error] ratings.csv still not found at: {ratings_path.resolve()}")
        print(f"[error] CWD: {Path.cwd().resolve()}")
        sys.exit(1)

    print(f"[info] CWD:      {Path.cwd().resolve()}")
    print(f"[info] data_dir: {data_dir.resolve()}")
    print(f"[info] out_dir:  {out_dir.resolve()}")
    print(f"[info] ratings:  {ratings_path.resolve()}")

    df = load_ratings(ratings_path)

    canonical_manifest = out_dir / "manifest.jsonl"
    build_manifest(df, steps=args.steps, seed=args.seed, digest_bytes=args.digest_bytes, manifest_path=canonical_manifest)

    vr = verify_manifest(canonical_manifest, seed=args.seed, digest_bytes=args.digest_bytes, verify_mode=args.verify_mode)
    if vr["detected"]:
        print(f"[error] Canonical manifest verification failed at index {vr['first_bad_index']}")
        sys.exit(2)

    print(f"[ok] Canonical manifest verified. verify_time={vr['verify_time_sec']:.6f}s")

    e0a_dir = out_dir / "e0a_tamper"
    run_e0a_integrity(
        canonical_manifest,
        out_dir=e0a_dir,
        trials=args.trials,
        seed=args.seed,
        digest_bytes=args.digest_bytes,
        verify_mode=args.verify_mode,
    )

    e0b_dir = out_dir / "e0b_runs"
    run_e0b_efficiency(
        df,
        out_dir=e0b_dir,
        steps=args.steps,
        runs=args.runs,
        seed=args.seed,
        digest_bytes=args.digest_bytes,
        verify_mode=args.verify_mode,
    )


if __name__ == "__main__":
    main()
