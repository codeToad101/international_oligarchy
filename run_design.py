"""
run_design.py -- [C3] virtual experiment

OUTPUT
  <out>/runs/<run_id>.npz   one RunLog per run (see runlog.py); load with RunLog.load(path)
  <out>/manifest.csv        run_id, block, gamma, overlap_sign, rep, seed, config_hash, git_commit,
                            n_ticks, path, runtime_s, exit_frac, collapses  (+ windows in each run's meta)
USAGE
    python run_design.py --out out --dry-run
    python run_design.py --out out --workers 4        #block reps = BLOCK_REPS (main 1000, typeblind 100, civil13 100); --reps overrides ALL blocks
    python run_design.py --out pilot_out --reps 3 --blocks main          #quick smoke run
    python run_design.py --out out --set n_ticks=150                      #override any Params field
"""
from __future__ import annotations

import os as _os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    _os.environ.setdefault(_v, "1")

import argparse
import csv
import hashlib
import json
import os
import subprocess
import time
from dataclasses import asdict, replace
from multiprocessing import Pool
from typing import Dict, List

import numpy as np

from model_core import Params
from m0_model import M0World
from pilot import windows, EDGES

GAMMAS = (0.04, 0.08, 0.12, 0.16, 0.20)
OVERLAPS = (-1.0, 1.0)
REPS = 100
BLOCK_REPS = {"main": 1000, "typeblind": 100, "civil13": 100}
MANIFEST_FIELDS = ["edge", "run_id", "block", "gamma", "overlap_sign", "rep", "seed", "config_hash", "git_commit",
                   "n_ticks", "path", "runtime_s", "exit_frac", "collapses"]
BASE_SEED = 1000
BLOCKS = {"main": {}, "typeblind": dict(civil_cost_mult=1.0, ruling_home_mult=1.0),
          "civil13": dict(civil_cost_mult=1.3)}      #Disqualified OFAT arm: civil cost multiplier


def make_params(base: Params, block: str, gamma: float, overlap: float) -> Params:
    return replace(base, gamma=gamma, overlap_sign=overlap, **BLOCKS[block])


def config_hash(p: Params) -> str:
    return hashlib.sha1(json.dumps(asdict(p), sort_keys=True, default=str).encode()).hexdigest()[:12]


def git_commit() -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        sha = subprocess.check_output(["git", "-C", here, "rev-parse", "--short", "HEAD"],
                                      stderr=subprocess.DEVNULL).decode().strip()
        dirty = subprocess.check_output(["git", "-C", here, "status", "--porcelain"],
                                        stderr=subprocess.DEVNULL).decode().strip()
        return sha + ("+dirty" if dirty else "")
    except Exception:
        return "nogit"


def run_id(block: str, gamma: float, overlap: float, rep: int) -> str:
    return f"{block}_g{gamma:.2f}_s{'m' if overlap < 0 else 'p'}_r{rep:03d}"


def make_jobs(base: Params, out: str, blocks: List[str], reps: Dict[str, int], base_seed: int,
              gammas=GAMMAS, overlaps=OVERLAPS, independent: bool = False) -> List[dict]:
    commit = git_commit()
    jobs = []
    ci = 0
    for b in blocks:
        for g in gammas:
            for s in overlaps:
                ci += 1
                p = make_params(base, b, g, s)
                h = config_hash(p)
                for r in range(reps[b]):
                    rid = run_id(b, g, s, r)
                    jobs.append(dict(run_id=rid, block=b, gamma=g, overlap_sign=s, rep=r, seed=base_seed + r + (100000 * ci if independent else 0),
                                     params=p, config_hash=h, git_commit=commit,
                                     path=os.path.join(out, "runs", rid + ".npz")))
    return jobs


def run_one(job: dict) -> dict:
    t0 = time.time()
    p = job["params"]
    w = M0World(p, job["seed"])
    rl = w.run()
    (e0, e1), (o0, o1) = windows(p.n_ticks)
    meta = dict(edge=bool(job["gamma"] in EDGES), run_id=job["run_id"], block=job["block"], gamma=job["gamma"], overlap_sign=job["overlap_sign"],
                rep=job["rep"], seed=job["seed"], config_hash=job["config_hash"], git_commit=job["git_commit"],
                windows=dict(burn_in=e0, embed=[e0, e1], outcome=[o0, o1]), params=asdict(p))
    rl.save(job["path"], meta=meta)
    return dict(edge=int(job["gamma"] in EDGES), run_id=job["run_id"], block=job["block"], gamma=job["gamma"], overlap_sign=job["overlap_sign"],
                rep=job["rep"], seed=job["seed"], config_hash=job["config_hash"], git_commit=job["git_commit"],
                n_ticks=p.n_ticks, path=job["path"], runtime_s=round(time.time() - t0, 3),
                exit_frac=float(w.exited_array().mean()),
                collapses=int(sum(c.collapse_count for c in w.countries)))


def _parse_sets(items: List[str]) -> dict:
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        default = getattr(Params(), k)
        out[k] = type(default)(float(v)) if isinstance(default, (int, float)) and not isinstance(default, bool) \
            else (v.lower() in ("1", "true", "yes") if isinstance(default, bool) else v)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out")
    ap.add_argument("--reps", type=int, default=None, help="override reps for ALL blocks (default: BLOCK_REPS)")
    ap.add_argument("--reps-typeblind", type=int, default=None, help="override the typeblind block only")
    ap.add_argument("--blocks", default="main,typeblind", help="also available: civil13 (OFAT arm)")
    ap.add_argument("--gammas", default=",".join(str(g) for g in GAMMAS))
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--base-seed", type=int, default=BASE_SEED)
    ap.add_argument("--set", nargs="*", default=[], help="override Params fields, e.g. n_ticks=150")
    ap.add_argument("--resume", action="store_true", help="skip runs whose .npz already exists")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--independent-seeds", action="store_true", help="give every condition its own seed block (no shared seeds across gamma/sign/block)")
    a = ap.parse_args()

    base = replace(Params(), **_parse_sets(a.set))
    blocks = [b for b in a.blocks.split(",") if b]
    reps = {b: (a.reps if a.reps is not None else BLOCK_REPS[b]) for b in BLOCKS}
    if a.reps_typeblind is not None:
        reps["typeblind"] = a.reps_typeblind
    jobs = make_jobs(base, a.out, blocks, reps, a.base_seed, gammas=tuple(float(x) for x in a.gammas.split(',')), independent=a.independent_seeds)
    print(f"{len(jobs)} runs: " + ", ".join(f"{b}={sum(j['block'] == b for j in jobs)}" for b in blocks)
          + f"  | commit={jobs[0]['git_commit'] if jobs else 'n/a'}")
    if a.dry_run:
        return
    os.makedirs(os.path.join(a.out, "runs"), exist_ok=True)
    if a.resume:
        jobs = [j for j in jobs if not os.path.exists(j["path"])]
        print(f"resuming: {len(jobs)} runs remaining")
    t0 = time.time()
    mpath = os.path.join(a.out, "manifest.csv")
    need_header = (not os.path.exists(mpath)) or os.path.getsize(mpath) == 0
    if not need_header:
        with open(mpath, newline="") as f0:
            head = next(csv.reader(f0), [])
        if head != MANIFEST_FIELDS:
            raise SystemExit(f"{mpath} has a different header than this run_design.py writes; move it aside first")
    n_done = 0
    pool = Pool(a.workers) if a.workers > 1 else None
    try:
        with open(mpath, "a", newline="") as fh:
            wtr = csv.DictWriter(fh, fieldnames=MANIFEST_FIELDS)
            if need_header:
                wtr.writeheader()
                fh.flush()
            it = map(run_one, jobs) if pool is None else pool.imap_unordered(run_one, jobs, chunksize=4)
            for r in it:
                wtr.writerow(r)
                fh.flush()
                n_done += 1
                if n_done % 250 == 0:
                    print(f"  {n_done}/{len(jobs)}  {time.time() - t0:.0f}s")
    finally:
        if pool is not None:
            pool.terminate()
            pool.join()
    print(f"done: {n_done} runs in {time.time() - t0:.0f}s -> {a.out}")


if __name__ == "__main__":
    main()