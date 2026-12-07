"""stylized_facts.py -- checks stylized facts 3, 4 and 1 from the per-tick run logs (descriptive)."""
import argparse, os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.dirname(HERE)):
    sys.path.insert(0, p)
from runlog import RunLog

EDGES = (0.04, 0.20)
nz = np.nan_to_num


def runs(a, blocks):
    m = pd.read_csv(os.path.join(a.out, "manifest.csv"))
    m = m[m.block.isin(blocks) & ~m.gamma.round(4).isin(EDGES) & (m.rep < a.reps)]
    for _, r in m.iterrows():
        p = r["path"] if os.path.exists(r["path"]) else os.path.join(a.out, "runs", os.path.basename(r["path"]))
        yield r, RunLog.load(p)


def fact3(a):
    print("\n=== FACT 3: after a home collapse, do ruling oligarchs lose more than civil? ===")
    print(f"loss = (seizure + home liquid hit) summed over {a.window} ticks from the collapse tick, / active capital before the collapse (floored at 5% of initial)")
    for blk in ("main", "typeblind"):
        rows = []
        for r, rl in runs(a, [blk]):
            act, ac = rl.olig["active"], nz(rl.olig["active_capital"])
            loss = nz(rl.olig["loss_seized"]) + nz(rl.olig["loss_home_hit"])
            rul, home, ia = rl.static["ruling"].astype(bool), rl.static["home"], nz(rl.static["initial_active"])
            col = rl.country["collapse"]
            for c in range(rl.C):
                for i in np.where(col[:, c])[0]:
                    prior = ac[i - 1] if i > 0 else ia
                    for o in np.where((home == c) & act[i])[0]:
                        d = max(prior[o], 0.05 * ia[o])
                        rows.append((r.run_id, rul[o], loss[i:i + a.window, o].sum() / d))
        if not rows:
            print(f"{blk}: no events found"); continue
        d = pd.DataFrame(rows, columns=["run", "ruling", "loss"])
        g = d.groupby("ruling").loss.agg(["mean", "median", "size"])
        per = d.groupby(["run", "ruling"]).loss.mean().unstack().dropna()
        diff = per[True] - per[False]
        ci = 1.96 * diff.std(ddof=1) / np.sqrt(len(diff))
        print(f"\n[{blk}] oligarch-events: civil n={g.loc[False,'size']}, ruling n={g.loc[True,'size']}")
        print(f"  mean loss fraction: civil {g.loc[False,'mean']:.3f}, ruling {g.loc[True,'mean']:.3f} | median: civil {g.loc[False,'median']:.3f}, ruling {g.loc[True,'median']:.3f}")
        print(f"  within-run difference (ruling - civil): {diff.mean():+.3f} +/- {ci:.3f} (95% CI, {len(diff)} runs with both types)")
    print("\nExpected: ruling > civil in main (seizure x1.5 at home); about equal in type-blind.")


def summ(name, x):
    x = np.asarray(x, float)
    ok = x[np.isfinite(x)]
    print(f"  {name:16s} n={len(ok):8d} mean {ok.mean():+.3f} sd {ok.std():.3f} min {ok.min():+.3f} max {ok.max():+.3f} "
          f"| share |x|<0.01: {np.mean(np.abs(ok) < .01):.3f} | share at bound (|x|>=0.999): {np.mean(np.abs(ok) >= .999):.4f} | NaN share {1 - len(ok) / len(x):.3f}")


def fact4(a):
    print("\n=== FACT 4: goodwill plausible and nonzero ===")
    print("Only G_mean (average over all pairs) and the S fields are logged; the full G matrix is not, so G symmetry and per-pair G cannot be checked here.")
    for blk in ("main",):
        for s in (-1.0, 1.0):
            buf = {k: [] for k in ("S_home", "S_foreign_mean", "S_foreign_pw")}
            G = []
            for r, rl in runs(a, [blk]):
                if r.overlap_sign != s:
                    continue
                act = rl.olig["active"]
                for k in buf:
                    buf[k].append(rl.olig[k][act])
                G.append(rl.world["G_mean"])
            print(f"\n[{blk}, overlap sign {s:+.0f}]  (oligarch-ticks while active)")
            for k in buf:
                summ(k, np.concatenate(buf[k]))
            summ("G_mean (world)", np.concatenate(G))
    print("\nPass if: all values inside [-1, 1], few exactly at the bounds, most values not near 0, S_home above S_foreign.")


def fact1(a):
    print("\n=== FACT 1: backlash builds gradually and resets in discrete episodes ===")
    ratios, reset_err, steady_err, builds, ncoll, ncountries = [], 0.0, 0.0, [], 0, 0
    best = None
    for r, rl in runs(a, ["main"]):
        col, Bp, Bq = rl.country["collapse"], nz(rl.country["B_pre"]), nz(rl.country["B_post"])
        th = rl.country_static["threshold"]
        if col.any():
            reset_err = max(reset_err, float(np.abs(Bq[col]).max()))
        steady_err = max(steady_err, float(np.abs(Bq[~col] - Bp[~col]).max()))
        ncountries += rl.C
        for c in range(rl.C):
            for i in np.where(col[:, c])[0]:
                ncoll += 1
                ratios.append(Bp[i, c] / th[c])
                if i + 5 < rl.T and not col[i + 1:i + 6, c].any():
                    builds.append(Bq[i + 5, c] > Bq[i, c])
        if abs(r.gamma - 0.12) < 1e-6 and r.overlap_sign == -1 and best is None and int(col.sum()) >= 8:
            best = (r.run_id, rl)
    print(f"collapse events: {ncoll} across {ncountries} country-runs ({ncoll / ncountries:.2f} per country-run)")
    print(f"max |B after collapse| on collapse ticks: {reset_err:.2e}   (0 = reset is complete)")
    print(f"max |B_post - B_pre| on non-collapse ticks: {steady_err:.2e}   (0 = only collapses cause a jump)")
    if ratios:
        print(f"backlash / collapse threshold just before collapse: mean {np.mean(ratios):.2f}, median {np.median(ratios):.2f}")
    if builds:
        print(f"share of resets where backlash is higher again 5 ticks later (no further collapse): {np.mean(builds):.3f} (n={len(builds)})")
    if best is None:
        print("No run with >= 8 collapses at gamma 0.12 / rivalry found; skipping the example figure."); return
    rid, rl = best
    th = rl.country_static["threshold"]
    f, axes = plt.subplots(rl.C, 1, figsize=(9, 1.6 * rl.C + 1), sharex=True)
    t = np.arange(1, rl.T + 1)
    for c, ax in enumerate(axes):
        ax.plot(t, nz(rl.country["B_pre"][:, c]), color="#2b6cb0", lw=1.4, label="Backlash (Before Collapse Check)")
        ax.axhline(th[c], color="grey", ls="--", lw=1, label="Collapse Threshold")
        k = rl.country["collapse"][:, c]
        ax.plot(t[k], nz(rl.country["B_pre"][k, c]), "rx", ms=7, label="Collapse (Reset to 0)")
        ax.set_ylabel(f"Country {c + 1}")
    axes[0].legend(fontsize=7, ncol=3, loc="upper left")
    axes[0].set_title("Backlash Builds Gradually and Resets at Collapse: Example Run (Gamma 0.12, Rivalry)")
    axes[-1].set_xlabel("Tick")
    f.tight_layout()
    os.makedirs(os.path.join(a.out, "figures"), exist_ok=True)
    path = os.path.join(a.out, "figures", "stylized_fact1_backlash_example.png")
    f.savefig(path, dpi=150, bbox_inches="tight")
    print(f"example figure ({rid}) -> {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out")
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--window", type=int, default=10)
    a = ap.parse_args()
    fact3(a)
    fact4(a)
    fact1(a)