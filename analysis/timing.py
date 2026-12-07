"""timing.py -- tick-based figures and numbers from the per-tick run logs (descriptive).
Writes <out>/figures/timing/*.png and <out>/tables/timing_summary.csv."""
import argparse, os, sys
from collections import defaultdict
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
TYPE = {0: "Civil", 1: "Ruling"}
COL = {0: "#2b6cb0", 1: "#dd6b20"}
K = np.arange(-10, 21)          #event-study window (ticks relative to a collapse)
NW = 3                          #sub-windows of the outcome window


def runs(a, blk):
    m = pd.read_csv(os.path.join(a.out, "manifest.csv"))
    m = m[(m.block == blk) & ~m.gamma.round(4).isin(EDGES) & (m.rep < a.reps)]
    for _, r in m.iterrows():
        p = r["path"] if os.path.exists(r["path"]) else os.path.join(a.out, "runs", os.path.basename(r["path"]))
        yield r, RunLog.load(p)


def slope(df, x, y):
    d = df[[x, y, "run"]].dropna()
    if len(d) < 50 or d[x].std() == 0:
        return np.nan, np.nan
    xs, ys = (d[x] - d[x].mean()) / d[x].std(), (d[y] - d[y].mean()) / d[y].std()
    b = (xs * ys).sum() / (xs ** 2).sum()
    g = (xs * (ys - b * xs)).groupby(d["run"]).sum()
    return b, 1.96 * np.sqrt((g ** 2).sum()) / (xs ** 2).sum()


def main_pass(a):
    Z = lambda: None
    coll, nrun = defaultdict(lambda: 0.0), defaultdict(int)
    ex, ar = defaultdict(lambda: 0.0), defaultdict(lambda: 0.0)
    shs, shn = defaultdict(lambda: 0.0), defaultdict(lambda: 0.0)
    ev = {k: np.zeros(len(K)) for k in ("ex_home", "ar_home", "ex_oth", "ar_oth")}
    exits, sub, win = [], [], None
    for r, rl in runs(a, "main"):
        g = round(float(r.gamma), 2)
        T = rl.T
        act, exn = rl.olig["active"], rl.olig["exited_now"]
        col = rl.country["collapse"]
        rul, home = rl.static["ruling"].astype(int), rl.static["home"]
        win = rl.meta["windows"]
        coll[g] = coll[g] + col.mean(axis=1) if g in coll else col.mean(axis=1).astype(float)
        nrun[g] += 1
        ex[g] = ex[g] + exn.sum(axis=1)
        ar[g] = ar[g] + act.sum(axis=1)
        #shares by tick
        for dv, (f, d) in {"cap": ("foreign_capture", "domestic_capture"), "hav": ("foreign_havoc", "domestic_havoc")}.items():
            fa, da = nz(rl.olig[f]), nz(rl.olig[d])
            den = fa + da
            ok = act & (den > 0)
            sh = np.where(ok, fa / np.where(den > 0, den, 1), 0.0)
            for t in (0, 1):
                m = (rul == t)[None, :]
                shs[(dv, g, t)] = shs[(dv, g, t)] + (sh * (ok & m)).sum(axis=1)
                shn[(dv, g, t)] = shn[(dv, g, t)] + (ok & m).sum(axis=1)
        #event study and lags
        for c in range(rl.C):
            hm = home == c
            for i in np.where(col[:, c])[0]:
                for n, k in enumerate(K):
                    j = i + k
                    if 0 <= j < T:
                        ev["ex_home"][n] += exn[j][hm].sum(); ev["ar_home"][n] += act[j][hm].sum()
                        ev["ex_oth"][n] += exn[j][~hm].sum(); ev["ar_oth"][n] += act[j][~hm].sum()
        for o in range(rl.O):
            i = np.where(exn[:, o])[0]
            if len(i):
                i = int(i[0]); prev = np.where(col[:i + 1, home[o]])[0]
                lag = (i - prev[-1]) if len(prev) else np.nan
                exits.append(dict(gamma=g, ruling=int(rul[o]), tick=i + 1, lag=lag))
        #sub-window slopes (uncontrolled, population = active at outcome-window start)
        (e0, e1), (o0, o1) = win["embed"], win["outcome"]
        Em = np.array([nz(rl.olig["E_foreign"][e0:e1, o])[act[e0:e1, o]].mean() if act[e0:e1, o].any() else np.nan for o in range(rl.O)])
        parts = np.array_split(np.arange(o0, o1), NW)
        for o in range(rl.O):
            if not act[o0, o]:
                continue
            row = dict(run=r.run_id, sign=r.overlap_sign, E=Em[o])
            for lab, idx in [("full", np.arange(o0, o1))] + [(f"part{n + 1}", p) for n, p in enumerate(parts)]:
                a_ = act[idx, o]
                for dv, (f, d) in {"cap": ("foreign_capture", "domestic_capture"), "hav": ("foreign_havoc", "domestic_havoc")}.items():
                    fa, da = nz(rl.olig[f][idx, o]), nz(rl.olig[d][idx, o]); den = fa + da; ok = a_ & (den > 0)
                    row[f"{dv}_{lab}"] = (fa[ok] / den[ok]).mean() if ok.any() else np.nan
            sub.append(row)
    return coll, nrun, ex, ar, shs, shn, ev, pd.DataFrame(exits), pd.DataFrame(sub), win


def survival_pass(a, blk):
    act_s, n_s = defaultdict(lambda: 0.0), defaultdict(lambda: 0.0)
    for r, rl in runs(a, blk):
        g = round(float(r.gamma), 2); rul = rl.static["ruling"].astype(int)
        for t in (0, 1):
            m = rul == t
            act_s[(g, t)] = act_s[(g, t)] + rl.olig["active"][:, m].sum(axis=1)
            n_s[(g, t)] += m.sum()
    return act_s, n_s


def shade(ax, win):
    ax.axvspan(*win["embed"], color="#38a169", alpha=.08, lw=0)
    ax.axvspan(*win["outcome"], color="grey", alpha=.10, lw=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out"); ap.add_argument("--reps", type=int, default=100)
    a = ap.parse_args()
    fd = os.path.join(a.out, "figures", "timing"); os.makedirs(fd, exist_ok=True)
    td = os.path.join(a.out, "tables"); os.makedirs(td, exist_ok=True)
    coll, nrun, ex, ar, shs, shn, ev, X, S, win = main_pass(a)
    G = sorted(nrun); rows = []
    t = np.arange(1, len(coll[G[0]]) + 1)

    #T1: collapses and exits by tick
    f, axes = plt.subplots(1, len(G), figsize=(5 * len(G), 4), sharex=True)
    for ax, g in zip(np.atleast_1d(axes), G):
        ax2 = ax.twinx()
        l1, = ax.plot(t, coll[g] / nrun[g], color="#2b6cb0", lw=1.6, label="Collapses per Country per Tick (Left Axis)")
        l2, = ax2.plot(t, 100 * ex[g] / np.maximum(ar[g], 1), color="#c53030", lw=1.6, ls="--", label="Exit Probability per Tick, % (Right Axis)")
        shade(ax, win); ax.set_title(f"Backlash Sensitivity {g:.2f}"); ax.set_xlabel("Tick")
        ax.set_ylabel("Collapses per Country per Tick"); ax2.set_ylabel("Exit Probability per Tick (%)"); ax2.grid(False)
    np.atleast_1d(axes)[0].legend(handles=[l1, l2], fontsize=7, loc="upper left")
    f.suptitle("Collapses and Exits by Tick (Main Block, Both Overlap Signs; Shaded: Embedding and Outcome Windows)", y=1.02)
    f.tight_layout(); f.savefig(os.path.join(fd, "T1_collapses_and_exits_by_tick.png"), dpi=150, bbox_inches="tight"); plt.close(f)

    #T2: event study
    f, ax = plt.subplots(figsize=(7.5, 4.5))
    base = ex_all = sum(ex.values()).sum() / sum(ar.values()).sum()
    for lab, c, ls in (("home", "#c53030", "-"), ("oth", "#718096", "--")):
        h = 100 * ev[f"ex_{lab}"] / np.maximum(ev[f"ar_{lab}"], 1)
        ax.plot(K, h, color=c, ls=ls, marker="o", ms=3, label="Oligarchs from the Collapsing Country" if lab == "home" else "Oligarchs from Other Countries")
        for k, v in zip(K, h):
            rows.append(dict(section="event_study_exit_pct", group=lab, key=int(k), value=v))
    ax.axhline(100 * base, color="k", ls=":", label="Overall Average Exit Probability"); ax.axvline(0, color="grey")
    ax.set_xlabel("Ticks Relative to a Collapse (0 = Collapse Tick)"); ax.set_ylabel("Exit Probability per Tick (%)")
    ax.set_title("Exits Compared to Collapses -- Event Study"); ax.legend(fontsize=8)
    f.tight_layout(); f.savefig(os.path.join(fd, "T2_exit_after_collapse_event_study.png"), dpi=150, bbox_inches="tight"); plt.close(f)

    #T3: capture and havoc share by tick
    f, axes = plt.subplots(2, len(G), figsize=(5 * len(G), 7), sharex=True, squeeze=False)
    for r_, (dv, nm) in enumerate((("cap", "Foreign Capture Share"), ("hav", "Foreign Havoc Share"))):
        for c_, g in enumerate(G):
            ax = axes[r_, c_]
            for ty in (0, 1):
                ax.plot(t, shs[(dv, g, ty)] / np.maximum(shn[(dv, g, ty)], 1), color=COL[ty], label=TYPE[ty])
            shade(ax, win); ax.set_title(f"{nm}: Backlash Sensitivity {g:.2f}"); ax.set_xlabel("Tick"); ax.set_ylabel(f"Mean {nm}")
            if r_ == 0 and c_ == 0:
                ax.legend()
    f.suptitle("Foreign Capture and Havoc Share by Tick and Type (Main Block; Shaded: Embedding and Outcome Windows)", y=1.0)
    f.tight_layout(); f.savefig(os.path.join(fd, "T3_capture_havoc_share_by_tick.png"), dpi=150, bbox_inches="tight"); plt.close(f)

    #T4: E-slope in sub-windows
    f, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharex=True)
    labs = ["full"] + [f"part{n + 1}" for n in range(NW)]
    nice = ["Full Outcome Window"] + [f"Outcome Part {n + 1} of {NW}" for n in range(NW)]
    for ax, s in zip(axes, (-1.0, 1.0)):
        d = S[S.sign == s]
        for k, (dv, col) in enumerate((("cap", "#2b6cb0"), ("hav", "#38a169"))):
            for n, lab in enumerate(labs):
                b, ci = slope(d, "E", f"{dv}_{lab}")
                ax.errorbar(b, n + (k - .5) * .25, xerr=ci, fmt="o", color=col, capsize=2, label=("Capture Share" if dv == "cap" else "Havoc Share") if n == 0 else None)
                rows.append(dict(section="subwindow_E_slope_uncontrolled", group=f"{dv}_sign{int(s)}", key=lab, value=b, ci95=ci))
        ax.set_yticks(range(len(labs))); ax.set_yticklabels(nice); ax.invert_yaxis(); ax.axvline(0, color="grey")
        ax.set_title("Rivalry (-1)" if s < 0 else "Collusion (+1)"); ax.set_xlabel("Standardized Embeddedness Slope (Uncontrolled, Run-Clustered 95% CI)")
    axes[0].legend(fontsize=8)
    f.suptitle("Embeddedness Slope Across the Outcome Window", y=1.0)
    f.tight_layout(); f.savefig(os.path.join(fd, "T4_E_slope_by_subwindow.png"), dpi=150, bbox_inches="tight"); plt.close(f)

    #T5: survival curves
    blocks = [b for b in ("main", "typeblind") if b == "main" or (pd.read_csv(os.path.join(a.out, "manifest.csv")).block == b).any()]
    f, axes = plt.subplots(len(blocks), len(G), figsize=(5 * len(G), 3.8 * len(blocks)), sharex=True, sharey=True, squeeze=False)
    for r_, blk in enumerate(blocks):
        A_, N_ = survival_pass(a, blk)
        for c_, g in enumerate(G):
            ax = axes[r_, c_]
            for ty in (0, 1):
                if (g, ty) in A_:
                    ax.plot(t, A_[(g, ty)] / N_[(g, ty)], color=COL[ty], label=TYPE[ty])
            ax.set_title(f"{'Main' if blk == 'main' else 'Type-Blind'}: Backlash Sensitivity {g:.2f}"); ax.set_xlabel("Tick"); ax.set_ylabel("Share Still Active")
            if r_ == 0 and c_ == 0:
                ax.legend()
    f.suptitle("Survival: Share of Oligarchs Still Active by Tick and Type", y=1.0)
    f.tight_layout(); f.savefig(os.path.join(fd, "T5_survival_by_type.png"), dpi=150, bbox_inches="tight"); plt.close(f)

    #nums for reference
    if len(X):
        for (g, ty), d in X.groupby(["gamma", "ruling"]):
            rows += [dict(section="exit_tick_median", group=f"gamma{g:.2f}_{TYPE[ty].lower()}", key="median", value=d.tick.median()),
                     dict(section="exit_before_tick50_share", group=f"gamma{g:.2f}_{TYPE[ty].lower()}", key="share", value=(d.tick < 50).mean()),
                     dict(section="lag_from_home_collapse_to_exit_median", group=f"gamma{g:.2f}_{TYPE[ty].lower()}", key="median_ticks", value=d.lag.median()),
                     dict(section="exit_within10_of_home_collapse_share", group=f"gamma{g:.2f}_{TYPE[ty].lower()}", key="share", value=(d.lag <= 10).mean())]
        rows += [dict(section="exit_tick_median", group="all", key="median", value=X.tick.median()),
                 dict(section="exit_before_tick50_share", group="all", key="share", value=(X.tick < 50).mean()),
                 dict(section="lag_from_home_collapse_to_exit_median", group="all", key="median_ticks", value=X.lag.median()),
                 dict(section="exit_within10_of_home_collapse_share", group="all", key="share", value=(X.lag <= 10).mean())]
    T = pd.DataFrame(rows); T.to_csv(os.path.join(td, "timing_summary.csv"), index=False)
    print(T[~T.section.isin(["event_study_exit_pct"])].round(3).to_string(index=False))
    print(f"\nfigures -> {fd}\ntable   -> {os.path.join(td, 'timing_summary.csv')}")


if __name__ == "__main__":
    main()