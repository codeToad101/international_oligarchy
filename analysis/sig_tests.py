"""sig_tests.py -- headline estimates with CIs, paired tests, and omitted-factor sensitivity (descriptive)."""
import argparse, math, os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import analysis_P as AP
EDGES = (0.04, 0.20); SIGNS = (-1.0, 1.0); PRIM = AP.PRIMARY_DVS
pval = lambda z: math.erfc(abs(z) / math.sqrt(2))

def paired(a, td):
    m = pd.read_csv(os.path.join(a.out, "manifest.csv")); m = m[(m.block == "main") & ~m.gamma.round(4).isin(EDGES)]
    m = m.assign(cpc=m.collapses / 5); rows = []
    for col in ("exit_frac", "cpc"):
        for g, d in m.groupby("gamma"):
            w = d.pivot(index="rep", columns="overlap_sign", values=col).dropna()
            x = w[1.0] - w[-1.0]; se = x.std(ddof=1) / np.sqrt(len(x))
            rows.append(dict(measure=col, gamma=g, collusion_minus_rivalry=x.mean(), lo=x.mean() - 1.96 * se, hi=x.mean() + 1.96 * se, p=pval(x.mean() / se), n_pairs=len(x)))
    T = pd.DataFrame(rows); T.to_csv(os.path.join(td, "paired_sign_tests.csv"), index=False)
    print("\nPAIRED TESTS (collusion - rivalry, same seed):\n", T.round(4).to_string(index=False))

def headline(a, td):
    p = os.path.join(td, "P_results.csv"); R = pd.read_csv(p); R = R[(R["pop"] == "A") & R.dv.isin(PRIM)]
    if "note" in R: R = R[R.note.isna()]
    rows = []
    for _, r in R.iterrows():
        for lab, v, se in (("pooled E-slope", r.pooled, r.pooled_se), ("civil E-slope", r.civil, r.civil_se), ("ruling E-slope", r.ruling, r.ruling_se), ("type level effect", r.type_effect, r.type_se)):
            rows.append(dict(block=r.block, dv=r.dv, sign=r.overlap_sign, quantity=lab, est=v, lo=v - 1.96 * se, hi=v + 1.96 * se, p=pval(v / se)))
        d = r["diff"]; se = r.get("diff_se", np.nan)
        rows.append(dict(block=r.block, dv=r.dv, sign=r.overlap_sign, quantity="slope diff (ruling-civil)", est=d, lo=r.ci90_lo, hi=r.ci90_hi, p=pval(d / se) if se == se else np.nan))
        rows.append(dict(block=r.block, dv=r.dv, sign=r.overlap_sign, quantity="E vs type CIs overlap?", est=float(not (r.pooled - 1.96 * r.pooled_se > r.type_effect + 1.96 * r.type_se or r.type_effect - 1.96 * r.type_se > r.pooled + 1.96 * r.pooled_se))))
    S = pd.read_csv(os.path.join(td, "S_terms.csv")); S = S[(S.group == "pooled") & (S.model == "M3") & ~S.term.isin(["t_z", "t2_z"])]
    for _, r in S.iterrows():
        rows.append(dict(block=r.block, dv="exit", sign=np.nan, quantity=f"OR {r.term}", est=r.OR, lo=r.OR_lo, hi=r.OR_hi))
    T = pd.DataFrame(rows); T.to_csv(os.path.join(td, "headline_estimates.csv"), index=False)
    print("\nwrote headline_estimates.csv (CI = 95% except slope-diff = 90% TOST CI; p from normal approx.)")

def arm(root, A_all=None):
    A = A_all if A_all is not None else pd.read_csv(os.path.join(root, "tables", "P_table.csv"))
    A = A[(A.in_primary == 1) & ~A.gamma.round(4).isin(EDGES)]
    if "block" in A: A = A[A.block == "main"]
    out = {}
    for s in SIGNS:
        for dv in PRIM:
            r = AP.analyze(A[A.overlap_sign == s], dv, "fe", "main", s, "A")
            if not isinstance(r.get("note"), str):
                out[(dv, s)] = (r["pooled"], 1.96 * r["pooled_se"], r["diff"], 1.96 * r["diff_se"])
    return out

def sens(a, td):
    base = pd.read_csv(os.path.join(td, "P_table.csv")); base = base[(base.block == "main") & (base.rep < a.reps) & base.gamma.round(2).isin([0.08, 0.12, 0.16])]
    B = arm(None, base); rows = []
    for name in a.sens:
        if not os.path.exists(os.path.join(name, "tables", "P_table.csv")): print("missing", name); continue
        X = arm(name)
        for k in B:
            if k in X:
                rows.append(dict(arm=name, dv=k[0], sign=k[1], base_slope=B[k][0], base_pm=B[k][1], arm_slope=X[k][0], arm_pm=X[k][1], base_diff=B[k][2], arm_diff=X[k][2], arm_diff_pm=X[k][3]))
    T = pd.DataFrame(rows); T.to_csv(os.path.join(td, "omitted_factor_sensitivity.csv"), index=False)
    print("\nOMITTED-FACTOR SENSITIVITY (slope +/- 95% CI; diff = ruling - civil):\n", T.round(3).to_string(index=False))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="out"); ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--sens", nargs="*", default=["sens_price", "sens_noseize"]); a = ap.parse_args()
    td = os.path.join(a.out, "tables"); paired(a, td); headline(a, td); sens(a, td)