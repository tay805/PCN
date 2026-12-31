"""
Single source of every number in the paper.

Reads the per-unit result JSONs written by the Colab run (results/<cohort>/<method>/fold<k>.json),
the processed cohort labels and config.json, and writes:
  numbers.tex      LaTeX macros used in the text (the text contains no hand-typed results)
  numbers.json     the same values, machine-readable (used by check_numbers.py)
  tables/*.tex     every results table in the paper
Usage: python make_numbers.py <run_dir> <paper_dir>
"""
import sys, os, json, glob
import numpy as np, pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

RUN, OUT = sys.argv[1], sys.argv[2]
os.makedirs(os.path.join(OUT, "tables"), exist_ok=True)
os.makedirs(os.path.join(OUT, "figures"), exist_ok=True)
C = json.load(open(os.path.join(RUN, "config.json")))
COH = C["cohorts"]

rows = []
for js in glob.glob(os.path.join(RUN, "results", "*", "*", "fold*.json")):
    parts = js.split(os.sep)
    coh, full = parts[-3], parts[-2]
    f = int(os.path.basename(js)[4:-5])
    r = json.load(open(js))
    prefix, base = (full.split("__", 1) if "__" in full else ("", full))
    kind = "lc" if prefix.startswith("lc") else "rep" if prefix.startswith("rep") else "main"
    t = {k: v for k, v in r["test"].items() if not isinstance(v, list)}
    rows.append(dict(cohort=coh, method=base, kind=kind,
                     frac=int(prefix[2:]) / 100 if kind == "lc" else 1.0,
                     rep=int(prefix[3:]) if kind == "rep" else 0, fold=f,
                     n_train=r.get("n_train"), n_pool=r.get("n_train_pooled"), **t))
D = pd.DataFrame(rows)
M = D[D.kind == "main"]
IX = ["cohort", "fold"]

N = {}
def put(name, value, fmt):
    N[name] = {"value": float(value) if not isinstance(value, str) else value, "text": fmt.format(value)}

coh_rows = []
for c in COH:
    lab = pd.read_parquet(os.path.join(RUN, "processed", c, "labels.parquet"))
    clin = pd.read_parquet(os.path.join(RUN, "processed", c, "clinical.parquet"))
    coh_rows.append(dict(cohort=c, n=len(lab), events=int(lab.event.sum()),
                         cens=100 * (1 - lab.event.mean()), med_time=float(lab.time.median()) / 365.25,
                         clin=", ".join(clin.columns)))
T1 = pd.DataFrame(coh_rows)
put("nPatients", T1.n.sum(), "{:,.0f}")
put("nEvents", T1.events.sum(), "{:,.0f}")
put("censMin", T1.cens.min(), "{:.0f}")
put("censMax", T1.cens.max(), "{:.0f}")
genes = pd.read_parquet(os.path.join(RUN, "processed", COH[0], "genes.parquet")).shape[1]
put("nGenes", genes, "{:,.0f}")
fold0 = json.load(open(os.path.join(RUN, "processed", COH[0], "folds.json")))
ntr = pd.Series({c: np.mean([len(f["train"]) for f in json.load(open(os.path.join(RUN, "processed", c, "folds.json")))])
                 for c in COH})
put("nTrainPerCohortMin", ntr.min(), "{:.0f}")
put("nTrainPerCohortMax", ntr.max(), "{:.0f}")
put("nTrainPooled", M[M.method == "pool_cox_en"].n_pool.mean(), "{:,.0f}")

with open(os.path.join(OUT, "tables", "tab_cohorts.tex"), "w") as fh:
    fh.write("\\begin{tabular}{lrrrrl}\n\\toprule\n")
    fh.write("Cohort & Patients & Events & Censored (\\%) & Median time (y) & Clinical variables\\\\\n\\midrule\n")
    for _, r in T1.iterrows():
        fh.write(f"{r.cohort} & {r.n:,} & {r.events} & {r.cens:.1f} & {r.med_time:.1f} & {r.clin.replace('male', 'sex')}\\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")

MAIN = f"{C['main_model']}_ens{C['n_seeds']}"
SPEC = [
    ("cox_clinical", "CoxPH (clinical)", "per cohort"), ("cox_en", "Cox-EN", "per cohort"),
    ("rsf", "RSF", "per cohort"), ("gbsa", "GB-Cox", "per cohort"),
    ("deepsurv", "DeepSurv", "per cohort"), ("deephit", "DeepHit", "per cohort"),
    ("pool_cox_clinical", "CoxPH (clinical)", "pooled"), ("pool_cox_en", "Cox-EN", "pooled"),
    ("pool_rsf", "RSF", "pooled"), ("pool_deepsurv", "DeepSurv", "pooled"),
    (MAIN, "PCN (ours)", "pooled"),
]
def fp(p):
    return "$<$0.001" if p < 0.001 else (f"{p:.3f}" if p < 0.01 else f"{p:.2f}")
def msd(x): return f"{np.nanmean(x):.3f}\\,$\\pm$\\,{np.nanstd(x, ddof=1):.3f}"
stats_main = {}
for m, _, _ in SPEC:
    g = M[M.method == m]
    assert len(g) == 25, (m, len(g))
    stats_main[m] = dict(c=g.c_harrell.mean(), u=g.c_uno.mean(), td=g.c_td_antolini.mean(), ibs=g.ibs.mean(),
                         one5=(g.onecal_5y_p > .05).sum(), one5n=g.onecal_5y_p.notna().sum(),
                         dcal=(g.dcal_p > .05).sum())
best = {k: (max if k in ("c", "u", "td") else min)(stats_main[m][k] for m, _, _ in SPEC) for k in ("c", "u", "td", "ibs")}
with open(os.path.join(OUT, "tables", "tab_main.tex"), "w") as fh:
    fh.write("\\begin{tabular}{llcccc}\n\\toprule\n")
    fh.write("Training & Model & $C_{\\mathrm{H}}$ & $C_{\\mathrm{U}}$ & IBS & 1-cal (5\\,y)\\\\\n\\midrule\n")
    prev = None
    for m, disp, st in SPEC:
        g = M[M.method == m]
        if prev is not None and st != prev:
            fh.write("\\midrule\n")
        cells = []
        for k, col in (("c", "c_harrell"), ("u", "c_uno"), ("ibs", "ibs")):
            s = f"{np.nanmean(g[col]):.3f}"
            if abs(stats_main[m][k] - best[k]) < 1e-12:
                s = "\\textbf{" + s + "}"
            cells.append(s)
        o = f"{stats_main[m]['one5']}/{stats_main[m]['one5n']}"
        if stats_main[m]['one5'] == max(v['one5'] for v in stats_main.values()):
            o = "\\textbf{" + o + "}"
        st_lab = st if st != prev else ""
        fh.write(f"{st_lab} & {disp} & {cells[0]} & {cells[1]} & {cells[2]} & {o}\\\\\n")
        prev = st
    fh.write("\\bottomrule\n\\end{tabular}\n")

s = stats_main
put("cOurs", s[MAIN]["c"], "{:.3f}"); put("ibsOurs", s[MAIN]["ibs"], "{:.3f}")
put("cPoolCoxEN", s["pool_cox_en"]["c"], "{:.3f}"); put("ibsPoolCoxEN", s["pool_cox_en"]["ibs"], "{:.3f}")
put("cCoxEN", s["cox_en"]["c"], "{:.3f}"); put("cRSF", s["rsf"]["c"], "{:.3f}"); put("cDeepSurv", s["deepsurv"]["c"], "{:.3f}")
put("cPoolRSF", s["pool_rsf"]["c"], "{:.3f}"); put("cPoolDeepSurv", s["pool_deepsurv"]["c"], "{:.3f}")
put("dcalPassMin", min(v["dcal"] for k, v in s.items() if k not in ("deephit", "gbsa")), "{:.0f}")
put("oneFivePoolCoxEN", s["pool_cox_en"]["one5"], "{:.0f}"); put("oneFiveOurs", s[MAIN]["one5"], "{:.0f}")

def paired(a, b, col, df=M):
    A = df[df.method == a].set_index(IX)[col]; B = df[df.method == b].set_index(IX)[col]
    d = (A - B).dropna(); return d
W = []
for m, disp, st in SPEC:
    if m == MAIN: continue
    for col in ("c_harrell", "ibs"):
        d = paired(MAIN, m, col)
        W.append(dict(m=m, col=col, mean=d.mean(), p=stats.wilcoxon(d).pvalue,
                      better=int((d > 0).sum() if col != "ibs" else (d < 0).sum()), n=len(d)))
W = pd.DataFrame(W)
for col in W.col.unique():
    k = W.col == col; W.loc[k, "pbh"] = multipletests(W.loc[k, "p"], method="fdr_bh")[1]
w = W.set_index(["m", "col"])
put("dCvsPoolCoxEN", w.loc[("pool_cox_en", "c_harrell"), "mean"], "{:.3f}")
put("pCvsPoolCoxEN", w.loc[("pool_cox_en", "c_harrell"), "pbh"], "{:.2f}")
put("foldsBetterPoolCoxEN", w.loc[("pool_cox_en", "c_harrell"), "better"], "{:.0f}")
percoh = [m for m, _, st in SPEC if st == "per cohort"]
put("pCvsPerCohortMax", w.loc[[(m, "c_harrell") for m in percoh], "pbh"].max(), "{:.3f}")
put("dCvsCoxEN", w.loc[("cox_en", "c_harrell"), "mean"], "{:.3f}")

base = set(C["rep_percohort"]) | set(C["rep_pooled"])
R = pd.concat([M[M.method.isin(base)], D[D.kind == "rep"]])
KEY = ["rep", "cohort", "fold"]
ratio = 1 / ((C["k_folds"] - 1) * (1 - C["val_frac"]))
def corrected_t(dvals):
    dvals = dvals[~np.isnan(dvals)]; n = len(dvals)
    t = dvals.mean() / np.sqrt((1 / n + ratio) * dvals.var(ddof=1))
    return 2 * stats.t.sf(abs(t), n - 1), n
def rpair(a, b, col, split_avg=False):
    j = R[R.method == a].set_index(KEY)[[col]].join(R[R.method == b].set_index(KEY)[[col]], lsuffix="_a", rsuffix="_b", how="inner")
    j["d"] = j[col + "_a"] - j[col + "_b"]
    per_rep = j.groupby(level="rep").d.mean()
    if split_avg:
        j = j.groupby(level=["rep", "fold"]).d.mean().to_frame()
    p, n = corrected_t(j.d.values)
    return j.d.mean(), p, n, per_rep
repC = R.groupby("method").c_harrell.mean(); repI = R.groupby("method").ibs.mean()
nrep = R.groupby("method").size()
assert (nrep == 125).all(), nrep
put("nRepeats", C["cv_repeats"] + 1, "{:.0f}"); put("nRepPairs", 125, "{:.0f}")

POOL = [("cox_en", "pool_cox_en", "Cox-EN"), ("rsf", "pool_rsf", "RSF"), ("deepsurv", "pool_deepsurv", "DeepSurv")]
with open(os.path.join(OUT, "tables", "tab_pool.tex"), "w") as fh:
    fh.write("\\begin{tabular}{lccccc}\n\\toprule\n")
    fh.write("Model & Per cohort & Pooled & $\\Delta C_{\\mathrm{H}}$ & $p$ (pre-spec.) & $p$ (sens.)\\\\\n\\midrule\n")
    for a, b, disp in POOL:
        dm, p, n, per = rpair(b, a, "c_harrell")
        _, p2, _, _ = rpair(b, a, "c_harrell", split_avg=True)
        fh.write(f"{disp} & {repC[a]:.3f} & {repC[b]:.3f} & {dm:+.3f} & {fp(p)} & {fp(p2)}\\\\\n")
        key = disp.replace("-", "")
        put(f"gain{key}", dm, "{:.3f}"); put(f"gainRepPos{key}", (per > 0).sum(), "{:.0f}")
        put(f"gainP{key}", p, "{:.2f}"); N[f"gainPsens{key}"] = {"value": float(p2), "text": fp(p2)}
        put(f"gainMin{key}", per.min(), "{:.3f}"); put(f"gainMax{key}", per.max(), "{:.3f}")
    fh.write("\\bottomrule\n\\end{tabular}\n")
for b, key in (("deepsurv", "DeepSurv"), ("rsf", "RSF")):
    dm, p, n, per = rpair("cox_en", b, "c_harrell"); _, p2, _, _ = rpair("cox_en", b, "c_harrell", True)
    put(f"gapCoxENvs{key}", dm, "{:.3f}"); put(f"gapRepPos{key}", (per > 0).sum(), "{:.0f}")
    put(f"gapP{key}", p, "{:.2f}"); put(f"gapPsens{key}", p2, "{:.3f}")
dm, p, n, per = rpair("pool_cox_en", "pool_deepsurv", "c_harrell")
put("gapPooledCoxENvsDeepSurv", dm, "{:.3f}"); put("gapPooledP", p, "{:.2f}")

OURS1 = C["main_model"]
with open(os.path.join(OUT, "tables", "tab_repcv.tex"), "w") as fh:
    fh.write("\\begin{tabular}{lccc}\n\\toprule\n")
    fh.write("Model & $C_{\\mathrm{H}}$ & $\\Delta C_{\\mathrm{H}}$ & $p$\\\\\n\\midrule\n")
    fh.write(f"PCN, single seed (ours) & {repC[OURS1]:.3f} & -- & --\\\\\n\\midrule\n")
    for m, disp in (("pool_cox_en", "Pooled Cox-EN"), ("pool_deepsurv", "Pooled DeepSurv"), ("pool_rsf", "Pooled RSF"),
                    ("cox_en", "Cox-EN"), ("cox_clinical", "CoxPH (clinical)"), ("rsf", "RSF"), ("deepsurv", "DeepSurv")):
        dm, p, n, per = rpair(OURS1, m, "c_harrell")
        j = R[R.method == OURS1].set_index(KEY).c_harrell - R[R.method == m].set_index(KEY).c_harrell
        fh.write(f"{disp} & {repC[m]:.3f} & {dm:+.3f} & {p:.2f}\\\\\n")
        if m == "pool_cox_en":
            put("repCOurs", repC[OURS1], "{:.3f}"); put("repCPoolCoxEN", repC[m], "{:.3f}")
            put("repDvsPoolCoxEN", dm, "{:.3f}"); put("repPvsPoolCoxEN", p, "{:.2f}")
            put("repBetterPoolCoxEN", (j > 0).sum(), "{:.0f}")
            put("repNegRepeats", (per < 0).sum(), "{:.0f}")
        if m == "cox_en":
            put("repDvsCoxEN", dm, "{:.3f}"); put("repPvsCoxEN", p, "{:.2f}")
    fh.write("\\bottomrule\n\\end{tabular}\n")
put("repIbsOurs", repI[OURS1], "{:.3f}"); put("repIbsPoolCoxEN", repI["pool_cox_en"], "{:.3f}")

ABL = [(C["main_model"], "PCN, single seed (full model)"),
       ("pan", "\\quad without cancer-specific linear term"),
       ("pan_off", "\\quad linear term replaced by fixed Cox-EN offset"),
       ("pan_off_cal", "\\quad offset + X-CAL and Brier losses"),
       (MAIN, "PCN, 5-seed ensemble")]
with open(os.path.join(OUT, "tables", "tab_ablation.tex"), "w") as fh:
    fh.write("\\begin{tabular}{lccc}\n\\toprule\n")
    fh.write("Variant & $C_{\\mathrm{H}}$ & IBS & $p$ vs.~full\\\\\n\\midrule\n")
    for m, disp in ABL:
        g = M[M.method == m]
        if m == C["main_model"]:
            pv = "--"
        else:
            d = paired(m, C["main_model"], "c_harrell"); pv = fp(stats.wilcoxon(d).pvalue)
        fh.write(f"{disp} & {g.c_harrell.mean():.3f} & {g.ibs.mean():.3f} & {pv}\\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")
put("cPanNoLin", M[M.method == "pan"].c_harrell.mean(), "{:.3f}")
put("cPanSingle", M[M.method == C["main_model"]].c_harrell.mean(), "{:.3f}")
put("cPanOff", M[M.method == "pan_off"].c_harrell.mean(), "{:.3f}")
put("pPanOff", stats.wilcoxon(paired("pan_off", C["main_model"], "c_harrell")).pvalue, "{:.3f}")

def gm(m): return M[M.method == m]
v1 = {m: gm(m) for m in ("calsurv_gate_x0_b0", "calsurv_gate_x50_b1", "calsurv_gate_x20_b1")}
put("vOneNllC", v1["calsurv_gate_x0_b0"].c_harrell.mean(), "{:.3f}")
put("vOneCalC", v1["calsurv_gate_x20_b1"].c_harrell.mean(), "{:.3f}")
put("vOneNllIbs", v1["calsurv_gate_x0_b0"].ibs.mean(), "{:.3f}")
put("vOneCalIbs", v1["calsurv_gate_x20_b1"].ibs.mean(), "{:.3f}")
put("vOneNllDcal", (v1["calsurv_gate_x0_b0"].dcal_p > .05).sum(), "{:.0f}")
put("vOneCalDcal", (v1["calsurv_gate_x20_b1"].dcal_p > .05).sum(), "{:.0f}")

L = D[D.kind == "lc"].copy()
pooled = set(C["lc_pooled"])
L["n_seen"] = np.where(L.method.isin(pooled), L.n_pool, L.n_train)
LA = L.groupby(["method", "frac"]).agg(C=("c_harrell", "mean"), se=("c_harrell", lambda x: x.std(ddof=1) / np.sqrt(len(x))),
                                       n=("n_seen", "mean"), units=("c_harrell", "size")).reset_index()
assert (LA.units == 25).all()
LA.to_csv(os.path.join(OUT, "tables", "learning_curve.csv"), index=False)
lc = LA.set_index(["method", "frac"])
for m, key in (("pool_cox_en", "PoolCoxEN"), ("pool_deepsurv", "PoolDeepSurv"), ("pool_rsf", "PoolRSF"),
               ("pan_anchor", "Ours"), ("cox_en", "CoxEN"), ("deepsurv", "DeepSurv"), ("rsf", "RSF")):
    put(f"lc{key}Low", lc.loc[(m, 0.25), "C"], "{:.3f}"); put(f"lc{key}High", lc.loc[(m, 1.0), "C"], "{:.3f}")
put("lcNLowPooled", lc.loc[("pool_cox_en", 0.25), "n"], "{:,.0f}")
put("lcNHighPooled", lc.loc[("pool_cox_en", 1.0), "n"], "{:,.0f}")
put("lcNHighPerCohort", lc.loc[("cox_en", 1.0), "n"], "{:,.0f}")
put("lcNLowPerCohort", lc.loc[("cox_en", 0.25), "n"], "{:,.0f}")

rng = np.random.default_rng(2026)
def _boot(x, B=10000):
    x = np.asarray(x); m = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    return x.mean(), *np.percentile(m, [2.5, 97.5])
def _s(v):
    return ("$-$" if v < 0 else "$+$") + f"{abs(v):.3f}"
PC = D[D.method.isin([OURS1, "pool_cox_en", "cox_en"]) & D.kind.isin(["main", "rep"])]
PC = PC.pivot_table(index=["cohort", "rep", "fold"], columns="method", values="c_harrell").reset_index()
with open(os.path.join(OUT, "tables", "tab_percohort.tex"), "w") as fh:
    fh.write("\\begin{tabular}{lcc}\n\\toprule\n")
    fh.write("Cohort & PCN $-$ pooled Cox-EN & PCN $-$ Cox-EN (per cohort)\\\\\n\\midrule\n")
    for coh, g in PC.groupby("cohort"):
        cells = []
        for comp in ("pool_cox_en", "cox_en"):
            mu, lo, hi = _boot(g[OURS1] - g[comp])
            cells.append(f"{_s(mu)} [{_s(lo)}, {_s(hi)}]")
        fh.write(f"{coh} & {cells[0]} & {cells[1]}\\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")

PKEYS = ["pCvsPoolCoxEN", "pCvsPerCohortMax", "gapPooledP", "repPvsPoolCoxEN", "repPvsCoxEN", "pPanOff"] + \
        [k for k in N if k.startswith(("gainP", "gapP")) and not k.startswith("gapPooled")]
for k in set(PKEYS):
    v = N[k]["value"]
    N[k]["text"] = "{<}0.001" if v < 0.001 else "{=}" + (f"{v:.3f}" if v < 0.01 else f"{v:.2f}")

with open(os.path.join(OUT, "numbers.tex"), "w") as fh:
    fh.write("% Generated by scripts/make_numbers.py from the run's result files. Do not edit by hand.\n")
    for k, v in N.items():
        fh.write(f"\\newcommand{{\\N{k}}}{{{v['text']}}}\n")
json.dump(N, open(os.path.join(OUT, "numbers.json"), "w"), indent=1)
print(f"{len(N)} numbers written")
for k, v in N.items():
    print(f"  {k:28s} {v['text']}")
