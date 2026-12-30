"""Paper figures from the run's result files. Usage: python make_figures.py <run_dir> <paper_dir>"""
import sys, os, json, glob
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUN, OUT = sys.argv[1], sys.argv[2]
os.makedirs(os.path.join(OUT, "tables"), exist_ok=True)
os.makedirs(os.path.join(OUT, "figures"), exist_ok=True)
C = json.load(open(os.path.join(RUN, "config.json")))
rows = []
for js in glob.glob(os.path.join(RUN, "results", "*", "*", "fold*.json")):
    p = js.split(os.sep); coh, full = p[-3], p[-2]
    r = json.load(open(js))
    prefix, base = (full.split("__", 1) if "__" in full else ("", full))
    kind = "lc" if prefix.startswith("lc") else "rep" if prefix.startswith("rep") else "main"
    rows.append(dict(cohort=coh, method=base, kind=kind, frac=int(prefix[2:]) / 100 if kind == "lc" else 1.0,
                     fold=int(os.path.basename(js)[4:-5]), n_train=r.get("n_train"), n_pool=r.get("n_train_pooled"),
                     c=r["test"]["c_harrell"], ibs=r["test"]["ibs"]))
D = pd.DataFrame(rows)
M = D[D.kind == "main"]

plt.rcParams.update({"font.size": 9, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5, "pdf.fonttype": 42})
BLUE, ORANGE, AQUA, INK, GREY = "#257de0", "#f47230", "#00b894", "#333333", "#8a8a8a"
MARK = dict(zip(C["cohorts"], ["o", "s", "^", "D", "v"]))
MAIN = f"{C['main_model']}_ens{C['n_seeds']}"

def boot(x, n=4000, seed=0):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    b = np.random.default_rng(seed).choice(x, (n, len(x))).mean(1)
    return x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)

groups = [("Trained per cohort", [("cox_clinical", "CoxPH (clinical)"), ("cox_en", "Cox-EN"), ("rsf", "RSF"), ("deepsurv", "DeepSurv")]),
          ("Trained on pooled cohorts", [("pool_cox_clinical", "CoxPH (clinical)"), ("pool_cox_en", "Cox-EN"), ("pool_rsf", "RSF"),
                                         ("pool_deepsurv", "DeepSurv"), (MAIN, "PCN (ours)")])]
ypos, headers, y = [], [], 0
for title, ms in groups:
    headers.append((title, y)); y += 1
    for m, lab in ms:
        ypos.append((m, lab, y)); y += 1
    y += 0.3
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.65), sharey=True)
for ax, (col, title) in zip(axes, [("c", "Harrell's C-index (higher is better)"), ("ibs", "Integrated Brier score (lower is better)")]):
    for m, lab, yy in ypos:
        g = M[M.method == m]
        mu, lo, hi = boot(g[col])
        colr = BLUE if m == MAIN else INK
        ax.plot([lo, hi], [yy, yy], color=colr, lw=1.8, solid_capstyle="round", zorder=2)
        ax.plot(mu, yy, "o", color=colr, ms=5, mec="white", mew=0.8, zorder=3)
        for coh, gc in g.groupby("cohort"):
            ax.plot(gc[col].mean(), yy - 0.3, MARK[coh], color=GREY, ms=3.0, alpha=0.85, zorder=1)
    ax.axvline(M[M.method == "pool_cox_en"][col].mean(), color=GREY, ls="--", lw=0.7, zorder=0)
    ax.axhline(headers[1][1] - 0.65, color="#cccccc", lw=0.7)
    ax.set_title(title, fontsize=9, loc="left"); ax.grid(axis="y", visible=False)
    ax.set_ylim(y - 0.1, -0.7)
axes[0].set_yticks([p[2] for p in ypos]); axes[0].set_yticklabels([p[1] for p in ypos]); axes[0].tick_params(axis="y", length=0)
for lab in axes[0].get_yticklabels():
    if "ours" in lab.get_text():
        lab.set_color(BLUE); lab.set_fontweight("bold")
for title, hy in headers:
    axes[0].text(-0.02, hy, title, transform=axes[0].get_yaxis_transform(), ha="right", va="center", fontweight="bold", color=INK)
h = [plt.Line2D([], [], ls="", marker=MARK[c], color=GREY, ms=3.5, label=c) for c in C["cohorts"]]
fig.legend(handles=h, loc="lower center", ncol=5, frameon=False, fontsize=8.5, bbox_to_anchor=(0.62, -0.01))
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(os.path.join(OUT, "figures", "fig_forest.pdf"), bbox_inches="tight")
plt.close(fig)

L = D[D.kind == "lc"].copy()
pooled = set(C["lc_pooled"])
L["setting"] = np.where(L.method.isin(pooled), "pooled", "per-cohort")
L["n_seen"] = np.where(L.setting == "pooled", L.n_pool, L.n_train)
A = L.groupby(["method", "setting", "frac"]).agg(C=("c", "mean"), se=("c", lambda s: s.std(ddof=1) / np.sqrt(len(s))),
                                                n=("n_seen", "mean")).reset_index()
FAM = {"cox_en": ("Cox-EN", INK), "pool_cox_en": ("Cox-EN", INK), "rsf": ("RSF", ORANGE), "pool_rsf": ("RSF", ORANGE),
       "deepsurv": ("DeepSurv", AQUA), "pool_deepsurv": ("DeepSurv", AQUA), "pan_anchor": ("PCN", BLUE)}
fig, ax = plt.subplots(figsize=(3.5, 2.75))
ends = []
for (m, st), g in A.groupby(["method", "setting"]):
    g = g.sort_values("n"); lab, col = FAM[m]
    ax.errorbar(g.n, g.C, yerr=g.se, color=col, lw=1.6 if st == "pooled" else 1.0, ls="-" if st == "pooled" else "--",
                marker="o", ms=3, mec="white", mew=0.6, elinewidth=0.6, capsize=0)
    i = 0 if st == "per-cohort" else -1
    ends.append([st, g.n.iloc[i], g.C.iloc[i], lab])
ax.set_xscale("log")
lo, hi = ax.get_ylim(); gap = 0.075 * (hi - lo)
for st in ("per-cohort", "pooled"):
    grp = sorted([e + [e[2]] for e in ends if e[0] == st], key=lambda e: e[2])
    for i in range(1, len(grp)):
        grp[i][2] = max(grp[i][2], grp[i - 1][2] + gap)
    shift = np.mean([e[4] for e in grp]) - np.mean([e[2] for e in grp])
    left = st == "per-cohort"
    for _, x, yl, lab, yt in grp:
        ax.annotate(lab, xy=(x, yt), xytext=(x / 1.25 if left else x * 1.25, yl + shift), textcoords="data", fontsize=8.5,
                    color=INK, va="center", ha="right" if left else "left",
                    arrowprops=dict(arrowstyle="-", color="#9a9a9a", lw=0.5, shrinkA=0, shrinkB=2))
ticks = [100, 200, 500, 1000, 2000]
ax.set_xticks(ticks); ax.set_xticklabels(["100", "200", "500", "1k", "2k"]); ax.minorticks_off()
ax.legend(handles=[plt.Line2D([], [], color=INK, lw=1.0, ls="--", label="trained per cohort"), plt.Line2D([], [], color=INK, lw=1.6, ls="-", label="trained pooled")], loc="lower right", frameon=False, fontsize=8.5, handlelength=2.2)
ax.set_xlim(A.n.min() / 5.2, A.n.max() * 3.0)
ax.set_xlabel("Training patients (log scale)")
ax.set_ylabel("Mean test C-index (Harrell)")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "figures", "fig_learning_curve.pdf"), bbox_inches="tight")
print("figures written")
