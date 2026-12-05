"""
calsurv_lib.py — CalSurv: calibration-aware, uncertainty-gated multimodal survival model
(clinical + Hallmark-pathway tokens), baselines, metrics, and resumable I/O helpers.

Design rules for resumability
  * every artefact is written atomically (tmp file + os.replace), so a disconnect never
    leaves a half-written file that looks finished;
  * every unit of work (cohort x method x fold) has its own result file; if it exists and
    loads, the unit is skipped;
  * long trainings checkpoint model + optimiser + early-stopping state + RNG state, and
    resume from the last checkpoint;
  * fold splits are generated once and frozen to disk, so re-runs use identical splits.
"""
import os, io, re, json, gzip, math, time, random, shutil, logging, urllib.request
import numpy as np
import pandas as pd

LIB_VERSION = "1.0"

DEFAULT_CONFIG = {
    "cohorts": ["BLCA", "BRCA", "HNSC", "KIRC", "LUAD"],
    "endpoint": "OS",
    "k_folds": 5,
    "seed": 2026,
    "val_frac": 0.15,
    "baselines": ["cox_clinical", "cox_en", "rsf", "gbsa", "deepsurv", "deephit"],
    "grid": {"fusion": ["gate", "concat"], "lam_xcal": [0, 5, 20, 50], "lam_brier": [0, 1]},
    "calsurv_cfg": {"beta_kl": 1e-3, "n_bins": 20, "d": 32, "hidden": 64, "dropout": 0.2, "lr": 1e-3,
                    "wd": 1e-4, "batch": 256, "max_epochs": 300, "patience": 30, "ckpt_every": 5,
                    "warmup": 20, "ramp": 20},
    "deep_cfg": {"n_bins": 20, "hidden": 64, "dropout": 0.2, "lr": 1e-3, "wd": 1e-4, "batch": 256,
                 "max_epochs": 300, "patience": 30, "ckpt_every": 5},
    "select_c_tol": 0.02,
    "lib_version": LIB_VERSION,
}

def method_name(fusion, lx, lb):
    return f"calsurv_{fusion}_x{lx:g}_b{lb:g}"

def grid_configs(C):
    out = []
    for fu in C["grid"]["fusion"]:
        for lx in C["grid"]["lam_xcal"]:
            for lb in C["grid"]["lam_brier"]:
                out.append((fu, float(lx), float(lb)))
    return out

def ensure_dir(p):
    os.makedirs(p, exist_ok=True)
    return p

def _tmp(path):
    return f"{path}.tmp-{os.getpid()}-{random.randint(0, 1_000_000)}"

def atomic_write_bytes(path, data: bytes):
    ensure_dir(os.path.dirname(path) or ".")
    tmp = _tmp(path)
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)

def atomic_json(path, obj):
    atomic_write_bytes(path, json.dumps(obj, indent=2, default=_json_default).encode())

def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)

def load_json(path, default=None):
    """Return parsed JSON, or `default` if the file is missing or corrupt (corrupt files are removed)."""
    if not os.path.exists(path):
        return default
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        os.remove(path)
        return default

def atomic_npz(path, **arrays):
    ensure_dir(os.path.dirname(path) or ".")
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    atomic_write_bytes(path, buf.getvalue())

def load_npz(path):
    if not os.path.exists(path):
        return None
    try:
        with np.load(path, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
    except Exception:
        os.remove(path)
        return None

def atomic_parquet(df, path):
    ensure_dir(os.path.dirname(path) or ".")
    tmp = _tmp(path)
    df.to_parquet(tmp)
    os.replace(tmp, path)

def load_parquet(path):
    if not os.path.exists(path):
        return None
    try:
        return pd.read_parquet(path)
    except Exception:
        os.remove(path)
        return None

def atomic_torch_save(obj, path):
    import torch
    ensure_dir(os.path.dirname(path) or ".")
    tmp = _tmp(path)
    torch.save(obj, tmp)
    os.replace(tmp, path)

def torch_load_or_none(path):
    import torch
    if not os.path.exists(path):
        return None
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except Exception:
        os.remove(path)
        return None

def get_logger(log_path):
    ensure_dir(os.path.dirname(log_path))
    lg = logging.getLogger("calsurv")
    lg.setLevel(logging.INFO)
    for h in list(lg.handlers):
        lg.removeHandler(h)
    fmt = logging.Formatter("%(asctime)s  %(message)s", "%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(log_path)
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    lg.addHandler(fh)
    lg.addHandler(sh)
    return lg

def download(urls, dest, min_bytes=1000, validate=None, log=print, retries=3):
    """Download the first URL that works to `dest` (atomic). Skips if `dest` exists and validates."""
    if isinstance(urls, str):
        urls = [urls]

    def ok(p):
        if not os.path.exists(p) or os.path.getsize(p) < min_bytes:
            return False
        if validate is not None:
            try:
                validate(p)
            except Exception:
                return False
        return True

    if ok(dest):
        log(f"[skip] {os.path.basename(dest)} already present")
        return dest
    ensure_dir(os.path.dirname(dest))
    last_err = None
    for url in urls:
        for attempt in range(retries):
            part = dest + ".part"
            try:
                log(f"[get ] {url}  (attempt {attempt + 1})")
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=120) as r, open(part, "wb") as f:
                    shutil.copyfileobj(r, f, length=1 << 20)
                if os.path.getsize(part) < min_bytes:
                    raise IOError("file too small")
                if validate is not None:
                    validate(part)
                os.replace(part, dest)
                log(f"[ok  ] {os.path.basename(dest)}  {os.path.getsize(dest) / 1e6:.1f} MB")
                return dest
            except Exception as e:
                last_err = e
                if os.path.exists(part):
                    os.remove(part)
                time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"All downloads failed for {dest}: {last_err}. "
                       f"Download manually and place the file at exactly this path.")

def gzip_validate(p):
    with gzip.open(p, "rb") as f:
        while f.read(1 << 22):
            pass

CDR_URLS = [
    "https://tcga-pancan-atlas-hub.s3.us-east-1.amazonaws.com/download/Survival_SupplementalTable_S1_20171025_xena_sp",
    "https://pancanatlas.xenahubs.net/download/Survival_SupplementalTable_S1_20171025_xena_sp",
]

def expr_urls(cohort):
    return [
        f"https://tcga-xena-hub.s3.us-east-1.amazonaws.com/download/TCGA.{cohort}.sampleMap%2FHiSeqV2.gz",
        f"https://tcga.xenahubs.net/download/TCGA.{cohort}.sampleMap/HiSeqV2.gz",
    ]

HALLMARK_URLS = [
    "https://data.broadinstitute.org/gsea-msigdb/msigdb/release/2023.2.Hs/h.all.v2023.2.Hs.symbols.gmt",
    "https://data.broadinstitute.org/gsea-msigdb/msigdb/release/2024.1.Hs/h.all.v2024.1.Hs.symbols.gmt",
]

NA_STRINGS = ["[Not Available]", "[Not Applicable]", "[Unknown]", "[Discrepancy]", "[Not Evaluated]",
              "[Completed]", "NA", "", "#N/A", "Unknown", "unknown"]

def load_gmt(path):
    sets = {}
    with open(path) as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) > 2:
                sets[parts[0]] = [g for g in parts[2:] if g]
    return sets

def hallmark_from_gseapy():
    import gseapy
    lib = gseapy.get_library("MSigDB_Hallmark_2020", organism="Human")
    return {("HALLMARK_" + k.upper().replace(" ", "_").replace("-", "_")): v for k, v in lib.items()}

def parse_stage(s):
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return np.nan
    s = str(s).upper().replace("STAGE", "").strip()
    m = re.match(r"^(IV|III|II|I)", s)
    if not m:
        return np.nan
    return {"I": 1, "II": 2, "III": 3, "IV": 4}[m.group(1)]

def parse_grade(s):
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return np.nan
    s = str(s).upper()
    m = re.search(r"G([1-4])", s)
    if m:
        return float(m.group(1))
    if "HIGH" in s:
        return 3.0
    if "LOW" in s:
        return 1.0
    return np.nan

CDR_REQUIRED = ["_PATIENT", "cancer type abbreviation", "age_at_initial_pathologic_diagnosis", "gender",
                "ajcc_pathologic_tumor_stage", "OS", "OS.time"]
CDR_OPTIONAL = ["clinical_stage", "histological_grade", "DSS", "DSS.time", "PFI", "PFI.time"]

def check_cdr(df):
    missing = [c for c in CDR_REQUIRED if c not in df.columns]
    if missing:
        raise KeyError(f"CDR file is missing columns {missing}. Columns found: {list(df.columns)}")
    opt = [c for c in CDR_OPTIONAL if c not in df.columns]
    if opt:
        print("Note: optional CDR columns absent (handled):", opt)
    return True

def load_cdr(path):
    df = pd.read_csv(path, sep="\t", na_values=NA_STRINGS, low_memory=False)
    return df

def load_expr(path, keep_genes=None):
    df = pd.read_csv(path, sep="\t", index_col=0, compression="infer")
    df.index = df.index.astype(str)
    if keep_genes is not None:
        df = df.loc[df.index.intersection(keep_genes)]
    df = df[~df.index.duplicated()]
    return df

def build_cohort(cohort, cdr, expr, hallmark, endpoint="OS", min_genes=5):
    """Patient-level table: clinical features, Hallmark genes (log2 RSEM+1), time, event."""
    c = cdr[cdr["cancer type abbreviation"] == cohort].copy()
    c = c.drop_duplicates("_PATIENT").set_index("_PATIENT")
    c["time"] = pd.to_numeric(c[f"{endpoint}.time"], errors="coerce")
    c["event"] = pd.to_numeric(c[endpoint], errors="coerce")
    c = c[(c["time"] > 0) & c["event"].isin([0, 1])]

    samples = [s for s in expr.columns if len(s) >= 15 and s[13:15] == "01"]
    pat2s = {}
    for s in sorted(samples):
        pat2s.setdefault(s[:12], s)
    pats = [p for p in c.index if p in pat2s]
    c = c.loc[pats]
    X = expr[[pat2s[p] for p in pats]].T
    X.index = pats

    clin = pd.DataFrame(index=pats)
    clin["age"] = pd.to_numeric(c["age_at_initial_pathologic_diagnosis"], errors="coerce")
    clin["male"] = (c["gender"].astype(str).str.upper() == "MALE").astype(float)
    clin.loc[c["gender"].isna().values, "male"] = np.nan
    stage = c["ajcc_pathologic_tumor_stage"].map(parse_stage)
    if "clinical_stage" in c.columns:
        stage = stage.fillna(c["clinical_stage"].map(parse_stage))
    clin["stage"] = stage
    clin["grade"] = c["histological_grade"].map(parse_grade) if "histological_grade" in c.columns else np.nan
    keep = [col for col in clin.columns if clin[col].notna().sum() > 0 and clin[col].nunique(dropna=True) > 1]
    clin = clin[keep]

    genes = set(X.columns)
    pw = {k: [g for g in v if g in genes] for k, v in hallmark.items()}
    pw = {k: v for k, v in sorted(pw.items()) if len(v) >= min_genes}
    used = sorted(set(g for v in pw.values() for g in v))
    X = X[used].astype("float32")
    labels = pd.DataFrame({"time": c["time"].astype(float), "event": c["event"].astype(int)}, index=pats)
    return clin, X, labels, pw

def make_folds(event, k=5, seed=2026, val_frac=0.15):
    """Stratified (by event) outer K folds; within each training part a stratified validation split."""
    from sklearn.model_selection import StratifiedKFold, train_test_split
    n = len(event)
    idx = np.arange(n)
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    folds = []
    for f, (tr, te) in enumerate(skf.split(idx, event)):
        tr_in, va = train_test_split(tr, test_size=val_frac, stratify=event[tr], random_state=seed + f)
        folds.append({"train": sorted(map(int, tr_in)), "val": sorted(map(int, va)), "test": sorted(map(int, te))})
    return folds

def load_processed(proj, cohort):
    d = os.path.join(proj, "processed", cohort)
    clin = load_parquet(os.path.join(d, "clinical.parquet"))
    genes = load_parquet(os.path.join(d, "genes.parquet"))
    labels = load_parquet(os.path.join(d, "labels.parquet"))
    pw = load_json(os.path.join(d, "pathways.json"))
    folds = load_json(os.path.join(d, "folds.json"))
    if any(x is None for x in (clin, genes, labels, pw, folds)):
        raise FileNotFoundError(f"Processed data for {cohort} incomplete — run the Data notebook first.")
    return clin, genes, labels, pw, folds

def _safe_sd(sd, floor=1e-3):
    """A feature that is constant in the training split (e.g. a missing-flag that is all 0) would get
    sd ~ 0 and explode to ~1e6 for val/test patients where it varies. Use sd = 1 for such features."""
    sd = np.asarray(sd, float)
    return np.where(sd < floor, 1.0, sd)

class FoldFeatures:
    def __init__(self, clin, genes, pathways, train_idx):
        self.clin_cols = list(clin.columns)
        tr_c = clin.iloc[train_idx]
        self.med = tr_c.median()
        self.flag_cols = [c for c in self.clin_cols if clin[c].isna().any()]
        Ct = self._clin_raw(tr_c)
        self.c_mu, self.c_sd = Ct.mean(0), _safe_sd(Ct.std(0))
        g_tr = genes.iloc[train_idx].values
        self.g_mu, self.g_sd = g_tr.mean(0), _safe_sd(g_tr.std(0))
        col = {g: i for i, g in enumerate(genes.columns)}
        self.pw_names = list(pathways.keys())
        self.pw_idx = [np.array([col[g] for g in pathways[p]]) for p in self.pw_names]
        P_tr = self._pw_raw(genes.iloc[train_idx].values)
        self.p_mu, self.p_sd = P_tr.mean(0), _safe_sd(P_tr.std(0))

    def _clin_raw(self, c):
        vals = c.fillna(self.med).values.astype(float)
        flags = c[self.flag_cols].isna().values.astype(float) if self.flag_cols else np.zeros((len(c), 0))
        return np.concatenate([vals, flags], 1)

    def _pw_raw(self, g):
        z = (g - self.g_mu) / self.g_sd
        return np.stack([z[:, ix].mean(1) for ix in self.pw_idx], 1)

    def transform(self, clin, genes, idx):
        C = (self._clin_raw(clin.iloc[idx]) - self.c_mu) / self.c_sd
        P = (self._pw_raw(genes.iloc[idx].values) - self.p_mu) / self.p_sd
        return C.astype("float32"), P.astype("float32")

    @property
    def clin_names(self):
        return self.clin_cols + [f"{c}_missing" for c in self.flag_cols]

def fold_data(clin, genes, labels, pathways, fold):
    ff = FoldFeatures(clin, genes, pathways, fold["train"])
    out = {"feat": ff}
    for part in ("train", "val", "test"):
        idx = np.array(fold[part])
        C, P = ff.transform(clin, genes, idx)
        out[part] = {"C": C, "P": P, "time": labels["time"].values[idx].astype("float32"),
                     "event": labels["event"].values[idx].astype("int64"), "idx": idx}
    tmax = float(out["train"]["time"].max())
    out["grid"] = np.linspace(0.0, tmax, 300).astype("float32")
    return out

def km_fit(time, event):
    t = np.asarray(time, float)
    e = np.asarray(event, int)
    ut = np.unique(t[e == 1]) if e.sum() > 0 else np.array([t.max()])
    S, s = [], 1.0
    for u in ut:
        n = (t >= u).sum()
        d = ((t == u) & (e == 1)).sum()
        s *= (1 - d / n) if n > 0 else 1.0
        S.append(s)
    return ut, np.array(S)

def km_eval(ut, S, t, left=False):
    t = np.asarray(t, float)
    side = "left" if left else "right"
    i = np.searchsorted(ut, t, side=side) - 1
    out = np.where(i >= 0, S[np.clip(i, 0, len(S) - 1)], 1.0)
    return out

def interp_surv(S, grid, t):
    """S: (n, G) survival on common `grid`. t scalar/(m,) -> (n, m); or t of shape (n,) with per_row -> use interp_surv_rows."""
    t = np.atleast_1d(np.asarray(t, float))
    G = len(grid)
    i = np.clip(np.searchsorted(grid, t, side="right") - 1, 0, G - 2)
    w = np.clip((t - grid[i]) / (grid[i + 1] - grid[i]), 0, 1)
    return S[:, i] * (1 - w) + S[:, i + 1] * w

def interp_surv_rows(S, grid, t):
    t = np.asarray(t, float)
    G = len(grid)
    i = np.clip(np.searchsorted(grid, t, side="right") - 1, 0, G - 2)
    w = np.clip((t - grid[i]) / (grid[i + 1] - grid[i]), 0, 1)
    r = np.arange(len(t))
    return S[r, i] * (1 - w) + S[r, i + 1] * w

def make_cuts(time, event, K):
    et = np.asarray(time)[np.asarray(event) == 1]
    q = np.unique(np.quantile(et, np.linspace(0, 1, K + 1)))
    cuts = np.concatenate([[0.0], q[1:-1], [float(np.max(time))]])
    return np.unique(cuts).astype("float32")

def bin_index(time, cuts):
    K = len(cuts) - 1
    return np.clip(np.searchsorted(cuts, time, side="left") - 1, 0, K - 1).astype("int64")

def _y(time, event):
    from sksurv.util import Surv
    return Surv.from_arrays(event=np.asarray(event).astype(bool), time=np.asarray(time, float))

def antolini_cindex(S, grid, time, event):
    time = np.asarray(time, float)
    event = np.asarray(event, int)
    conc, comp = 0.0, 0.0
    ev = np.where(event == 1)[0]
    if len(ev) == 0:
        return np.nan
    Sm = interp_surv(S, grid, time[ev])
    for k, i in enumerate(ev):
        js = np.where(time > time[i])[0]
        if len(js) == 0:
            continue
        si = Sm[i, k]
        sj = Sm[js, k]
        conc += (si < sj).sum() + 0.5 * (si == sj).sum()
        comp += len(js)
    return conc / comp if comp > 0 else np.nan

def d_calibration(S, grid, time, event, bins=10):
    """Haider et al. (2020) D-calibration with uniform spreading of censored subjects."""
    s = np.clip(interp_surv_rows(S, grid, time), 1e-8, 1.0)
    edges = np.linspace(0, 1, bins + 1)
    hist = np.zeros(bins)
    for si, ei in zip(s, event):
        if ei == 1:
            b = min(int(si * bins), bins - 1)
            hist[b] += 1
        else:
            for b in range(bins):
                lo, hi = edges[b], edges[b + 1]
                hist[b] += max(0.0, min(hi, si) - lo) / si
    n = len(time)
    exp = n / bins
    stat = float(((hist - exp) ** 2 / exp).sum())
    from scipy.stats import chi2
    p = float(1 - chi2.cdf(stat, bins - 1))
    return stat, p, (hist / n).tolist()

def one_calibration(S, grid, time, event, t_star, groups=10):
    """Hosmer–Lemeshow-type 1-calibration at horizon t* with Kaplan–Meier observed survival per group."""
    pred = interp_surv(S, grid, [t_star])[:, 0]
    order = np.argsort(pred)
    parts = np.array_split(order, groups)
    stat = 0.0
    for g in parts:
        if len(g) < 2:
            continue
        ut, Sk = km_fit(time[g], event[g])
        obs = float(km_eval(ut, Sk, [t_star])[0])
        e = float(pred[g].mean())
        e = min(max(e, 1e-6), 1 - 1e-6)
        stat += len(g) * (obs - e) ** 2 / (e * (1 - e))
    from scipy.stats import chi2
    p = float(1 - chi2.cdf(stat, groups - 1))
    return float(stat), p

def evaluate(S, grid, time_te, event_te, time_tr, event_tr, horizons=(1095.0, 1825.0)):
    from sksurv.metrics import concordance_index_censored, concordance_index_ipcw, integrated_brier_score
    time_te = np.asarray(time_te, float)
    event_te = np.asarray(event_te, int)
    S = np.clip(np.asarray(S, float), 0, 1)
    S = np.minimum.accumulate(S, axis=1)
    t_lo = float(np.percentile(time_te, 10))
    t_hi = float(min(np.percentile(time_te, 80), grid[-1] * 0.99, time_te[event_te == 1].max() if event_te.sum() else time_te.max()))
    t_hi = max(t_hi, t_lo + 1.0)
    tau = t_hi
    gm = grid <= tau
    rmst = np.trapezoid(S[:, gm], grid[gm], axis=1) if hasattr(np, "trapezoid") else np.trapz(S[:, gm], grid[gm], axis=1)
    risk = -rmst
    y_tr, y_te = _y(time_tr, event_tr), _y(time_te, event_te)
    out = {}
    out["c_harrell"] = float(concordance_index_censored(event_te.astype(bool), time_te, risk)[0])
    try:
        out["c_uno"] = float(concordance_index_ipcw(y_tr, y_te, risk, tau=tau)[0])
    except Exception:
        out["c_uno"] = np.nan
    out["c_td_antolini"] = float(antolini_cindex(S, grid, time_te, event_te))
    times = np.linspace(t_lo, t_hi, 50)
    try:
        out["ibs"] = float(integrated_brier_score(y_tr, y_te, interp_surv(S, grid, times), times))
    except Exception:
        out["ibs"] = np.nan
    stat, p, hist = d_calibration(S, grid, time_te, event_te)
    out.update({"dcal_stat": stat, "dcal_p": p, "dcal_hist": hist})
    for h in horizons:
        key = f"{int(round(h / 365.25))}y"
        if h < time_te.max() and h <= grid[-1]:
            st, pv = one_calibration(S, grid, time_te, event_te, h)
            out[f"onecal_{key}_stat"], out[f"onecal_{key}_p"] = st, pv
        else:
            out[f"onecal_{key}_stat"], out[f"onecal_{key}_p"] = np.nan, np.nan
    out["eval_window"] = [t_lo, t_hi]
    return out

def _torch():
    import torch
    return torch

def build_model(n_clin, n_path, n_bins, fusion="gate", d=32, hidden=64, dropout=0.2, n_layers=2, n_heads=4):
    torch = _torch()
    nn = torch.nn

    class ClinEnc(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(n_clin, hidden), nn.GELU(), nn.Dropout(dropout),
                                     nn.Linear(hidden, hidden), nn.GELU())
            self.mu, self.lv = nn.Linear(hidden, d), nn.Linear(hidden, d)

        def forward(self, x):
            h = self.net(x)
            return self.mu(h), self.lv(h).clamp(-8, 8)

    class PathEnc(nn.Module):
        """FT-Transformer-style numeric tokens: token_p = score_p * W_p + E_p, plus a [CLS] token."""
        def __init__(self):
            super().__init__()
            self.W = nn.Parameter(torch.randn(n_path, d) * 0.1)
            self.E = nn.Parameter(torch.randn(n_path, d) * 0.1)
            self.cls = nn.Parameter(torch.zeros(1, 1, d))
            layer = nn.TransformerEncoderLayer(d, n_heads, dim_feedforward=2 * d, dropout=dropout,
                                               batch_first=True, norm_first=True, activation="gelu")
            self.tf = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(d)
            self.mu, self.lv = nn.Linear(d, d), nn.Linear(d, d)

        def forward(self, p, return_attn=False):
            tok = p.unsqueeze(-1) * self.W + self.E
            tok = torch.cat([self.cls.expand(len(p), -1, -1), tok], 1)
            h = self.norm(self.tf(tok)[:, 0])
            return self.mu(h), self.lv(h).clamp(-8, 8)

    class CalSurvNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.fusion = fusion
            self.ce, self.pe = ClinEnc(), PathEnc()
            din = d if fusion == "gate" else 2 * d
            self.head = nn.Sequential(nn.Linear(din, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, n_bins))

        def forward(self, C, P, mask=None):
            mc, lc = self.ce(C)
            mp, lp = self.pe(P)
            aux = {}
            if self.fusion == "gate":
                if self.training:
                    zc = mc + torch.randn_like(mc) * torch.exp(0.5 * lc)
                    zp = mp + torch.randn_like(mp) * torch.exp(0.5 * lp)
                else:
                    zc, zp = mc, mp
                u = torch.stack([lc.mean(1), lp.mean(1)], 1)
                score = -u
                if mask is not None:
                    score = score.masked_fill(mask == 0, -1e4)
                w = torch.softmax(score, 1)
                z = w[:, :1] * zc + w[:, 1:] * zp
                kl = 0.5 * ((mc ** 2 + lc.exp() - 1 - lc).sum(1) + (mp ** 2 + lp.exp() - 1 - lp).sum(1)).mean()
                aux.update(gate=w, kl=kl)
            else:
                z = torch.cat([mc, mp], 1)
                aux.update(gate=None, kl=torch.zeros((), device=C.device))
            return self.head(z), aux

    return CalSurvNet()

def surv_edges(logits):
    """Logistic-hazard logits (n,K) -> survival at the K+1 cut points (n,K+1), S(0)=1."""
    torch = _torch()
    h = torch.sigmoid(logits)
    S = torch.cumprod(1 - h, 1)
    return torch.cat([torch.ones_like(S[:, :1]), S], 1)

def surv_at_rows_t(Se, cuts, t):
    torch = _torch()
    K = cuts.numel() - 1
    i = (torch.searchsorted(cuts, t.contiguous(), right=True) - 1).clamp(0, K - 1)
    w = ((t - cuts[i]) / (cuts[i + 1] - cuts[i])).clamp(0, 1)
    r = torch.arange(len(t), device=t.device)
    return Se[r, i] * (1 - w) + Se[r, i + 1] * w

def surv_on_grid_t(Se, cuts, grid):
    torch = _torch()
    K = cuts.numel() - 1
    i = (torch.searchsorted(cuts, grid.contiguous(), right=True) - 1).clamp(0, K - 1)
    w = ((grid - cuts[i]) / (cuts[i + 1] - cuts[i])).clamp(0, 1)
    return Se[:, i] * (1 - w) + Se[:, i + 1] * w

def nll_logistic_hazard(logits, idx, event):
    torch = _torch()
    F = torch.nn.functional
    K = logits.shape[1]
    ar = torch.arange(K, device=logits.device).unsqueeze(0)
    before = (ar < idx.unsqueeze(1)).float()
    at = (ar == idx.unsqueeze(1)).float() * event.unsqueeze(1).float()
    ll = -(F.softplus(logits) * before).sum(1)
    ll = ll + (at * (logits - F.softplus(logits))).sum(1)
    return -ll.mean()

def xcal_loss(Se, cuts, time, event, D=10, temp=0.02):
    """Differentiable D-calibration (X-CAL, Goldstein et al. 2020)."""
    torch = _torch()
    S_T = surv_at_rows_t(Se, cuts, time).clamp(1e-6, 1.0)
    F_T = 1 - S_T
    edges = torch.linspace(0, 1, D + 1, device=Se.device)
    a, b = edges[:-1].unsqueeze(0), edges[1:].unsqueeze(0)
    Fc = F_T.unsqueeze(1)
    first = torch.zeros(D, device=Se.device, dtype=torch.bool); first[0] = True
    last = torch.zeros(D, device=Se.device, dtype=torch.bool); last[-1] = True
    lo = torch.where(first, torch.ones_like(Fc.expand(-1, D)), torch.sigmoid((Fc - a) / temp))
    hi = torch.where(last, torch.ones_like(Fc.expand(-1, D)), torch.sigmoid((b - Fc) / temp))
    unc = lo * hi
    cens = (b - torch.maximum(a, Fc)).clamp(min=0) / (1 - Fc).clamp(min=1e-6)
    ev = event.float().unsqueeze(1)
    contrib = ev * unc + (1 - ev) * cens
    frac = contrib.mean(0)
    return ((frac - 1.0 / D) ** 2).sum()

def ipcw_brier_loss(Se, cuts, grid_t, time, event, w_event, w_grid):
    torch = _torch()
    S = surv_on_grid_t(Se, cuts, grid_t)
    T = time.unsqueeze(1)
    E = event.float().unsqueeze(1)
    died = ((T <= grid_t.unsqueeze(0)).float() * E) * w_event.unsqueeze(1)
    alive = (T > grid_t.unsqueeze(0)).float() * w_grid.unsqueeze(0)
    return (S ** 2 * died + (1 - S) ** 2 * alive).mean()

def ipcw_weights(time_tr, event_tr, time, grid_t, clip=0.05):
    ut, G = km_fit(time_tr, 1 - np.asarray(event_tr))
    g_event = np.maximum(km_eval(ut, G, time, left=True), clip)
    g_grid = np.maximum(km_eval(ut, G, grid_t), clip)
    return (1.0 / g_event).astype("float32"), (1.0 / g_grid).astype("float32")

def set_seed(seed):
    torch = _torch()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def _rng_state():
    torch = _torch()
    st = {"torch": torch.get_rng_state(), "np": np.random.get_state(), "py": random.getstate()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st

def _set_rng_state(st):
    torch = _torch()
    torch.set_rng_state(st["torch"])
    np.random.set_state(st["np"])
    random.setstate(st["py"])
    if "cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"])

class _Tensors:
    def __init__(self, part, cuts, device, w=None):
        torch = _torch()
        self.C = torch.tensor(part["C"], device=device)
        self.P = torch.tensor(part["P"], device=device)
        self.time = torch.tensor(part["time"], device=device)
        self.event = torch.tensor(part["event"], device=device)
        self.idx = torch.tensor(bin_index(part["time"], cuts), device=device)
        self.n = len(part["time"])
        if w is not None:
            self.w_event = torch.tensor(w[0], device=device)

def train_calsurv(fd, cfg, ckpt_path, device="cpu", log=print):
    """cfg keys: fusion, lam_xcal, lam_brier, beta_kl, n_bins, d, hidden, dropout, lr, wd, batch,
    max_epochs, patience, seed, ckpt_every. Returns (model, cuts, info)."""
    torch = _torch()
    set_seed(cfg["seed"])
    tr, va = fd["train"], fd["val"]
    cuts_np = make_cuts(tr["time"], tr["event"], cfg["n_bins"])
    cuts = torch.tensor(cuts_np, device=device)
    K = len(cuts_np) - 1
    grid_np = np.quantile(tr["time"], np.linspace(0.1, 0.8, 10)).astype("float32")
    grid_t = torch.tensor(grid_np, device=device)
    w_tr = ipcw_weights(tr["time"], tr["event"], tr["time"], grid_np)
    w_va = ipcw_weights(tr["time"], tr["event"], va["time"], grid_np)
    wg = torch.tensor(w_tr[1], device=device)
    T, V = _Tensors(tr, cuts_np, device, w_tr), _Tensors(va, cuts_np, device, w_va)

    model = build_model(T.C.shape[1], T.P.shape[1], K, cfg["fusion"], cfg["d"], cfg["hidden"], cfg["dropout"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])

    ramp = 1.0

    def objective(D, sel=None, train=True):
        C, P = (D.C, D.P) if sel is None else (D.C[sel], D.P[sel])
        tm, ev, ix, we = (D.time, D.event, D.idx, D.w_event) if sel is None else (D.time[sel], D.event[sel], D.idx[sel], D.w_event[sel])
        logits, aux = model(C, P)
        Se = surv_edges(logits)
        nll = nll_logistic_hazard(logits, ix, ev)
        xc = xcal_loss(Se, cuts, tm, ev) if cfg["lam_xcal"] > 0 or not train else torch.zeros((), device=device)
        br = ipcw_brier_loss(Se, cuts, grid_t, tm, ev, we, wg) if cfg["lam_brier"] > 0 or not train else torch.zeros((), device=device)
        r = ramp if train else 1.0
        loss = nll + r * (cfg["lam_xcal"] * xc + cfg["lam_brier"] * br) + cfg["beta_kl"] * aux["kl"]
        return loss, {"nll": nll.item(), "xcal": xc.item(), "brier": br.item()}

    state = {"epoch": 0, "best_val": float("inf"), "best_state": None, "bad": 0, "history": []}
    ck = torch_load_or_none(ckpt_path)
    if ck is not None and ck.get("cfg") == cfg:
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        state = ck["state"]
        _set_rng_state(ck["rng"])
        log(f"    resumed from epoch {state['epoch']}")

    def save_ckpt():
        atomic_torch_save({"cfg": cfg, "model": model.state_dict(), "opt": opt.state_dict(),
                           "state": state, "rng": _rng_state()}, ckpt_path)

    while state["epoch"] < cfg["max_epochs"] and state["bad"] < cfg["patience"]:
        model.train()
        ramp = min(1.0, max(0.0, (state["epoch"] - cfg.get("warmup", 0)) / max(1, cfg.get("ramp", 1))))
        g = torch.Generator().manual_seed(cfg["seed"] * 100003 + state["epoch"])
        perm = torch.randperm(T.n, generator=g).to(device)
        for s in range(0, T.n, cfg["batch"]):
            sel = perm[s:s + cfg["batch"]]
            if len(sel) < 16:
                continue
            loss, _ = objective(T, sel)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            vloss, parts = objective(V, None, train=False)
            vsel = parts["nll"] + cfg["lam_xcal"] * parts["xcal"] + cfg["lam_brier"] * parts["brier"]
        state["epoch"] += 1
        state["history"].append([state["epoch"], vsel, parts["nll"], parts["xcal"], parts["brier"]])
        in_ramp = state["epoch"] <= cfg.get("warmup", 0) + cfg.get("ramp", 0) and (cfg["lam_xcal"] > 0 or cfg["lam_brier"] > 0)
        if vsel < state["best_val"] - 1e-5 or state["best_state"] is None or in_ramp:
            state["best_val"], state["bad"] = vsel, 0
            state["best_state"] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            state["bad"] += 1
        if state["epoch"] % cfg["ckpt_every"] == 0:
            save_ckpt()
    save_ckpt()
    model.load_state_dict(state["best_state"])
    model.eval()
    return model, cuts_np, {"epochs": state["epoch"], "best_val": state["best_val"], "history": state["history"]}

def predict_calsurv(model, part, cuts_np, grid, device="cpu", logit_affine=None):
    torch = _torch()
    with torch.no_grad():
        C = torch.tensor(part["C"], device=device)
        P = torch.tensor(part["P"], device=device)
        logits, aux = model(C, P)
        if logit_affine is not None:
            logits = logit_affine[0] * logits + logit_affine[1]
        Se = surv_edges(logits)
        S = surv_on_grid_t(Se, torch.tensor(cuts_np, device=device), torch.tensor(grid, device=device))
        gate = aux["gate"].cpu().numpy() if aux["gate"] is not None else None
        return S.cpu().numpy(), logits.cpu().numpy(), gate

def fit_logit_affine(logits_val, part_val, cuts_np, steps=200):
    """Post-hoc Platt-style recalibration for discrete hazards: h' = sigmoid(a*logit + b), fit by val NLL."""
    torch = _torch()
    L = torch.tensor(logits_val)
    ix = torch.tensor(bin_index(part_val["time"], cuts_np))
    ev = torch.tensor(part_val["event"])
    u = torch.zeros((), requires_grad=True)
    b = torch.zeros((), requires_grad=True)
    opt = torch.optim.LBFGS([u, b], lr=0.1, max_iter=steps, line_search_fn="strong_wolfe")
    scale = lambda: 0.2 + 4.8 * torch.sigmoid(u + math.log(0.8 / 4.0))

    def closure():
        opt.zero_grad()
        loss = nll_logistic_hazard(scale() * L + b, ix, ev)
        loss.backward()
        return loss
    opt.step(closure)
    a, bb = float(scale().detach()), float(b.detach())
    if not (np.isfinite(a) and np.isfinite(bb)):
        a, bb = 1.0, 0.0
    return a, bb

def _mlp(din, dout, hidden=64, dropout=0.2):
    nn = _torch().nn
    return nn.Sequential(nn.Linear(din, hidden), nn.ReLU(), nn.Dropout(dropout),
                         nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, dout))

def _cox_loss(eta, time, event):
    torch = _torch()
    o = torch.argsort(time, descending=True)
    eta, event = eta[o], event[o].float()
    lse = torch.logcumsumexp(eta, 0)
    return -((eta - lse) * event).sum() / event.sum().clamp(min=1)

def _deephit_loss(logits, idx, event, alpha=0.5, sigma=0.1):
    torch = _torch()
    pmf = torch.softmax(logits, 1)
    K = logits.shape[1] - 1
    cif = torch.cumsum(pmf[:, :K], 1)
    r = torch.arange(len(idx), device=logits.device)
    ev = event.float()
    p_evt = pmf[r, idx].clamp(min=1e-7)
    s_after = (1 - cif[r, idx]).clamp(min=1e-7)
    s_before = torch.where(idx > 0, 1 - cif[r, (idx - 1).clamp(min=0)], torch.ones_like(p_evt)).clamp(min=1e-7)
    nll = -(ev * torch.log(p_evt) + (1 - ev) * torch.log(s_before)).mean()
    Fi = cif[:, idx]
    diag = Fi[r, r].unsqueeze(0)
    tm = idx.float()
    mask = (ev.unsqueeze(0) * (tm.unsqueeze(1) > tm.unsqueeze(0)).float())
    rank = (mask * torch.exp(-(diag - Fi) / sigma)).sum() / mask.sum().clamp(min=1)
    return alpha * nll + (1 - alpha) * rank

def train_deep_baseline(kind, fd, cfg, ckpt_path, device="cpu", log=print):
    """kind in {'deepsurv','deephit'}; inputs are [clinical | pathway scores]. Resumable."""
    torch = _torch()
    set_seed(cfg["seed"])
    tr, va = fd["train"], fd["val"]
    X = lambda p: torch.tensor(np.concatenate([p["C"], p["P"]], 1), device=device)
    Xtr, Xva = X(tr), X(va)
    ttr, tva = torch.tensor(tr["time"], device=device), torch.tensor(va["time"], device=device)
    etr, eva = torch.tensor(tr["event"], device=device), torch.tensor(va["event"], device=device)
    cuts_np = make_cuts(tr["time"], tr["event"], cfg["n_bins"])
    K = len(cuts_np) - 1
    itr = torch.tensor(bin_index(tr["time"], cuts_np), device=device)
    iva = torch.tensor(bin_index(va["time"], cuts_np), device=device)
    dout = 1 if kind == "deepsurv" else K + 1
    model = _mlp(Xtr.shape[1], dout, cfg["hidden"], cfg["dropout"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])

    def loss_fn(x, t, e, i):
        out = model(x)
        return _cox_loss(out[:, 0], t, e) if kind == "deepsurv" else _deephit_loss(out, i, e)

    state = {"epoch": 0, "best_val": float("inf"), "best_state": None, "bad": 0}
    ck = torch_load_or_none(ckpt_path)
    if ck is not None and ck.get("cfg") == cfg and ck.get("kind") == kind:
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); state = ck["state"]; _set_rng_state(ck["rng"])
        log(f"    resumed from epoch {state['epoch']}")

    def save_ckpt():
        atomic_torch_save({"cfg": cfg, "kind": kind, "model": model.state_dict(), "opt": opt.state_dict(),
                           "state": state, "rng": _rng_state()}, ckpt_path)

    n = len(ttr)
    while state["epoch"] < cfg["max_epochs"] and state["bad"] < cfg["patience"]:
        model.train()
        g = torch.Generator().manual_seed(cfg["seed"] * 100003 + state["epoch"])
        perm = torch.randperm(n, generator=g).to(device)
        for s in range(0, n, cfg["batch"]):
            sel = perm[s:s + cfg["batch"]]
            if len(sel) < 16 or (kind == "deepsurv" and etr[sel].sum() == 0):
                continue
            loss = loss_fn(Xtr[sel], ttr[sel], etr[sel], itr[sel])
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(loss_fn(Xva, tva, eva, iva))
        state["epoch"] += 1
        if vl < state["best_val"] - 1e-5:
            state["best_val"], state["bad"] = vl, 0
            state["best_state"] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            state["bad"] += 1
        if state["epoch"] % cfg["ckpt_every"] == 0:
            save_ckpt()
    save_ckpt()
    model.load_state_dict(state["best_state"]); model.eval()

    grid = fd["grid"]
    with torch.no_grad():
        if kind == "deepsurv":
            eta_tr = model(Xtr)[:, 0].cpu().numpy().astype(float)
            t_np, e_np = tr["time"].astype(float), tr["event"]
            ut = np.unique(t_np[e_np == 1])
            ex = np.exp(eta_tr - eta_tr.max())
            dH = np.array([((t_np == u) & (e_np == 1)).sum() / ex[t_np >= u].sum() for u in ut])
            H0 = np.cumsum(dH)

            def pred(p):
                eta = model(X(p))[:, 0].cpu().numpy().astype(float) - eta_tr.max()
                Hg = np.concatenate([[0.0], H0])[np.searchsorted(ut, grid, side="right")]
                return np.exp(-np.outer(np.exp(eta), Hg))
        else:
            def pred(p):
                pmf = torch.softmax(model(X(p)), 1).cpu().numpy()
                Se = np.concatenate([np.ones((len(pmf), 1)), 1 - np.cumsum(pmf[:, :K], 1)], 1)
                return interp_surv(Se, cuts_np.astype(float), grid)
        return {"val": pred(va), "test": pred(fd["test"])}

def _stepfns_on_grid(fns, grid):
    out = np.empty((len(fns), len(grid)))
    for k, f in enumerate(fns):
        x, y = f.x, f.y
        i = np.searchsorted(x, grid, side="right") - 1
        out[k] = np.where(i >= 0, y[np.clip(i, 0, len(y) - 1)], 1.0)
    return out

def fit_sksurv_baseline(name, fd, seed=2026):
    """name in {'cox_clinical','cox_en','rsf','gbsa'}. Returns {'val': S, 'test': S} on fd['grid']."""
    from sksurv.linear_model import CoxPHSurvivalAnalysis, CoxnetSurvivalAnalysis
    from sksurv.ensemble import RandomSurvivalForest, GradientBoostingSurvivalAnalysis
    from sksurv.metrics import concordance_index_censored
    tr, va, te = fd["train"], fd["val"], fd["test"]
    grid = fd["grid"]
    feats = (lambda p: p["C"]) if name == "cox_clinical" else (lambda p: np.concatenate([p["C"], p["P"]], 1))
    y_tr = _y(tr["time"], tr["event"])
    Xtr = feats(tr).astype(float)
    if name == "cox_clinical":
        m = CoxPHSurvivalAnalysis(alpha=0.1, ties="efron").fit(Xtr, y_tr)
        pr = lambda p: _stepfns_on_grid(m.predict_survival_function(feats(p).astype(float)), grid)
    elif name == "cox_en":
        m = CoxnetSurvivalAnalysis(l1_ratio=0.5, alpha_min_ratio=0.01, n_alphas=50, fit_baseline_model=True).fit(Xtr, y_tr)
        best, best_c = m.alphas_[0], -1
        for a in m.alphas_:
            risk = m.predict(feats(va).astype(float), alpha=a)
            c = concordance_index_censored(va["event"].astype(bool), va["time"], risk)[0]
            if c > best_c + 1e-4:
                best, best_c = a, c
        pr = lambda p: _stepfns_on_grid(m.predict_survival_function(feats(p).astype(float), alpha=best), grid)
    elif name == "rsf":
        m = RandomSurvivalForest(n_estimators=500, min_samples_leaf=15, max_features="sqrt",
                                 n_jobs=-1, random_state=seed).fit(Xtr, y_tr)
        pr = lambda p: _stepfns_on_grid(m.predict_survival_function(feats(p).astype(float)), grid)
    elif name == "gbsa":
        m = GradientBoostingSurvivalAnalysis(n_estimators=300, learning_rate=0.05, max_depth=3,
                                             subsample=0.8, random_state=seed).fit(Xtr, y_tr)
        pr = lambda p: _stepfns_on_grid(m.predict_survival_function(feats(p).astype(float)), grid)
    else:
        raise ValueError(name)
    return {"val": pr(va), "test": pr(te)}

def unit_paths(proj, cohort, method, fold):
    d = os.path.join(proj, "results", cohort, method)
    return {"json": os.path.join(d, f"fold{fold}.json"), "npz": os.path.join(d, f"fold{fold}.npz"),
            "ckpt": os.path.join(proj, "ckpt", cohort, method, f"fold{fold}.pt")}

def unit_done(paths):
    js = load_json(paths["json"])
    return js is not None and load_npz(paths["npz"]) is not None

def save_unit(paths, fd, S_val, S_test, extra=None):
    """Store predictions first, metrics second; the JSON is the 'done' marker."""
    atomic_npz(paths["npz"], grid=fd["grid"], S_test=S_test.astype("float32"), S_val=S_val.astype("float32"),
               test_idx=fd["test"]["idx"], val_idx=fd["val"]["idx"])
    m_test = evaluate(S_test, fd["grid"], fd["test"]["time"], fd["test"]["event"], fd["train"]["time"], fd["train"]["event"])
    m_val = evaluate(S_val, fd["grid"], fd["val"]["time"], fd["val"]["event"], fd["train"]["time"], fd["train"]["event"])
    rec = {"test": m_test, "val": m_val}
    if extra:
        rec.update(extra)
    atomic_json(paths["json"], rec)
    if os.path.exists(paths["ckpt"]):
        os.remove(paths["ckpt"])
    return rec
