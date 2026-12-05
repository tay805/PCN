"""
calsurv2.py — CalSurv v2: pan-cancer shared encoders + cohort-specific discrete-time heads
+ a regularised linear anchor ("wide & deep"), optional calibration terms, seed ensembles.
Builds on calsurv_lib (imported as L). Same frozen folds; test patients untouched.
"""
import os, numpy as np
import calsurv_lib as L

CLIN_SLOTS = ["age", "male", "stage", "grade"]

class CommonClin:
    """Common clinical schema across cohorts: z-scored slot values (0 if missing/absent) + missing flags."""
    def __init__(self, clin, train_idx):
        tr = clin.iloc[train_idx]
        self.mu = {c: float(tr[c].mean()) for c in clin.columns}
        self.sd = {c: float(L._safe_sd(tr[c].std())) for c in clin.columns}

    def transform(self, clin, idx):
        c = clin.iloc[idx]
        n = len(idx)
        V, M = np.zeros((n, len(CLIN_SLOTS))), np.ones((n, len(CLIN_SLOTS)))
        for j, s in enumerate(CLIN_SLOTS):
            if s in c.columns and s in self.mu:
                x = c[s].values.astype(float)
                miss = np.isnan(x)
                V[:, j] = np.where(miss, 0.0, (x - self.mu[s]) / self.sd[s])
                M[:, j] = miss.astype(float)
        return np.concatenate([V, M], 1).astype("float32")

def coxen_offset(fd):
    """Elastic-net Cox linear predictor fitted on the cohort's training split only (alpha chosen on
    the validation split by C-index, exactly as the Cox-EN baseline). Standardised by its train sd."""
    from sksurv.linear_model import CoxnetSurvivalAnalysis
    from sksurv.metrics import concordance_index_censored
    X = lambda p: np.concatenate([p["C"], p["P"]], 1).astype(float)
    tr, va = fd["train"], fd["val"]
    m = CoxnetSurvivalAnalysis(l1_ratio=0.5, alpha_min_ratio=0.01, n_alphas=50).fit(X(tr), L._y(tr["time"], tr["event"]))
    best, best_c = m.alphas_[0], -1
    for a in m.alphas_:
        c = concordance_index_censored(va["event"].astype(bool), va["time"], m.predict(X(va), alpha=a))[0]
        if c > best_c + 1e-4:
            best, best_c = a, c
    eta_tr = m.predict(X(tr), alpha=best)
    mu, sd = eta_tr.mean(), float(L._safe_sd(eta_tr.std()))
    return {p: ((m.predict(X(fd[p]), alpha=best) - mu) / sd).astype("float32") for p in ("train", "val", "test")}

def get_folds(proj, coh, rep=0):
    """rep 0 = the frozen main folds (folds.json). rep r>0 = an independent 5-fold split with seed+1000*r,
    created once and frozen to folds_rep{r}.json (used only by the repeated-CV notebook)."""
    d = os.path.join(proj, "processed", coh)
    if rep == 0:
        return L.load_json(os.path.join(d, "folds.json"))
    path = os.path.join(d, f"folds_rep{rep}.json")
    f = L.load_json(path)
    if f is None:
        C = L.load_json(os.path.join(proj, "config.json"))
        labels = L.load_parquet(os.path.join(d, "labels.parquet"))
        f = L.make_folds(labels["event"].values, C["k_folds"], C["seed"] + 1000 * rep, C["val_frac"])
        L.atomic_json(path, f)
    return f

def subsample_fold(fold, event, frac, seed):
    """Keep a stratified (by event) fraction of the TRAINING split only; val and test are unchanged."""
    if frac >= 1.0:
        return fold
    tr = np.array(fold["train"])
    rng = np.random.default_rng(seed)
    keep = []
    for e in (0, 1):
        idx = tr[event[tr] == e]
        n = max(1, int(round(frac * len(idx))))
        keep.extend(rng.choice(idx, n, replace=False).tolist())
    return {"train": sorted(map(int, keep)), "val": fold["val"], "test": fold["test"]}

def cohort_fold_data(proj, coh, k, rep=0, frac=1.0, sub_seed=0):
    clin, genes, labels, pw, _ = L.load_processed(proj, coh)
    fold = subsample_fold(get_folds(proj, coh, rep)[k], labels["event"].values, frac, sub_seed)
    return L.fold_data(clin, genes, labels, pw, fold), (clin, genes, labels, pw, fold)

def pan_fold_data(proj, cohorts, k, offset=True, rep=0, frac=1.0, sub_seed=0):
    """For outer fold k: per-cohort parts with common clinical schema (+ Cox-EN offset). cohort -> fd.
    Every scaling statistic is fitted on that cohort's (possibly subsampled) training split only."""
    out = {}
    for ci, coh in enumerate(cohorts):
        fd, (clin, genes, labels, pw, fold) = cohort_fold_data(proj, coh, k, rep, frac, sub_seed)
        eta = coxen_offset(fd) if offset else {p: np.zeros(len(fd[p]["idx"]), "float32") for p in ("train", "val", "test")}
        for p in ("train", "val", "test"):
            fd[p]["eta"] = eta[p]
        cc = CommonClin(clin, fold["train"])
        for part in ("train", "val", "test"):
            fd[part]["C"] = cc.transform(clin, fd[part]["idx"])
            fd[part]["cohort"] = np.full(len(fd[part]["idx"]), ci, dtype="int64")
        out[coh] = fd
    return out

def build_pan_model(n_clin, n_path, n_cohorts, n_bins, d=32, hidden=64, dropout=0.2, anchor=True,
                    deep=True, n_layers=2, n_heads=4, offset=False):
    import torch
    nn = torch.nn

    class PathEnc(nn.Module):
        def __init__(self):
            super().__init__()
            self.W = nn.Parameter(torch.randn(n_path, d) * 0.1)
            self.E = nn.Parameter(torch.randn(n_path, d) * 0.1)
            self.cls = nn.Parameter(torch.zeros(1, 1, d))
            layer = nn.TransformerEncoderLayer(d, n_heads, dim_feedforward=2 * d, dropout=dropout,
                                               batch_first=True, norm_first=True, activation="gelu")
            self.tf = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(d)

        def forward(self, p):
            tok = p.unsqueeze(-1) * self.W + self.E
            tok = torch.cat([self.cls.expand(len(p), -1, -1), tok], 1)
            return self.norm(self.tf(tok)[:, 0])

    class PanNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.deep, self.anchor = deep, anchor
            if deep:
                self.ce = nn.Sequential(nn.Linear(n_clin, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, d), nn.GELU())
                self.pe = PathEnc()
                self.emb = nn.Embedding(n_cohorts, d)
                self.head = nn.Sequential(nn.Linear(3 * d, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, n_bins))
            self.bias = nn.Parameter(torch.zeros(n_cohorts, n_bins))
            if anchor:
                self.beta = nn.Parameter(torch.zeros(n_cohorts, n_clin + n_path))
            self.offset = offset
            if offset:
                self.gamma = nn.Parameter(torch.ones(n_cohorts))

        def forward(self, C, P, coh, eta=None):
            out = self.bias[coh]
            if self.offset:
                out = out + (self.gamma[coh] * eta).unsqueeze(1)
            if self.deep:
                z = torch.cat([self.ce(C), self.pe(P), self.emb(coh)], 1)
                out = out + self.head(z)
            if self.anchor:
                x = torch.cat([C, P], 1)
                out = out + (self.beta[coh] * x).sum(1, keepdim=True)
            return out

    return PanNet()

def train_pan(pan, cfg, ckpt_path, device="cpu", log=print):
    """cfg: anchor, deep, lam_xcal, lam_brier, lam_lin, n_bins, d, hidden, dropout, lr, wd, batch,
    max_epochs, patience, seed, ckpt_every, warmup, ramp. Resumable."""
    import torch
    L.set_seed(cfg["seed"])
    cohorts = list(pan.keys())
    K = cfg["n_bins"]
    cuts, grids, wts = {}, {}, {}
    for coh in cohorts:
        tr = pan[coh]["train"]
        c = L.make_cuts(tr["time"], tr["event"], K)
        if len(c) - 1 < K:
            c = np.unique(np.concatenate([c, np.linspace(c[0], c[-1], K + 1)]))[: K + 1]
            c = np.sort(c)
        cuts[coh] = c.astype("float32")
        g = np.quantile(tr["time"], np.linspace(0.1, 0.8, 10)).astype("float32")
        grids[coh] = g
        wts[coh] = {p: L.ipcw_weights(tr["time"], tr["event"], pan[coh][p]["time"], g) for p in ("train", "val")}

    def stack(part):
        D = {}
        for key in ("C", "P", "time", "event", "cohort", "eta"):
            D[key] = torch.tensor(np.concatenate([pan[c][part][key] for c in cohorts]), device=device)
        D["idx"] = torch.tensor(np.concatenate([L.bin_index(pan[c][part]["time"], cuts[c]) for c in cohorts]), device=device)
        D["w_event"] = torch.tensor(np.concatenate([wts[c][part][0] for c in cohorts]), device=device)
        D["n"] = len(D["time"])
        return D

    T, V = stack("train"), stack("val")
    cuts_t = {i: torch.tensor(cuts[c], device=device) for i, c in enumerate(cohorts)}
    grid_t = {i: torch.tensor(grids[c], device=device) for i, c in enumerate(cohorts)}
    wgrid_t = {i: torch.tensor(wts[c]["train"][1], device=device) for i, c in enumerate(cohorts)}

    model = build_pan_model(T["C"].shape[1], T["P"].shape[1], len(cohorts), K, cfg["d"], cfg["hidden"],
                            cfg["dropout"], cfg["anchor"], cfg["deep"], offset=cfg.get("offset", False)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    use_cal = cfg["lam_xcal"] > 0 or cfg["lam_brier"] > 0
    ramp = 1.0

    def objective(D, sel=None, train=True):
        g = (lambda a: a) if sel is None else (lambda a: a[sel])
        C, P, coh, tm, ev, ix, we, eta = (g(D[k]) for k in ("C", "P", "cohort", "time", "event", "idx", "w_event", "eta"))
        logits = model(C, P, coh, eta)
        nll = L.nll_logistic_hazard(logits, ix, ev)
        xc = torch.zeros((), device=device)
        br = torch.zeros((), device=device)
        if use_cal or not train:
            Se = L.surv_edges(logits)
            for i in torch.unique(coh).tolist():
                m = coh == i
                if m.sum() < 10:
                    continue
                w = m.float().mean()
                xc = xc + w * L.xcal_loss(Se[m], cuts_t[i], tm[m], ev[m])
                br = br + w * L.ipcw_brier_loss(Se[m], cuts_t[i], grid_t[i], tm[m], ev[m], we[m], wgrid_t[i])
        lin = (model.beta ** 2).sum() if cfg["anchor"] else torch.zeros((), device=device)
        r = ramp if train else 1.0
        loss = nll + r * (cfg["lam_xcal"] * xc + cfg["lam_brier"] * br) + cfg["lam_lin"] * lin
        return loss, {"nll": nll.item(), "xcal": xc.item(), "brier": br.item()}

    state = {"epoch": 0, "best_val": float("inf"), "best_state": None, "bad": 0, "history": []}
    ck = L.torch_load_or_none(ckpt_path)
    if ck is not None and ck.get("cfg") == cfg:
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); state = ck["state"]; L._set_rng_state(ck["rng"])
        log(f"    resumed from epoch {state['epoch']}")

    def save_ckpt():
        L.atomic_torch_save({"cfg": cfg, "model": model.state_dict(), "opt": opt.state_dict(),
                             "state": state, "rng": L._rng_state()}, ckpt_path)

    while state["epoch"] < cfg["max_epochs"] and state["bad"] < cfg["patience"]:
        model.train()
        ramp = min(1.0, max(0.0, (state["epoch"] - cfg.get("warmup", 0)) / max(1, cfg.get("ramp", 1))))
        gen = torch.Generator().manual_seed(cfg["seed"] * 100003 + state["epoch"])
        perm = torch.randperm(T["n"], generator=gen).to(device)
        for s in range(0, T["n"], cfg["batch"]):
            sel = perm[s:s + cfg["batch"]]
            if len(sel) < 32:
                continue
            loss, _ = objective(T, sel)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            _, parts = objective(V, None, train=False)
            vsel = parts["nll"] + cfg["lam_xcal"] * parts["xcal"] + cfg["lam_brier"] * parts["brier"]
        state["epoch"] += 1
        state["history"].append([state["epoch"], vsel])
        in_ramp = use_cal and state["epoch"] <= cfg.get("warmup", 0) + cfg.get("ramp", 0)
        if vsel < state["best_val"] - 1e-5 or state["best_state"] is None or in_ramp:
            state["best_val"], state["bad"] = vsel, 0
            state["best_state"] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            state["bad"] += 1
        if state["epoch"] % cfg["ckpt_every"] == 0:
            save_ckpt()
    save_ckpt()
    model.load_state_dict(state["best_state"]); model.eval()
    return model, cuts, state

def predict_pan(model, pan, cuts, part, device="cpu"):
    """Returns cohort -> S on that cohort's dense grid."""
    import torch
    out = {}
    with torch.no_grad():
        for i, coh in enumerate(pan):
            p = pan[coh][part]
            logits = model(torch.tensor(p["C"], device=device), torch.tensor(p["P"], device=device),
                           torch.tensor(p["cohort"], device=device), torch.tensor(p["eta"], device=device))
            Se = L.surv_edges(logits)
            S = L.surv_on_grid_t(Se, torch.tensor(cuts[coh], device=device), torch.tensor(pan[coh]["grid"], device=device))
            out[coh] = S.cpu().numpy()
    return out

def _pooled_X(pan, part, clinical_only=False):
    cohorts = list(pan)
    Xs = []
    for i, c in enumerate(cohorts):
        p = pan[c][part]
        oh = np.zeros((len(p["time"]), len(cohorts)), "float32"); oh[:, i] = 1
        Xs.append(np.concatenate([p["C"], oh] if clinical_only else [p["C"], p["P"], oh], 1))
    return np.concatenate(Xs).astype(float)

def _pooled_y(pan, part):
    t = np.concatenate([pan[c][part]["time"] for c in pan]); e = np.concatenate([pan[c][part]["event"] for c in pan])
    return t, e

def _split_by_cohort(pan, part, arr):
    out, s = {}, 0
    for c in pan:
        n = len(pan[c][part]["time"]); out[c] = arr[s:s + n]; s += n
    return out

def _mean_cohort_c(pan, part, risk):
    from sksurv.metrics import concordance_index_censored
    r = _split_by_cohort(pan, part, risk)
    return float(np.mean([concordance_index_censored(pan[c][part]["event"].astype(bool), pan[c][part]["time"], r[c])[0] for c in pan]))

def fit_pooled_baseline(name, pan, seed=2026):
    """name in {'pool_cox_clinical','pool_cox_en','pool_rsf'}. Returns {'val': {coh: S}, 'test': {coh: S}}."""
    from sksurv.linear_model import CoxPHSurvivalAnalysis, CoxnetSurvivalAnalysis
    from sksurv.ensemble import RandomSurvivalForest
    clin_only = name == "pool_cox_clinical"
    Xtr = _pooled_X(pan, "train", clin_only); ttr, etr = _pooled_y(pan, "train"); y = L._y(ttr, etr)
    Xp = {p: _pooled_X(pan, p, clin_only) for p in ("val", "test")}
    if name == "pool_cox_clinical":
        m = CoxPHSurvivalAnalysis(alpha=0.1, ties="efron").fit(Xtr, y); kw = {}
    elif name == "pool_cox_en":
        m = CoxnetSurvivalAnalysis(l1_ratio=0.5, alpha_min_ratio=0.01, n_alphas=50, fit_baseline_model=True).fit(Xtr, y)
        best, best_c = m.alphas_[0], -1
        for a in m.alphas_:
            c = _mean_cohort_c(pan, "val", m.predict(Xp["val"], alpha=a))
            if c > best_c + 1e-4:
                best, best_c = a, c
        kw = {"alpha": best}
    elif name == "pool_rsf":
        m = RandomSurvivalForest(n_estimators=500, min_samples_leaf=15, max_features="sqrt", n_jobs=-1, random_state=seed).fit(Xtr, y); kw = {}
    else:
        raise ValueError(name)
    out = {}
    for p in ("val", "test"):
        fns = m.predict_survival_function(Xp[p], **kw)
        parts = _split_by_cohort(pan, p, np.arange(len(fns)))
        out[p] = {c: L._stepfns_on_grid([fns[i] for i in parts[c]], pan[c]["grid"]) for c in pan}
    return out

def fit_pooled_deepsurv(pan, cfg, ckpt_path, device="cpu", log=print):
    """DeepSurv on the pooled data (cohort one-hot input; Breslow baseline per cohort). Resumable."""
    import torch
    L.set_seed(cfg["seed"])
    X = {p: torch.tensor(_pooled_X(pan, p), dtype=torch.float32, device=device) for p in ("train", "val", "test")}
    t = {p: torch.tensor(_pooled_y(pan, p)[0], device=device) for p in ("train", "val")}
    e = {p: torch.tensor(_pooled_y(pan, p)[1], device=device) for p in ("train", "val")}
    coh_tr = np.concatenate([np.full(len(pan[c]["train"]["time"]), i) for i, c in enumerate(pan)])
    model = L._mlp(X["train"].shape[1], 1, cfg["hidden"], cfg["dropout"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    def loss_fn(x, tt, ee, cc):
        eta = model(x)[:, 0]; tot = 0.0; ne = 0
        for i in np.unique(cc):
            m = torch.tensor(cc == i, device=device)
            if ee[m].sum() > 0:
                tot = tot + L._cox_loss(eta[m], tt[m], ee[m]) * ee[m].sum(); ne += int(ee[m].sum())
        return tot / max(ne, 1)
    coh_va = np.concatenate([np.full(len(pan[c]["val"]["time"]), i) for i, c in enumerate(pan)])
    state = {"epoch": 0, "best_val": float("inf"), "best_state": None, "bad": 0}
    ck = L.torch_load_or_none(ckpt_path)
    if ck is not None and ck.get("cfg") == cfg:
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); state = ck["state"]; L._set_rng_state(ck["rng"])
    n = len(t["train"])
    while state["epoch"] < cfg["max_epochs"] and state["bad"] < cfg["patience"]:
        model.train()
        gen = torch.Generator().manual_seed(cfg["seed"] * 100003 + state["epoch"])
        perm = torch.randperm(n, generator=gen).numpy()
        for s in range(0, n, cfg["batch"]):
            sel = perm[s:s + cfg["batch"]]
            if len(sel) < 32: continue
            loss = loss_fn(X["train"][sel], t["train"][sel], e["train"][sel], coh_tr[sel])
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(loss_fn(X["val"], t["val"], e["val"], coh_va))
        state["epoch"] += 1
        if vl < state["best_val"] - 1e-5:
            state["best_val"], state["bad"] = vl, 0
            state["best_state"] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            state["bad"] += 1
        if state["epoch"] % cfg["ckpt_every"] == 0:
            L.atomic_torch_save({"cfg": cfg, "model": model.state_dict(), "opt": opt.state_dict(), "state": state, "rng": L._rng_state()}, ckpt_path)
    model.load_state_dict(state["best_state"]); model.eval()
    out = {"val": {}, "test": {}}
    with torch.no_grad():
        eta_all = {p: model(X[p])[:, 0].cpu().numpy().astype(float) for p in ("train", "val", "test")}
    eta_tr = _split_by_cohort(pan, "train", eta_all["train"])
    for c in pan:
        tr = pan[c]["train"]; tt, ee = tr["time"].astype(float), tr["event"]
        et = eta_tr[c]; mx = et.max(); ex = np.exp(et - mx)
        ut = np.unique(tt[ee == 1])
        H0 = np.cumsum([((tt == u) & (ee == 1)).sum() / ex[tt >= u].sum() for u in ut])
        Hg = np.concatenate([[0.0], H0])[np.searchsorted(ut, pan[c]["grid"], side="right")]
        for p in ("val", "test"):
            eta = _split_by_cohort(pan, p, eta_all[p])[c] - mx
            out[p][c] = np.exp(-np.outer(np.exp(eta), Hg))
    return out

PAN_DEFAULTS = {
    "pan_cfg": {"n_bins": 20, "d": 32, "hidden": 64, "dropout": 0.2, "lr": 1e-3, "wd": 1e-4, "batch": 512,
                "max_epochs": 300, "patience": 30, "ckpt_every": 10, "warmup": 20, "ramp": 20, "lam_lin": 1e-3},
    "pan_variants": {
        "pan":         {"anchor": False, "deep": True, "offset": False, "lam_xcal": 0.0, "lam_brier": 0.0},
        "pan_anchor":  {"anchor": True,  "deep": True, "offset": False, "lam_xcal": 0.0, "lam_brier": 0.0},
        "pan_off":     {"anchor": False, "deep": True, "offset": True,  "lam_xcal": 0.0, "lam_brier": 0.0},
        "pan_off_cal": {"anchor": False, "deep": True, "offset": True,  "lam_xcal": 20.0, "lam_brier": 1.0},
    },
    "main_model": "pan_anchor",
    "n_seeds": 5,
    "pooled_baselines": ["pool_cox_clinical", "pool_cox_en", "pool_rsf", "pool_deepsurv"],
    "lc_fractions": [0.25, 0.5, 0.75, 1.0],
    "lc_percohort": ["cox_en", "rsf", "deepsurv"],
    "lc_pooled": ["pool_cox_en", "pool_rsf", "pool_deepsurv", "pan_anchor"],
    "cv_repeats": 4,
    "rep_percohort": ["cox_clinical", "cox_en", "rsf", "deepsurv"],
    "rep_pooled": ["pool_cox_en", "pool_rsf", "pool_deepsurv", "pan_anchor"],
}

def extend_config(proj):
    """Adds the new keys to the frozen config.json without changing any existing value."""
    path = os.path.join(proj, "config.json")
    C = L.load_json(path)
    assert C is not None, "config.json not found - run the Data notebook first."
    added = [k for k in PAN_DEFAULTS if k not in C]
    for k in added:
        C[k] = PAN_DEFAULTS[k]
    if added:
        L.atomic_json(path, C)
    return C, added

def seed_name(base, s):
    return base if s == 0 else f"{base}_s{s}"

def multi_done(proj, cohorts, method, k):
    return all(L.unit_done(L.unit_paths(proj, c, method, k)) for c in cohorts)

def save_multi(proj, pan, method, k, S_val, S_test, extra):
    """One unit per cohort; JSON written last for each (the 'done' marker)."""
    recs = {}
    for c in pan:
        p = L.unit_paths(proj, c, method, k)
        if L.unit_done(p):
            continue
        recs[c] = L.save_unit(p, pan[c], S_val[c], S_test[c], {**extra, "cohort": c, "method": method, "fold": k,
                                                               "n_train": int(len(pan[c]["train"]["time"]))})
    return recs

def run_pan_unit(proj, pan, method, variant_cfg, k, seed, C, device, log):
    ck = os.path.join(proj, "ckpt", "PAN", method, f"fold{k}.pt")
    cfg = {**C["pan_cfg"], **variant_cfg, "seed": seed}
    model, cuts, state = train_pan(pan, cfg, ck, device, log)
    Sv, St = predict_pan(model, pan, cuts, "val", device), predict_pan(model, pan, cuts, "test", device)
    save_multi(proj, pan, method, k, Sv, St, {"cfg": cfg, "epochs": state["epoch"],
                                              "n_train_pooled": int(sum(len(pan[c]["train"]["time"]) for c in pan))})
    if os.path.exists(ck):
        os.remove(ck)

def run_pooled_unit(proj, pan, method, k, seed, C, device, log, name=None):
    name = name or method
    if method == "pool_deepsurv":
        ck = os.path.join(proj, "ckpt", "PAN", name, f"fold{k}.pt")
        out = fit_pooled_deepsurv(pan, {**C["deep_cfg"], "seed": seed}, ck, device, log)
        if os.path.exists(ck):
            os.remove(ck)
    else:
        out = fit_pooled_baseline(method, pan, seed)
    save_multi(proj, pan, name, k, out["val"], out["test"],
               {"n_train_pooled": int(sum(len(pan[c]["train"]["time"]) for c in pan))})

def make_ensemble(proj, cohorts, base, n_seeds, k, ens_name):
    """Average survival curves of the seed runs (all must exist). Returns True if saved/already done."""
    if multi_done(proj, cohorts, ens_name, k):
        return True
    names = [seed_name(base, s) for s in range(n_seeds)]
    if not all(multi_done(proj, cohorts, n, k) for n in names):
        return False
    pan = pan_fold_data(proj, cohorts, k, offset=False)
    Sv, St = {}, {}
    for c in cohorts:
        zs = [L.load_npz(L.unit_paths(proj, c, n, k)["npz"]) for n in names]
        Sv[c] = np.mean([z["S_val"] for z in zs], 0)
        St[c] = np.mean([z["S_test"] for z in zs], 0)
    save_multi(proj, pan, ens_name, k, Sv, St, {"members": names})
    return True

def run_percohort_unit(proj, coh, base_method, name, k, C, device, log, rep=0, frac=1.0, sub_seed=0):
    """Per-cohort baseline (cox_clinical/cox_en/rsf/gbsa/deepsurv/deephit) under a given repeat/fraction."""
    p = L.unit_paths(proj, coh, name, k)
    if L.unit_done(p):
        return
    fd, _ = cohort_fold_data(proj, coh, k, rep, frac, sub_seed)
    seed = C["seed"] + k + 1000 * rep
    if base_method in ("deepsurv", "deephit"):
        out = L.train_deep_baseline(base_method, fd, {**C["deep_cfg"], "seed": seed}, p["ckpt"], device, log)
    else:
        out = L.fit_sksurv_baseline(base_method, fd, seed)
    L.save_unit(p, fd, out["val"], out["test"], {"cohort": coh, "method": name, "fold": k, "rep": rep,
                                                 "frac": frac, "n_train": int(len(fd["train"]["time"]))})
