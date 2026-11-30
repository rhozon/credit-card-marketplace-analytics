"""Run the modules and write results/*.json.

python -m ccm.cli sce          funnel, metrics SQL, segments, approval model, selection, beliefs
python -m ccm.cli recommend    expected-value ranking and the regret study
python -m ccm.cli history      the seven semesters of card terms, July 2022 to December 2025
python -m ccm.cli experiment   Criteo and Hillstrom readings
python -m ccm.cli all
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from . import approval, experiment as E, history, legacy, metrics_sql, recommend, sce, tccp
from .sce import DATA

warnings.filterwarnings("ignore")
OUT = Path("results")
OUT.mkdir(exist_ok=True)


def dump(name: str, obj) -> None:
    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items() if not str(k).startswith("_")}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (np.floating, float)):
            return None if not np.isfinite(o) else round(float(o), 6)
        if isinstance(o, np.integer):
            return int(o)
        return o
    (OUT / f"{name}.json").write_text(json.dumps(clean(obj), indent=1))


def fred(series: str) -> list[dict]:
    p = DATA / f"fred_{series}.csv"
    if not p.exists():
        return []
    f = pd.read_csv(p)
    f.columns = ["date", "value"]
    f = f[f.date >= "2013-01-01"]
    return [{"date": d, "value": float(v)} for d, v in zip(f.date, pd.to_numeric(f.value, errors="coerce")) if np.isfinite(v)]


def run_sce() -> dict:
    t = time.time()
    d = sce.load()
    res = {"n": len(d), "n_people": int(d.userid.nunique()), "waves": [int(d.wave.min()), int(d.wave.max())]}
    res["funnel_wave"] = sce.funnel_by_wave(d).to_dict("records")
    res["funnel_band"] = sce.funnel_by_band(d).to_dict("records")
    res["sql_metrics"] = metrics_sql.run(d)
    res["sloos"] = fred("DRTSCLCC")
    res["apr"] = fred("TERMCBCCINTNS")
    res["apr_all"] = fred("TERMCBCCALLNS")
    # segments
    X = sce.segment_matrix(d).values
    fits = {k: sce.latent_classes(X, k, seed=1) for k in range(2, 7)}
    bics = {k: sce.bic(f[3], k, X.shape[1], len(X)) for k, f in fits.items()}
    k = 5 if bics[5] <= bics[4] * 1.002 else min(bics, key=bics.get)
    pi, th, r, ll = fits[k]
    cls = r.argmax(axis=1)
    segs = []
    for j in np.argsort(-pi):
        theta = dict(zip(sce.SEG_COLS, map(float, th[j])))
        mk = cls == j
        app = mk & (d.applied_card.values == 1)
        segs.append({"name": sce.name_segment(theta), "share": float(pi[j]), "theta": theta,
                     "approval": float(np.nanmean(d.approved.values[app])) if app.any() else None})
    res["segments"] = {"k": k, "bic": {str(a): float(b) for a, b in bics.items()}, "classes": segs}
    # approval
    m = approval.fit_all(d)
    h2 = approval.heckman(d)
    mle = approval.heckman_mle(d, h2)
    res["approval"] = m
    res["selection"] = {"two_step": {k: v for k, v in h2.items() if k != "_models"}, "mle": mle}
    res["discouraged"] = approval.discouraged_counterfactual(d, h2, mle)
    res["beliefs"] = approval.beliefs(d, m["_fitted"]["app"], m["_fitted"]["iso"])
    # profiles for the recommendation study: real respondents (band, card balance) with their model odds
    pr = d[d.N22.notna() & d.score_band.isin(approval.BANDS[:6])].sample(3000, random_state=0)
    pr = pr.assign(p=m["_fitted"]["iso"].predict(m["_fitted"]["app"].predict(approval.app_design(pr))))
    (OUT / "profiles.parquet").parent.mkdir(exist_ok=True)
    pr[["score_band", "card_balance", "p"]].to_parquet(OUT / "profiles.parquet")
    log_mlflow(m)
    res["seconds"] = time.time() - t
    dump("sce", res)
    return res


def log_mlflow(m: dict) -> None:
    try:
        import mlflow
    except ImportError:
        return
    import os
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    uri = os.environ.get("CCM_MLFLOW", f"sqlite:///{(DATA / 'mlflow.db').as_posix()}")
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment("card-approval-odds")
    with mlflow.start_run(run_name="app_logit_isotonic"):
        mlflow.log_params({"train_end": approval.TRAIN_END, "valid_end": approval.VALID_END, "features": ",".join(approval.APP_NAMES)})
        t = m["models"]["app_logit"]["test_isotonic"]
        mlflow.log_metrics({"test_auc": t["auc"], "test_brier": t["brier"], "test_ece": t["ece"], "cal_slope": t["cal_slope"]})
        mlflow.log_dict({"coef": m["app_model"]["coef"], "names": m["app_model"]["names"], "iso_x": m["app_model"]["iso_x"],
                         "iso_y": m["app_model"]["iso_y"]}, "app_model.json")


def _profiles() -> list[dict]:
    """The 3,000 survey profiles of the regret study, with spend and carried balance drawn once (seed 0)."""
    pr = pd.read_parquet(OUT / "profiles.parquet")
    rng = np.random.default_rng(0)
    return [{"band": b, "revolving": float(min(bal, 20_000)) * rng.uniform(0.3, 1.0) if bal > 0 else 0.0,
             "spend": float(rng.choice([500, 1000, 2000, 4000])), "p": float(p)}
            for b, bal, p in zip(pr.score_band, pr.card_balance.fillna(0), pr.p)]


def run_recommend() -> dict:
    t = time.time()
    cat = tccp.to_cards(tccp.load(DATA / tccp.FILE))
    cards = cat["cards"]
    profiles = _profiles()
    res = {"cards": cards,
           "catalog": {"source": tccp.FILE, "period": tccp.PERIOD, "n_plans": cat["n_plans"], "excluded": cat["excluded"]}
                      | tccp.summary(cards),
           "tier_of": recommend.TIER_OF, "reward_rate": recommend.REWARD_RATE,
           "regret": {str(c): recommend.regret_study(profiles, cards, c) for c in (0, 25, 100)},
           "regret_reward_rate": {str(r): recommend.regret_study(profiles, cards, 25, r) for r in (0.0, 0.02)}}
    ex = []
    for band, p in ((">760", 0.97), ("680-719", 0.83), ("<620", 0.40)):
        ex.append({"band": band, "p": p, "n_eligible": len(recommend.eligible(cards, band)),
                   "rank": recommend.rank(cards, band, 1500, 3000, p, 25)[:5]})
    res["examples"] = ex
    res["seconds"] = time.time() - t
    dump("recommend", res)
    return res


def run_history() -> dict:
    """Every semester of the survey through the same loader, ranking and profiles (ccm/history.py)."""
    t = time.time()
    profiles = _profiles()
    fred = {s: pd.read_csv(DATA / f"fred_{s}.csv", index_col=0, parse_dates=True).iloc[:, 0]
            for s in ("TERMCBCCALLNS", "TERMCBCCINTNS")}
    sem, cats, bests = [], [], []
    for label, start, end, f in history.SEMESTERS:
        cat = tccp.to_cards(tccp.load(DATA / f))
        cards = cat["cards"]
        rs = recommend.regret_study(profiles, cards, 25, keep_best=True)
        by_id = {c["id"]: c for c in cards}
        sem.append({"label": label, "start": start, "end": end, "file": f, "n_plans": cat["n_plans"], "excluded": cat["excluded"]}
                   | tccp.summary(cards)
                   | {"regret": {k: rs[k] for k in recommend.RULES}, "share_not_apply": rs["share_not_apply"], "n_profiles": rs["n_profiles"],
                      "n_distinct_best_cards": rs["n_distinct_best_cards"],
                      "top_best": [{"issuer": by_id[i]["issuer"], "name": by_id[i]["name"], "n": n} for i, n in rs["top_best"][:3]],
                      "fred": {s: history.value_at(v, end) for s, v in fred.items()}})
        cats.append(cards)
        bests.append(rs["best"])
    for i in range(len(cats) - 1):
        sem[i]["best_still_offered_next"] = history.still_offered(bests[i], cats[i], cats[i + 1])
    matched = {}
    for tier in ("poor", "good", "great"):
        steps = [None] + [history.matched_change(cats[i - 1], cats[i], tier) for i in range(1, len(cats))]
        matched[tier] = {"steps": steps,
                         "cum_median": history.chain([None] + [s["median"] for s in steps[1:]]),
                         "cum_mean": history.chain([None] + [s["mean"] for s in steps[1:]])}
    # the earlier survey, 1990 to 2022: one plan per institution, read beside the new one, not chained to it
    old = legacy.load(DATA / legacy.FILE)
    old_sem = [s | {"fred_all": history.value_at(fred["TERMCBCCALLNS"], s["date"])} for s in legacy.by_semester(old)]
    res = {"semesters": sem, "matched": matched,
           "legacy": {"file": legacy.FILE, "semesters": old_sem, "same_plan": legacy.same_plan(old),
                      "n_rows": int(len(old)), "swapped_fee_grace": list(legacy.SWAPPED_FEE_GRACE)},
           "seconds": time.time() - t}
    dump("history", res)
    return res


def run_experiment() -> dict:
    t0 = time.time()
    pq = DATA / "criteo.parquet"
    c = pd.read_parquet(pq) if pq.exists() else E.load_criteo()
    res = {"criteo": {"n": len(c)}}
    cr = res["criteo"]
    cr["srm"] = E.srm(int(c.treatment.sum()), int((1 - c.treatment).sum()), 0.85)
    ctrl = c[c.treatment == 0]
    rng = np.random.default_rng(0)
    g = rng.integers(0, 2, len(ctrl))
    cr["aa"] = {m: E.diff_means(ctrl[m].values, g) for m in ("visit", "conversion")}
    cr["balance"] = E.balance(c, E.FEATS)
    cr["predictability"] = E.treatment_predictability(c, E.FEATS)
    cr["effects"] = {m: E.diff_means(c[m].values, c.treatment.values) for m in ("visit", "conversion", "exposure")}
    cr["conv_per_visit"] = E.ratio_delta(c.conversion.values, c.visit.values, c.treatment.values)
    cr["cuped"] = {m: E.cuped(c[m].values, c.treatment.values, c[E.FEATS].values) for m in ("visit", "conversion")}
    # CUPED inside the control group (A/A split): pure variance reduction, no imbalance to correct
    cr["cuped_aa"] = {m: E.cuped(ctrl[m].values, g, ctrl[E.FEATS].values)["adjusted"]["var_reduction"] for m in ("visit", "conversion")}
    cr["holm"] = E.holm({m: cr["effects"][m]["p"] for m in ("visit", "conversion")} | {"conv_per_visit": cr["conv_per_visit"]["p"]})
    base = float(ctrl.visit.mean())
    cr["power_visit"] = {"base": base, "var_reduction": cr["cuped_aa"]["visit"],
                         "rows": [{"mde_rel": r, "n_total": E.n_per_arm(base, base * r, share_t=0.5),
                                   "n_total_cuped": E.n_per_arm(base, base * r, share_t=0.5, var_reduction=cr["cuped_aa"]["visit"])}
                                  for r in (0.01, 0.02, 0.05, 0.1, 0.2)]}
    sub = ctrl.visit.values[rng.permutation(len(ctrl))[:400_000]]
    cr["peeking"] = E.peeking_sim(sub, reps=300)
    s1m = c.sample(1_000_000, random_state=2)
    cr["sequential"] = E.sequential_on_real(s1m.visit.values[:200_000], s1m.treatment.values[:200_000], looks=40)
    # heterogeneous effects on a 600k sample, scored on a held-out 200k
    s = c.sample(600_000, random_state=3)
    tr, te = s.iloc[:400_000], s.iloc[400_000:]
    Xtr, ytr, ttr = tr[E.FEATS].values, tr.visit.values, tr.treatment.values
    hte = {}
    for name, fit in (("x_learner", E.x_learner), ("dr_learner", E.dr_learner)):
        f = fit(Xtr, ytr, ttr, 0.85)
        sc = f(te[E.FEATS].values)
        hte[name] = {"qini": E.qini(sc, te.visit.values, te.treatment.values), "policy": E.policy_value(sc, te.visit.values, te.treatment.values)}
    hte["random"] = {"policy": E.policy_value(rng.permutation(len(te)).astype(float), te.visit.values, te.treatment.values)}
    cr["hte"] = hte
    res["hillstrom"] = run_hillstrom()
    res["seconds"] = time.time() - t0
    dump("experiment", res)
    return res


def run_hillstrom() -> dict:
    h = E.load_hillstrom()
    h["spend_w"] = h.spend.clip(upper=h.spend[h.spend > 0].quantile(0.99))
    pre = pd.get_dummies(h[["recency", "history", "mens", "womens", "newbie", "zip_code", "channel"]], drop_first=True).astype(float).values
    arms = {"Mens E-Mail": "mens", "Womens E-Mail": "womens"}
    out = {"n": len(h), "arms": h.segment.value_counts().to_dict()}
    n_arm = h.segment.value_counts()
    chi = E.stats.chisquare(n_arm.values)
    out["srm"] = {"chi2": float(chi.statistic), "p": float(chi.pvalue)}
    pvals, res = {}, {}
    for arm, key in arms.items():
        sub = h[h.segment.isin([arm, "No E-Mail"])]
        t = (sub.segment == arm).astype(int).values
        Xp = pre[sub.index]
        r = {}
        for m in ("visit", "conversion", "spend", "spend_w"):
            cu = E.cuped(sub[m].values, t, Xp)
            r[m] = cu
            if m != "spend":
                pvals[f"{key}:{m}"] = cu["adjusted"]["p"]
        res[key] = r
    out["effects"] = res
    out["holm"] = E.holm(pvals)
    out["n_tests"] = len(pvals)
    return out


def main(argv=None):
    cmd = (argv or sys.argv[1:] or ["all"])[0]
    if cmd in ("sce", "all"):
        run_sce()
    if cmd in ("recommend", "all"):
        run_recommend()
    if cmd in ("history", "all"):
        run_history()
    if cmd in ("experiment", "all"):
        run_experiment()


if __name__ == "__main__":
    main()
