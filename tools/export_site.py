"""Collect results/*.json into the page's data file: python tools/export_site.py site"""
import json
import sys
from pathlib import Path

R = Path("results")
out = Path(sys.argv[1] if len(sys.argv) > 1 else "site")
out.mkdir(exist_ok=True)
s = json.loads((R / "sce.json").read_text())
e = json.loads((R / "experiment.json").read_text())
rc = json.loads((R / "recommend.json").read_text())
hi = json.loads((R / "history.json").read_text())
a = s["approval"]
d = {
    "approval": {"model": a["app_model"], "bands": a["bands"], "metrics": {k: v["test_isotonic"] for k, v in a["models"].items()}},
    "cards": [{k: v for k, v in c.items() if k != "top25"} for c in rc["cards"]],
    "catalog": {k: rc["catalog"][k] for k in ("period", "n_plans", "n_cards", "n_issuers")},
    "sce": {k: s[k] for k in ("funnel_wave", "funnel_band", "segments", "sloos")} | {"beliefs": {"table": s["beliefs"]["table"]}},
    "experiment": {k: e["criteo"][k] for k in ("srm", "aa", "balance", "predictability", "effects", "cuped", "peeking", "sequential", "hte")}
                  | {"power": {"base": e["criteo"]["power_visit"]["base"], "var_reduction": e["criteo"]["power_visit"]["var_reduction"]}},
    "hillstrom": {"effects": e["hillstrom"]["effects"], "holm": e["hillstrom"]["holm"]},
    "history": {
        "semesters": [{"label": x["label"], "n_plans": x["n_plans"], "n_cards": x["n_cards"], "n_issuers": x["n_issuers"],
                       "apr": {t: x["tiers"][t]["apr_median"] for t in ("poor", "good", "great")},
                       "share_intro": x["share_intro"], "share_fee": x["share_fee"],
                       "regret_lowest_apr": x["regret"]["lowest_apr"]["mean_regret"], "share_not_apply": x["share_not_apply"],
                       "best": x["top_best"][0] | {"share": x["top_best"][0]["n"] / x["n_profiles"]} if x["top_best"] else None,
                       "still_next": x.get("best_still_offered_next"), "fred_int": x["fred"]["TERMCBCCINTNS"]}
                      for x in hi["semesters"]],
        "matched": {t: {"cum": m["cum_median"], "n": [st["n"] if st else None for st in m["steps"]]} for t, m in hi["matched"].items()},
        "legacy": {"semesters": [{k: x[k] for k in ("label", "n_plans", "apr_median", "share_variable", "share_annual_fee", "fred_all")}
                                 for x in hi["legacy"]["semesters"]],
                   "same_plan": hi["legacy"]["same_plan"]},
    },
}
for k in ("x_learner", "dr_learner"):
    d["experiment"]["hte"][k]["qini"].pop("qini_coef", None)
(out / "data.json").write_text(json.dumps(d, separators=(",", ":")))
print({k: len(json.dumps(v)) for k, v in d.items()})
