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
a = s["approval"]
d = {
    "approval": {"model": a["app_model"], "bands": a["bands"], "metrics": {k: v["test_isotonic"] for k, v in a["models"].items()}},
    "cards": [{k: v for k, v in c.items() if k != "top25"} for c in rc["cards"]],
    "catalog": {k: rc["catalog"][k] for k in ("period", "n_plans", "n_cards", "n_issuers")},
    "sce": {k: s[k] for k in ("funnel_wave", "funnel_band", "segments", "sloos")} | {"beliefs": {"table": s["beliefs"]["table"]}},
    "experiment": {k: e["criteo"][k] for k in ("srm", "aa", "balance", "predictability", "effects", "cuped", "peeking", "sequential", "hte")}
                  | {"power": {"base": e["criteo"]["power_visit"]["base"], "var_reduction": e["criteo"]["power_visit"]["var_reduction"]}},
    "hillstrom": {"effects": e["hillstrom"]["effects"], "holm": e["hillstrom"]["holm"]},
}
for k in ("x_learner", "dr_learner"):
    d["experiment"]["hte"][k]["qini"].pop("qini_coef", None)
(out / "data.json").write_text(json.dumps(d, separators=(",", ":")))
print({k: len(json.dumps(v)) for k, v in d.items()})
