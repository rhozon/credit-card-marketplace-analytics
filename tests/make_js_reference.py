"""Write tests/js_reference.json: inputs and Python results of the functions the page ports to JS.
python -m tests.make_js_reference (after python -m ccm.cli sce, which fits the app model)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ccm import approval, experiment as E, recommend

ROOT = Path(__file__).resolve().parents[1]
mdl = json.loads((ROOT / "results" / "sce.json").read_text())["approval"]["app_model"]
coef = np.array(mdl["coef"])
iso_x, iso_y = np.array(mdl["iso_x"]), np.array(mdl["iso_y"])

profiles = [
    {"band": "680-719", "has_card": 1, "maxed": 0, "late30": 0, "able2000": 0.8, "balance": 2500, "other_apps": 0},
    {"band": "<620", "has_card": 1, "maxed": 1, "late30": 1, "able2000": 0.1, "balance": 9000, "other_apps": 2},
    {"band": ">760", "has_card": 1, "maxed": 0, "late30": 0, "able2000": 1.0, "balance": 0, "other_apps": 0},
    {"band": "don't know", "has_card": 0, "maxed": 0, "late30": 0, "able2000": 0.5, "balance": 5000, "other_apps": 1},
    {"band": "620-679", "has_card": 1, "maxed": 0, "late30": 1, "able2000": 0.3, "balance": 250000, "other_apps": 6},
]


def py_odds(p):
    df = pd.DataFrame([{"score_band": p["band"], "N1_1_f": p["has_card"], "N3_f": p["maxed"], "N15_f": p["late30"], "able2000": p["able2000"],
                        "log_balance": np.log1p(min(max(p["balance"], 0), 200_000)) if p["has_card"] else 0.0, "n_other_apps": p["other_apps"]}])
    raw = 1 / (1 + np.exp(-(approval.app_design(df) @ coef)))
    iso = np.interp(np.clip(raw, iso_x[0], iso_x[-1]), iso_x, iso_y)
    return float(raw[0]), float(iso[0])


out = {"model": mdl, "odds": [], "value": [], "n": [], "msprt": []}
for p in profiles:
    r, i = py_odds(p)
    out["odds"].append({"in": p, "raw": r, "iso": i})
# real plans (results/recommend.json): every 9th card, plus every card with a transfer offer among the first 120
cards = json.loads((ROOT / "results" / "recommend.json").read_text())["cards"]
sample = [c for i, c in enumerate(cards) if i % 9 == 0 or (i < 120 and c["bt_months"] > 0)]
for c in sample:
    for band, spend, rev, rr in ((">760", 1500, 0, 0.01), ("<620", 500, 3000, 0.02), ("680-719", 2000, 1200, 0.01), ("720-760", 800, 60, 0.0)):
        if recommend.card_apr(c, band) is None:
            continue
        v = recommend.annual_value(c, band, spend, rev, rr)
        out["value"].append({"card": c, "in": [band, spend, rev, rr], "value": v["value"], "ev": recommend.expected_value(v["value"], 0.7, 25)})
for base, mde, sh, vr in ((0.038, 0.0019, 0.5, 0.0), (0.038, 0.0038, 0.85, 0.25), (0.1, 0.01, 0.5, 0.3)):
    out["n"].append({"in": [base, mde, sh, vr], "n": E.n_per_arm(base, mde, share_t=sh, var_reduction=vr)})
for d, v, t in ((0.001, 1e-6, 1e-5), (0.0, 4e-6, 2e-6), (0.003, 2e-7, 1.4e-5)):
    out["msprt"].append({"in": [d, v, t], "lam": float(E.msprt_lambda(d, v, t))})
Path(__file__).with_name("js_reference.json").write_text(json.dumps(out, indent=1))
print("ok")
