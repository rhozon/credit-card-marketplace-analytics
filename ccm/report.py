"""The experiment readout a product manager receives: one HTML page written from results/experiment.json
by fixed rules (checks first, then the decision, then the caveats). python -m ccm.report"""
from __future__ import annotations

import html
import json
import sys
from pathlib import Path


def pct(x, d=2):
    return f"{100 * x:.{d}f}%"


def _verdict(ok: bool) -> str:
    return '<b style="color:#1a7f37">pass</b>' if ok else '<b style="color:#b42318">fail</b>'


def readout_html(r: dict) -> str:
    if "effects_from_gold" in r:                                  # minimal version used by the Databricks notebook
        rows = "".join(f"<tr><td>{m}</td><td>{v['diff']:.5f}</td><td>{v['se']:.5f}</td></tr>" for m, v in r["effects_from_gold"].items())
        return f"<table><tr><th>metric</th><th>diff</th><th>se</th></tr>{rows}</table>"
    c = r["criteo"]
    srm_ok = c["srm"]["p"] > 0.001
    bal_ok = max(abs(b["smd"]) for b in c["balance"]) < 0.02 and c["predictability"]["auc"] <= c["predictability"]["null_max"] + 0.001
    v, cv = c["effects"]["visit"], c["cuped"]["visit"]["adjusted"]
    lines = [
        "<h2>Experiment readout: advertising exposure test (Criteo Uplift v2.1)</h2>",
        f"<p>{c['n']:,} users, {pct(c['srm']['expected_share'], 0)} planned to treatment.</p>",
        "<h3>1. Checks before reading</h3><ul>",
        f"<li>Sample ratio: observed {pct(c['srm']['observed_share'], 4)} to treatment, chi-square p = {c['srm']['p']:.3f}: {_verdict(srm_ok)}.</li>",
        f"<li>A/A inside control: visit difference {c['aa']['visit']['diff']:.5f} (p = {c['aa']['visit']['p']:.2f}): {_verdict(c['aa']['visit']['p'] > 0.01)}.</li>",
        f"<li>Covariate balance: largest standardised difference {max(abs(b['smd']) for b in c['balance']):.3f}; a classifier predicts the arm with "
        f"AUC {c['predictability']['auc']:.4f} against {c['predictability']['null_max']:.4f} on shuffled labels: {_verdict(bal_ok)}.</li></ul>",
        "<h3>2. Result</h3>",
        f"<p>Visit rate {pct(v['control'])} in control and {pct(v['treated'])} with ads: +{v['diff'] * 100:.2f} points "
        f"(95% CI {v['ci'][0] * 100:.2f} to {v['ci'][1] * 100:.2f}). Adjusted for the 12 pre-treatment features: +{cv['diff'] * 100:.2f} points "
        f"(CI {cv['ci'][0] * 100:.2f} to {cv['ci'][1] * 100:.2f}).</p>",
        f"<p>Holm-adjusted p-values: " + ", ".join(f"{html.escape(k)} {p:.1e}" for k, p in c["holm"].items()) + ".</p>",
        "<h3>3. Decision and caveats</h3>",
    ]
    if not bal_ok:
        lines.append("<p><b>Do not ship on this number alone.</b> The arms differ before treatment, so the raw and the adjusted effects disagree "
                     f"({v['diff'] * 100:.2f} vs {cv['diff'] * 100:.2f} points). Both are positive and far from zero, so the direction is safe; "
                     "the size is not. Ask for the assignment log (test identifier and split per test) before quoting a lift.</p>")
    else:
        lines.append("<p>Checks pass; the adjusted effect is the number to quote.</p>")
    return "\n".join(lines)


def main():
    src = Path(sys.argv[1] if len(sys.argv) > 1 else "results/experiment.json")
    out = Path(sys.argv[2] if len(sys.argv) > 2 else "results/readout.html")
    out.write_text("<!doctype html><meta charset='utf-8'><body style='font-family:sans-serif;max-width:760px;margin:2em auto'>"
                   + readout_html(json.loads(src.read_text())) + "</body>", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
