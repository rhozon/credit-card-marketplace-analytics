// The page's calculations (site/sim.js) must match the Python (ccm/approval.py, recommend.py, experiment.py).
// Reference values: python -m tests.make_js_reference
const M = require('../site/sim.js');
const R = require('./js_reference.json');
let bad = 0, total = 0;
function eq(name, js, py, tol) { total++; if (!(Math.abs(js - py) <= tol * Math.max(1, Math.abs(py)))) { bad++; console.log('DIFF', name, js, py); } }
for (const c of R.odds) {
  const x = Object.assign({}, c.in, {has_card: c.in.has_card === 1, maxed: c.in.maxed === 1, late30: c.in.late30 === 1});
  eq('raw ' + c.in.band, M.rawOdds(x, R.model.coef), c.raw, 1e-9);
  eq('iso ' + c.in.band, M.odds(x, R.model), c.iso, 1e-9);
}
for (const c of R.value) {
  const v = M.annualValue(c.card, c.in[0], c.in[1], c.in[2], c.in[3]);
  eq('value ' + c.card.id + c.in, v.value, c.value, 1e-9);
  eq('ev ' + c.card.id + c.in, M.ev(v.value, 0.7, 25), c.ev, 1e-9);
}
for (const c of R.n) { total++; const n = M.nTotal(c.in[0], c.in[1], 0.05, 0.8, c.in[2], c.in[3]); if (Math.abs(n - c.n) > 1) { bad++; console.log('N', c.in, n, c.n); } }
for (const c of R.msprt) eq('msprt ' + c.in, M.msprt(c.in[0], c.in[1], c.in[2]), c.lam, 1e-9);
console.log(total, 'checks,', bad, 'mismatches');
process.exit(bad ? 1 : 0);
