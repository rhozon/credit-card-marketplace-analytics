/* Interactive part of the credit card marketplace case. Plain JavaScript + Chart.js, from data.json
   (python -m ccm.cli all; python tools/export_site.py site). The approval odds, card value, sample size
   and mSPRT functions are ports of ccm/approval.py, ccm/recommend.py and ccm/experiment.py, checked
   against them in CI (tests/check_js.js). */
(function () {
  'use strict';
  var M = {};
  function erfc(x) {
    var z = Math.abs(x), t = 1 / (1 + 0.5 * z);
    var r = t * Math.exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
    return x >= 0 ? r : 2 - r;
  }
  M.ncdf = function (x) { return 0.5 * erfc(-x / Math.SQRT2); };
  M.nppf = function (p) { var lo = -40, hi = 40; for (var i = 0; i < 200; i++) { var m = (lo + hi) / 2; if (M.ncdf(m) < p) lo = m; else hi = m; } return (lo + hi) / 2; };
  var BANDS = ['<620', '620-679', '680-719', '720-760', "don't know"];
  // x: {band, has_card, maxed, late30, able2000 (0-1), balance ($), other_apps}
  M.design = function (x) {
    var b = BANDS.map(function (k) { return x.band === k ? 1 : 0; });
    var bal = x.has_card ? Math.min(Math.max(x.balance, 0), 200000) : 0;
    return [1].concat(b, [x.has_card ? 1 : 0, x.maxed ? 1 : 0, x.late30 ? 1 : 0, x.able2000, Math.log1p(bal), x.other_apps]);
  };
  M.rawOdds = function (x, coef) {
    var d = M.design(x), s = 0;
    for (var i = 0; i < d.length; i++) s += coef[i] * d[i];
    return 1 / (1 + Math.exp(-s));
  };
  M.iso = function (p, xs, ys) {                       // sklearn IsotonicRegression.predict: clip, then linear interpolation
    if (p <= xs[0]) return ys[0];
    if (p >= xs[xs.length - 1]) return ys[ys.length - 1];
    var i = 1; while (xs[i] < p) i++;
    var x0 = xs[i - 1], x1 = xs[i];
    if (x1 === x0) return ys[i];
    return ys[i - 1] + (ys[i] - ys[i - 1]) * (p - x0) / (x1 - x0);
  };
  M.odds = function (x, mdl) { return M.iso(M.rawOdds(x, mdl.coef), mdl.iso_x, mdl.iso_y); };
  // real plans (CFPB Terms of Credit Card Plans); port of ccm/recommend.py
  var TIER_OF = {'>760': 'great', '720-760': 'great', '680-719': 'good', '620-679': 'good', '<620': 'poor', "don't know": 'good'};
  M.tier = function (band) { return TIER_OF[band] || 'good'; };
  M.cardApr = function (card, band) { var a = card.apr[M.tier(band)]; return a == null ? null : a; };
  M.revolvingCost = function (card, apr, rev) {
    var m = Math.min(card.intro_months || 0, 12);
    var ia = card.intro_apr != null ? card.intro_apr : apr;
    var purchase = rev * (ia * m + apr * (12 - m)) / 12;
    if (card.bt_apr != null && (card.bt_months || 0) > 0 && rev > 0) {
      var mb = Math.min(card.bt_months, 12);
      var fee = Math.max((card.bt_fee || 0) * rev, card.bt_fee_min || 0);
      var transfer = rev * (card.bt_apr * mb + apr * (12 - mb)) / 12;
      if (transfer + fee < purchase) return [transfer, fee];
    }
    return [purchase, 0];
  };
  M.annualValue = function (card, band, spend, revolving, rewardRate) {
    var apr = M.cardApr(card, band);
    var rewards = card.rewards && card.rewards.length ? rewardRate * 12 * spend : 0;
    var c = M.revolvingCost(card, apr, revolving);
    return {rewards: rewards, fee: card.annual_fee, interest: c[0], bt_fee: c[1], apr: apr, value: rewards - card.annual_fee - c[0] - c[1]};
  };
  M.ev = function (value, p, denial) { return p * value - (1 - p) * denial; };
  M.nTotal = function (base, mdeAbs, alpha, power, shareT, vr) {
    var za = M.nppf(1 - alpha / 2), zb = M.nppf(power), p1 = base + mdeAbs;
    var v = base * (1 - base) / (1 - shareT) + p1 * (1 - p1) / shareT;
    return Math.ceil((za + zb) * (za + zb) * v * (1 - vr) / (mdeAbs * mdeAbs));
  };
  M.msprt = function (diff, v, tau2) { return Math.sqrt(v / (v + tau2)) * Math.exp(tau2 * diff * diff / (2 * v * (v + tau2))); };
  if (typeof module !== 'undefined') { module.exports = M; return; }

  var root = document.getElementById('ccm-app');
  if (!root) return;
  var PT = (document.documentElement.lang || '').toLowerCase().indexOf('pt') === 0;
  var T = PT ? {
    tabs: ['Chance de aprovação e cartões', 'Termos dos cartões desde 1990', 'Desenhe o experimento', 'Leia o experimento', 'Funil e coortes'],
    loading: 'Carregando...', band: 'Faixa de score (autodeclarada)', bands: ['abaixo de 620', '620 a 679', '680 a 719', '720 a 760', 'acima de 760', 'não sei'],
    hasCard: 'Já tem cartão', maxed: 'Estourou o limite nos últimos 12 meses', late: 'Atraso acima de 30 dias nos últimos 12 meses',
    able: 'Chance de conseguir US$ 2.000 em um mês (%)', bal: 'Saldo atual nos cartões (US$)', apps: 'Outros pedidos de crédito no ano',
    spend: 'Gasto mensal no cartão (US$)', rev: 'Saldo que fica rotativo (US$)', denial: 'Custo de uma negação (US$)', yes: 'sim', no: 'não',
    odds: 'Chance de aprovação', oddsS: function (b, o, lo, hi) { return 'faixa ' + b + ': no teste 2024 a 2025, ' + o + ' dos pedidos nesta faixa foram aprovados (' + lo + ' a ' + hi + ')'; },
    bandName: {low: 'baixa', medium: 'média', high: 'alta'},
    card: 'Cartão', apr: 'Juro anual', rewards: 'Recompensa', fee: 'Anuidade', interest: 'Juros', value: 'Valor no 1º ano', ev: 'Valor esperado',
    why: 'Por quê', dont: 'Nenhum cartão tem valor esperado positivo para este perfil: a melhor recomendação é não pedir agora.',
    catNote: 'Planos reais, com os termos que os emissores informaram à CFPB para julho a dezembro de 2025 (só planos nacionais; confira os termos atuais com o emissor). A pesquisa não traz a taxa de recompensa: todo cartão que paga recompensa rende a taxa escolhida acima. A chance é a de um pedido genérico de cartão.',
    rr: 'Recompensa suposta nos cartões que pagam (% do gasto)', top: 'Os 10 melhores de',
    elig: function (n, N, t) { return n + ' de ' + N + ' planos são oferecidos à faixa de crédito “' + t + '”'; },
    tierName: {none: 'sem score', poor: '619 ou menos', good: '620 a 719', great: '720 ou mais'},
    intro: function (m, r) { return m + ' meses a ' + r + ' nas compras'; }, btw: function (m, r, f) { return 'transferência: ' + m + ' meses a ' + r + ', tarifa ' + f; },
    base: 'Taxa de visita no controle (%)', mde: 'Menor efeito que importa (% relativo)', alpha: 'Alfa', power: 'Poder', share: 'Parcela no tratamento (%)',
    vr: 'Redução de variância do CUPED (%)', traffic: 'Usuários por dia', need: 'Usuários necessários', days: 'Dias de teste', without: 'sem CUPED',
    srm: 'Divisão observada', srmS: 'qui-quadrado p', aa: 'A/A no controle', bal: 'Balanço das covariáveis', balS: 'maior diferença padronizada',
    pred: 'Prever o braço pelas covariáveis', raw: 'Efeito na visita, sem ajuste', adj: 'Efeito na visita, ajustado', conv: 'Efeito na conversão',
    looks: 'Número de olhadas', fpr: 'Taxa de falso positivo', fixed: 'Teste fixo parado no primeiro p < 0,05', msprt: 'mSPRT (sempre válido)',
    seqT: 'O efeito real ao longo do teste', usersSeen: 'Usuários vistos', fixedCI: 'IC 95% fixo', cs: 'Sequência de confiança', est: 'Estimativa',
    qiniT: 'Curva Qini (visitas incrementais por usuário, amostra de teste)', frac: 'Parcela tratada', rand: 'Aleatório', budget: 'Orçamento', per1000: 'Visitas a mais por 1.000 tratados',
    hill: 'Hillstrom: e-mail contra nenhum e-mail (ajustado, p de Holm)', metric: 'Métrica', arm: 'Braço', effect: 'Efeito', pHolm: 'p (Holm)',
    mens: 'E-mail masculino', womens: 'E-mail feminino', visit: 'visita', conversion: 'conversão', spend_w: 'gasto (winsorizado)',
    funnelT: 'Funil por onda da pesquisa (ponderado)', approval: 'Aprovação entre quem pediu', applied: 'Pediu cartão', disc: 'Desistiu por esperar negação',
    ns: 'North star: aprovados por pessoa com necessidade de crédito', sloos: 'Bancos apertando o crédito de cartão (SLOOS, % líquido, eixo direito)',
    bandT: 'Por faixa de score', segT: 'Segmentos (classes latentes)', share2: 'Parcela', appr: 'Aprovação', belT: 'O que as pessoas acham contra o que acontece',
    belief: 'Chance que a pessoa declara', obs: 'Aprovação observada depois', model: 'Modelo', n: 'n',
    legT: '1990 a 2022: o maior plano de cada instituição (pesquisa anterior da CFPB)', legAprT: 'Juro anual (%)',
    legApr: 'Juro mediano do maior plano de cada instituição', legFred: 'Juro médio pago por todas as contas (FRED)',
    legShareT: 'Parcela dos planos (%)', legVar: 'Juro variável', legFee: 'Com anuidade',
    legM: function (l) { var m = ['jan', 'fev', 'mar', 'abr', 'mai', 'jun', 'jul', 'ago', 'set', 'out', 'nov', 'dez']; return m[+l.slice(5) - 1] + ' ' + l.slice(0, 4); },
    legNote: function (v, nv, f, nf) { return 'Até 2022 cada instituição informava um plano só, o com mais cartões, com um único juro: outro desenho de pesquisa, por isso as duas séries ficam lado a lado e não são emendadas. A pesquisa parou entre julho de 2000 e janeiro de 2001, e julho de 2020 tem só 30 planos (flexibilidade da CFPB na covid). Em janeiro de 2018 a fonte trocou as colunas de anuidade e carência; aqui elas foram destrocadas. No mesmo plano, de uma data para a seguinte, o juro mudou em ' + v + ' das ' + nv + ' comparações de planos de juro variável e em ' + f + ' das ' + nf + ' de juro fixo.'; },
    newT: 'Desde julho de 2022: todos os planos (pesquisa atual)',
    histT: 'Juro do mesmo plano: variação acumulada desde o 2º semestre de 2022 (mediana, pontos percentuais)',
    sem: function (l) { return l.slice(0, 4) + (l.slice(5) === 'H1' ? ' 1º sem.' : ' 2º sem.'); },
    fredInt: 'Juro médio pago por quem financia saldo (FRED, contas com juros)', pp: 'pontos percentuais',
    semester: 'Semestre', plans: 'Planos na pesquisa', ranked: 'Planos ranqueados', issuers: 'Emissores', aprGreat: 'Juro mediano, 720 ou mais',
    introS: 'Com juro de entrada', lowCost: 'Custo de escolher o menor juro (US$/ano)', bestP: 'Melhor plano para mais perfis',
    stillNext: 'Melhor plano ainda na pesquisa seguinte', notApply: 'Melhor não pedir',
    histNote: 'A pesquisa ouve os 25 maiores emissores e ao menos 125 outros, e os outros mudam de um semestre para o outro: a mediana de todos os planos mistura mudança de preço com mudança de quem responde. O gráfico compara só o mesmo plano (mesmo emissor e nome) de um semestre para o seguinte e soma as variações. A linha cinza é o juro médio que as contas pagam, que também muda com os saldos.'
  } : {
    tabs: ['Approval odds and cards', 'Card terms since 1990', 'Design the experiment', 'Read the experiment', 'Funnel and cohorts'],
    loading: 'Loading...', band: 'Credit score band (self-reported)', bands: ['below 620', '620 to 679', '680 to 719', '720 to 760', 'above 760', "don't know"],
    hasCard: 'Already has a card', maxed: 'Maxed out a card in the past 12 months', late: 'Payment 30+ days late in the past 12 months',
    able: 'Chance of raising US$ 2,000 within a month (%)', bal: 'Current card balance (US$)', apps: 'Other credit applications this year',
    spend: 'Monthly card spend (US$)', rev: 'Balance carried month to month (US$)', denial: 'Cost of a denial (US$)', yes: 'yes', no: 'no',
    odds: 'Approval odds', oddsS: function (b, o, lo, hi) { return b + ' band: in the 2024 to 2025 test, ' + o + ' of applications in this band were approved (' + lo + ' to ' + hi + ')'; },
    bandName: {low: 'low', medium: 'medium', high: 'high'},
    card: 'Card', apr: 'APR', rewards: 'Rewards', fee: 'Annual fee', interest: 'Interest', value: 'First-year value', ev: 'Expected value',
    why: 'Why', dont: 'No card has a positive expected value for this profile: the best recommendation is not to apply now.',
    catNote: 'Real plans, with the terms their issuers reported to the CFPB for July to December 2025 (national plans only; check current terms with the issuer). The survey has no reward rates: every card that pays rewards earns the rate set above. The odds are those of a generic card application.',
    rr: 'Assumed reward rate on cards that pay rewards (% of spend)', top: 'Top 10 of',
    elig: function (n, N, t) { return n + ' of ' + N + ' plans are offered to the credit tier “' + t + '”'; },
    tierName: {none: 'no score', poor: '619 or less', good: '620 to 719', great: '720 or more'},
    intro: function (m, r) { return m + ' months at ' + r + ' on purchases'; }, btw: function (m, r, f) { return 'transfer: ' + m + ' months at ' + r + ', fee ' + f; },
    base: 'Control visit rate (%)', mde: 'Smallest effect that matters (% relative)', alpha: 'Alpha', power: 'Power', share: 'Share in treatment (%)',
    vr: 'CUPED variance reduction (%)', traffic: 'Users per day', need: 'Users needed', days: 'Days of testing', without: 'without CUPED',
    srm: 'Observed split', srmS: 'chi-square p', aa: 'A/A inside control', bal: 'Covariate balance', balS: 'largest standardised difference',
    pred: 'Predicting the arm from covariates', raw: 'Visit effect, unadjusted', adj: 'Visit effect, adjusted', conv: 'Conversion effect',
    looks: 'Number of looks', fpr: 'False positive rate', fixed: 'Fixed test stopped at first p < 0.05', msprt: 'mSPRT (always valid)',
    seqT: 'The real effect as the test runs', usersSeen: 'Users seen', fixedCI: 'Fixed 95% CI', cs: 'Confidence sequence', est: 'Estimate',
    qiniT: 'Qini curve (incremental visits per user, held-out sample)', frac: 'Share treated', rand: 'Random', budget: 'Budget', per1000: 'Extra visits per 1,000 treated',
    hill: 'Hillstrom: e-mail against no e-mail (adjusted, Holm p)', metric: 'Metric', arm: 'Arm', effect: 'Effect', pHolm: 'p (Holm)',
    mens: "Men's e-mail", womens: "Women's e-mail", visit: 'visit', conversion: 'conversion', spend_w: 'spend (winsorised)',
    funnelT: 'Funnel by survey wave (weighted)', approval: 'Approval among applicants', applied: 'Applied for a card', disc: 'Discouraged (expected a denial)',
    ns: 'North star: approvals per person with a credit need', sloos: 'Banks tightening card credit (SLOOS, net %, right axis)',
    bandT: 'By score band', segT: 'Segments (latent classes)', share2: 'Share', appr: 'Approval', belT: 'What people expect against what happens',
    belief: 'Stated chance', obs: 'Approval observed later', model: 'Model', n: 'n',
    legT: '1990 to 2022: the largest plan of each institution (the CFPB\'s earlier survey)', legAprT: 'APR (%)',
    legApr: 'Median APR of each institution\'s largest plan', legFred: 'Average rate paid by all accounts (FRED)',
    legShareT: 'Share of plans (%)', legVar: 'Variable rate', legFee: 'With an annual fee',
    legM: function (l) { var m = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']; return m[+l.slice(5) - 1] + ' ' + l.slice(0, 4); },
    legNote: function (v, nv, f, nf) { return 'Until 2022 each institution reported one plan, the one with the most cards, with a single APR: a different survey design, so the two series sit side by side and are not chained. The survey stopped from July 2000 to January 2001, and July 2020 has only 30 plans (the CFPB\'s COVID-19 flexibility). In January 2018 the source swapped the annual fee and grace period columns; they are swapped back here. For the same plan from one date to the next, the APR changed in ' + v + ' of ' + nv + ' comparisons of variable-rate plans and in ' + f + ' of ' + nf + ' of fixed-rate plans.'; },
    newT: 'Since July 2022: every plan (the current survey)',
    histT: 'APR of the same plan: change since July to December 2022 (median, percentage points)',
    sem: function (l) { return (l.slice(5) === 'H1' ? 'Jan-Jun ' : 'Jul-Dec ') + l.slice(0, 4); },
    fredInt: 'Average rate paid by accounts carrying a balance (FRED, accounts assessed interest)', pp: 'percentage points',
    semester: 'Semester', plans: 'Plans in the survey', ranked: 'Plans ranked', issuers: 'Issuers', aprGreat: 'Median APR, 720 or more',
    introS: 'With an intro rate', lowCost: 'Cost of picking the lowest APR (US$/year)', bestP: 'Best plan for most profiles',
    stillNext: 'Best plan still in the next survey', notApply: 'Better not to apply',
    histNote: 'The survey covers the 25 largest issuers and at least 125 others, and the others change from one semester to the next: the median of all plans mixes price changes with changes in who reports. The chart compares only the same plan (same issuer and name) from one semester to the next and adds up the changes. The grey line is the average rate accounts pay, which also moves with balances.'
  };
  var C = {teal: '#0f766e', amber: '#b45309', blue: '#1d4ed8', red: '#b42318', grey: '#6b7280', violet: '#6d28d9'};
  var D, charts = {};
  function el(tag, attrs, html) { var e = document.createElement(tag); if (attrs) for (var k in attrs) e.setAttribute(k, attrs[k]); if (html != null) e.innerHTML = html; return e; }
  function pct(x, d) { return x == null ? '-' : (100 * x).toFixed(d == null ? 1 : d).replace('.', PT ? ',' : '.') + '%'; }
  function num(x, d) { return x == null ? '-' : Number(x).toLocaleString(PT ? 'pt-BR' : 'en-US', {minimumFractionDigits: d || 0, maximumFractionDigits: d || 0}); }
  function usd(x) { return (x < 0 ? '-' : '') + 'US$ ' + num(Math.abs(x)); }
  function chart(id, cfg) { if (charts[id]) charts[id].destroy(); charts[id] = new Chart(document.getElementById(id), cfg); }
  function cardBox(l, v, s) { return '<div class="ccm-card"><div class="ccm-card-l">' + l + '</div><div class="ccm-card-v">' + v + '</div>' + (s ? '<div class="ccm-card-s">' + s + '</div>' : '') + '</div>'; }
  function ctl(label, input) { return '<label class="ccm-ctl"><span>' + label + '</span>' + input + '</label>'; }
  function sel(id, opts, v) { return '<select id="' + id + '">' + opts.map(function (o) { return '<option value="' + o[0] + '"' + (String(o[0]) === String(v) ? ' selected' : '') + '>' + o[1] + '</option>'; }).join('') + '</select>'; }
  function nin(id, v, step, min, max) { return '<input type="number" id="' + id + '" value="' + v + '" step="' + step + '" min="' + min + '" max="' + max + '">'; }
  function val(id) { return parseFloat(document.getElementById(id).value); }
  function esc(s) { return String(s).replace(/[&<>"']/g, function (ch) { return {'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[ch]; }); }

  // ---------- tab 1: approval odds and cards ----------
  function tabOdds(p) {
    var bandOpts = [['<620', T.bands[0]], ['620-679', T.bands[1]], ['680-719', T.bands[2]], ['720-760', T.bands[3]], ['>760', T.bands[4]], ["don't know", T.bands[5]]];
    var yn = [[1, T.yes], [0, T.no]];
    p.innerHTML = '<div class="ccm-ctls">' + ctl(T.band, sel('o-band', bandOpts, '680-719')) + ctl(T.hasCard, sel('o-card', yn, 1)) +
      ctl(T.maxed, sel('o-max', yn, 0)) + ctl(T.late, sel('o-late', yn, 0)) + ctl(T.able, nin('o-able', 80, 5, 0, 100)) +
      ctl(T.bal, nin('o-bal', 2500, 250, 0, 200000)) + ctl(T.apps, nin('o-apps', 0, 1, 0, 6)) + ctl(T.spend, nin('o-spend', 1500, 100, 0, 20000)) +
      ctl(T.rev, nin('o-rev', 1000, 250, 0, 50000)) + ctl(T.denial, nin('o-den', 25, 5, 0, 500)) +
      ctl(T.rr, nin('o-rr', 1, 0.25, 0, 5)) + '</div>' +
      '<div class="ccm-cards" id="o-cards"></div><p class="ccm-note" id="o-elig"></p><div id="o-table"></div><p class="ccm-note">' + T.catNote + '</p>';
    p.querySelectorAll('input,select').forEach(function (e) { e.addEventListener('input', drawOdds); });
    drawOdds();
  }
  function drawOdds() {
    var band = document.getElementById('o-band').value;
    var x = {band: band, has_card: val('o-card') === 1, maxed: val('o-max') === 1, late30: val('o-late') === 1,
      able2000: Math.min(Math.max(val('o-able'), 0), 100) / 100, balance: val('o-bal') || 0, other_apps: Math.min(Math.max(val('o-apps') || 0, 0), 6)};
    var pr = M.odds(x, D.approval.model), bands = D.approval.bands, bk = bands[0];
    bands.forEach(function (b) { if (pr >= b.lo && pr < (b.hi >= 1 ? 1.01 : b.hi)) bk = b; });
    document.getElementById('o-cards').innerHTML = cardBox(T.odds, pct(pr, 0), T.oddsS(T.bandName[bk.band], pct(bk.test_obs, 0), pct(bk.test_ci[0], 0), pct(bk.test_ci[1], 0)));
    var spend = Math.max(val('o-spend') || 0, 0), rev = Math.max(val('o-rev') || 0, 0), den = Math.max(val('o-den') || 0, 0);
    var rr = Math.min(Math.max(val('o-rr') || 0, 0), 5) / 100;
    var rows = D.cards.filter(function (c) { return M.cardApr(c, band) != null; })
      .map(function (c) { var v = M.annualValue(c, band, spend, rev, rr); v.c = c; v.ev = M.ev(v.value, pr, den); return v; })
      .sort(function (a, b) { return (b.ev - a.ev) || (a.apr - b.apr) || (a.fee - b.fee); });   // same order as recommend.rank()
    document.getElementById('o-elig').textContent = T.elig(num(rows.length), num(D.cards.length), T.tierName[M.tier(band)]);
    var h = '<table class="ccm-table"><thead><tr><th>' + T.card + '</th><th>' + T.apr + '</th><th>' + T.rewards + '</th><th>' + T.fee + '</th><th>' + T.interest +
      '</th><th>' + T.value + '</th><th>' + T.ev + '</th><th>' + T.why + '</th></tr></thead><tbody>';
    rows.slice(0, 10).forEach(function (r, i) {
      var parts = [];
      if (r.rewards > 0) parts.push((PT ? 'recompensa ' : 'rewards ') + usd(r.rewards));
      if (r.bt_fee > 0) parts.push(T.btw(r.c.bt_months, pct(r.c.bt_apr, 1), usd(r.bt_fee)));
      else if (r.c.intro_months && rev > 0) parts.push(T.intro(r.c.intro_months, pct(r.c.intro_apr, 1)));
      if (r.interest > 0) parts.push((PT ? 'juros ' : 'interest ') + usd(-r.interest));
      if (r.fee) parts.push((PT ? 'anuidade ' : 'fee ') + usd(-r.fee));
      if (r.c.secured) parts.push(PT ? 'cartão com garantia (depósito)' : 'secured (deposit)');
      h += '<tr' + (i === 0 && r.ev > 0 ? ' class="best"' : '') + '><td>' + esc(r.c.name) + '<br><small>' + esc(r.c.issuer) + '</small></td><td>' + pct(r.apr, 1) +
        '</td><td>' + usd(r.rewards) + '</td><td>' + usd(r.fee) + '</td><td>' + usd(r.interest + r.bt_fee) + '</td><td>' + usd(r.value) + '</td><td><b>' + usd(r.ev) +
        '</b></td><td>' + parts.join(', ') + '</td></tr>';
    });
    h += '</tbody></table>';
    if (!rows.length || rows[0].ev <= 0) h += '<p class="ccm-dec">' + T.dont + '</p>';
    document.getElementById('o-table').innerHTML = h;
  }

  // ---------- tab 2: card terms since 1990 (ccm/legacy.py, ccm/history.py) ----------
  function legacyGrid(L) {   // every survey date from January 1990 to July 2022, so the 2000-2001 suspension shows as a gap
    var by = {}, out = [];
    L.forEach(function (r) { by[r.label] = r; });
    for (var y = +L[0].label.slice(0, 4); y <= +L[L.length - 1].label.slice(0, 4); y++) {
      ['01', '07'].forEach(function (m) { var k = y + '-' + m; if (k >= L[0].label && k <= L[L.length - 1].label) out.push(by[k] || {label: k}); });
    }
    return out;
  }
  function tabHistory(p) {
    var h = D.history, S = h.semesters, f0 = S[0].fred_int, G = legacyGrid(h.legacy.semesters), sp = h.legacy.same_plan;
    p.innerHTML = '<h4>' + T.legT + '</h4><div class="ccm-split"><div><h4>' + T.legAprT + '</h4><div class="ccm-chart ccm-chart-s"><canvas id="h-leg-apr"></canvas></div></div>' +
      '<div><h4>' + T.legShareT + '</h4><div class="ccm-chart ccm-chart-s"><canvas id="h-leg-share"></canvas></div></div></div>' +
      '<p class="ccm-note">' + T.legNote(pct(sp.variable.share_changed, 0), num(sp.variable.pairs), pct(sp.fixed.share_changed, 0), num(sp.fixed.pairs)) + '</p>' +
      '<h4>' + T.newT + '</h4><h4>' + T.histT + '</h4><div class="ccm-chart"><canvas id="h-apr"></canvas></div><p class="ccm-note">' + T.histNote + '</p><div id="h-table"></div>';
    var LC = {apr: '#1d4ed8', variable: '#0d9488', fee: '#b45309'};   // same validated order as below
    function pc(v) { return v == null ? null : 100 * v; }
    function lineOpts(unit, yMin, yMax) {
      return {maintainAspectRatio: false, interaction: {mode: 'index', intersect: false}, spanGaps: false,
        scales: {y: {title: {display: true, text: unit}, min: yMin, max: yMax, grid: {color: '#e5e7eb'}}, x: {grid: {display: false}, ticks: {maxTicksLimit: 8}}},
        plugins: {legend: {labels: {boxWidth: 12}}, tooltip: {callbacks: {label: function (c) { return c.dataset.label + ': ' + (c.parsed.y == null ? '-' : num(c.parsed.y, 1) + '%'); }}}}};
    }
    var labels = G.map(function (r) { return T.legM(r.label); });
    chart('h-leg-apr', {type: 'line', data: {labels: labels, datasets: [
      {label: T.legApr, data: G.map(function (r) { return pc(r.apr_median); }), borderColor: LC.apr, backgroundColor: LC.apr, borderWidth: 2, pointRadius: 0, pointHoverRadius: 5},
      {label: T.legFred, data: G.map(function (r) { return r.fred_all == null ? null : r.fred_all; }), borderColor: C.grey, backgroundColor: C.grey, borderDash: [5, 4], borderWidth: 2, pointRadius: 0, pointHoverRadius: 5}]},
      options: lineOpts('%', 10, 20)});
    chart('h-leg-share', {type: 'line', data: {labels: labels, datasets: [
      {label: T.legVar, data: G.map(function (r) { return pc(r.share_variable); }), borderColor: LC.variable, backgroundColor: LC.variable, borderWidth: 2, pointRadius: 0, pointHoverRadius: 5},
      {label: T.legFee, data: G.map(function (r) { return pc(r.share_annual_fee); }), borderColor: LC.fee, backgroundColor: LC.fee, borderWidth: 2, pointRadius: 0, pointHoverRadius: 5}]},
      options: lineOpts('%', 0, 100)});
    var HC = {great: '#1d4ed8', good: '#0d9488', poor: '#b45309'};   // validated categorical order (dataviz validate_palette.js)
    var ds = ['great', 'good', 'poor'].map(function (t) {
      return {label: T.tierName[t], data: h.matched[t].cum.map(function (x) { return 100 * x; }), borderColor: HC[t], backgroundColor: HC[t],
        borderWidth: 2, pointRadius: 4, pointHoverRadius: 6};
    });
    ds.push({label: T.fredInt, data: S.map(function (s) { return s.fred_int == null || f0 == null ? null : s.fred_int - f0; }),
      borderColor: C.grey, backgroundColor: C.grey, borderDash: [5, 4], borderWidth: 2, pointRadius: 3});
    chart('h-apr', {type: 'line', data: {labels: S.map(function (s) { return T.sem(s.label); }), datasets: ds},
      options: {maintainAspectRatio: false, interaction: {mode: 'index', intersect: false},
        scales: {y: {title: {display: true, text: T.pp}, grid: {color: '#e5e7eb'}}, x: {grid: {display: false}}},
        plugins: {legend: {labels: {boxWidth: 12}}, tooltip: {callbacks: {label: function (c) {
          return c.dataset.label + ': ' + (c.parsed.y >= 0 ? '+' : '') + num(c.parsed.y, 2) + ' pp'; }}}}}});
    var t = '<table class="ccm-table ccm-hist"><thead><tr><th>' + T.semester + '</th><th>' + T.plans + '</th><th>' + T.ranked + '</th><th>' + T.issuers + '</th><th>' +
      T.aprGreat + '</th><th>' + T.introS + '</th><th>' + T.lowCost + '</th><th class="plan">' + T.bestP + '</th><th>' + T.stillNext + '</th><th>' + T.notApply + '</th></tr></thead><tbody>';
    S.forEach(function (s) {
      t += '<tr><td>' + T.sem(s.label) + '</td><td>' + num(s.n_plans) + '</td><td>' + num(s.n_cards) + '</td><td>' + num(s.n_issuers) + '</td><td>' + pct(s.apr.great, 1) +
        '</td><td>' + pct(s.share_intro, 0) + '</td><td>' + usd(s.regret_lowest_apr) + '</td><td class="plan">' +
        (s.best ? esc(s.best.name) + '<br><small>' + esc(s.best.issuer) + ', ' + pct(s.best.share, 0) + (PT ? ' dos perfis' : ' of profiles') + '</small>' : '-') +
        '</td><td>' + (s.still_next == null ? '-' : pct(s.still_next, 0)) + '</td><td>' + pct(s.share_not_apply, 1) + '</td></tr>';
    });
    document.getElementById('h-table').innerHTML = t + '</tbody></table>';
  }

  // ---------- tab 3: design ----------
  function tabDesign(p) {
    var e = D.experiment;
    p.innerHTML = '<div class="ccm-ctls">' + ctl(T.base, nin('d-base', (100 * e.power.base).toFixed(2), 0.1, 0.1, 90)) + ctl(T.mde, nin('d-mde', 5, 0.5, 0.5, 100)) +
      ctl(T.alpha, sel('d-alpha', [[0.01, '0.01'], [0.05, '0.05'], [0.1, '0.10']], 0.05)) + ctl(T.power, sel('d-power', [[0.8, '0.80'], [0.9, '0.90']], 0.8)) +
      ctl(T.share, nin('d-share', 50, 5, 5, 95)) + ctl(T.vr, nin('d-vr', Math.round(100 * e.power.var_reduction), 1, 0, 90)) +
      ctl(T.traffic, nin('d-traffic', 20000, 1000, 100, 10000000)) + '</div><div class="ccm-cards" id="d-cards"></div>';
    p.querySelectorAll('input,select').forEach(function (x) { x.addEventListener('input', drawDesign); });
    drawDesign();
  }
  function drawDesign() {
    var base = val('d-base') / 100, mde = base * val('d-mde') / 100, a = val('d-alpha'), pw = val('d-power'), sh = val('d-share') / 100, vr = val('d-vr') / 100, tr = val('d-traffic');
    var n0 = M.nTotal(base, mde, a, pw, sh, 0), n1 = M.nTotal(base, mde, a, pw, sh, vr);
    document.getElementById('d-cards').innerHTML = cardBox(T.need, num(n1), num(n0) + ' ' + T.without) + cardBox(T.days, num(Math.ceil(n1 / tr)), num(Math.ceil(n0 / tr)) + ' ' + T.without);
  }

  // ---------- tab 4: read ----------
  function tabRead(p) {
    var c = D.experiment;
    var maxSmd = Math.max.apply(null, c.balance.map(function (b) { return Math.abs(b.smd); }));
    var v = c.effects.visit, a = c.cuped.visit.adjusted, cv = c.effects.conversion;
    function ci(e) { return (PT ? 'IC 95% ' : '95% CI ') + (100 * e.ci[0]).toFixed(2) + (PT ? ' a ' : ' to ') + (100 * e.ci[1]).toFixed(2) + ' pp'; }
    p.innerHTML = '<div class="ccm-cards">' +
      cardBox(T.srm, pct(c.srm.observed_share, 4), T.srmS + ' = ' + c.srm.p.toFixed(3)) +
      cardBox(T.aa, (100 * c.aa.visit.diff).toFixed(3) + ' pp', 'p = ' + c.aa.visit.p.toFixed(2)) +
      cardBox(T.bal, maxSmd.toFixed(3), T.balS) +
      cardBox(T.pred, 'AUC ' + c.predictability.auc.toFixed(4), (PT ? 'rótulos embaralhados: até ' : 'shuffled labels: up to ') + c.predictability.null_max.toFixed(4)) +
      cardBox(T.raw, '+' + (100 * v.diff).toFixed(2) + ' pp', ci(v)) + cardBox(T.adj, '+' + (100 * a.diff).toFixed(2) + ' pp', ci(a)) +
      cardBox(T.conv, '+' + (100 * cv.diff).toFixed(3) + ' pp', pct(cv.rel, 0) + (PT ? ' relativo' : ' relative')) + '</div>' +
      '<div class="ccm-split"><div><h4>' + T.fpr + '</h4><div class="ccm-chart ccm-chart-s"><canvas id="r-peek"></canvas></div></div>' +
      '<div><h4>' + T.seqT + '</h4><div class="ccm-chart ccm-chart-s"><canvas id="r-seq"></canvas></div></div></div>' +
      '<div class="ccm-split"><div><h4>' + T.qiniT + '</h4><div class="ccm-chart ccm-chart-s"><canvas id="r-qini"></canvas></div></div><div id="r-pol"></div></div>' +
      '<h4>' + T.hill + '</h4><div id="r-hill"></div>';
    chart('r-peek', {type: 'line', data: {labels: c.peeking.map(function (r) { return r.looks; }), datasets: [
      {label: T.fixed, data: c.peeking.map(function (r) { return 100 * r.fpr_fixed; }), borderColor: C.red, backgroundColor: C.red},
      {label: T.msprt, data: c.peeking.map(function (r) { return 100 * r.fpr_msprt; }), borderColor: C.teal, backgroundColor: C.teal},
      {label: '5%', data: c.peeking.map(function () { return 5; }), borderColor: C.grey, borderDash: [4, 4], pointRadius: 0}]},
      options: {maintainAspectRatio: false, scales: {x: {title: {display: true, text: T.looks}}, y: {title: {display: true, text: T.fpr + ' (%)'}, min: 0}}}});
    var s = c.sequential;
    chart('r-seq', {type: 'line', data: {labels: s.n, datasets: [
      {label: T.est, data: s.diff.map(function (d) { return 100 * d; }), borderColor: C.blue, pointRadius: 0},
      {label: T.fixedCI, data: s.diff.map(function (d, i) { return 100 * (d - s.ci_fixed[i]); }), borderColor: C.red, borderDash: [4, 3], pointRadius: 0},
      {label: T.cs, data: s.diff.map(function (d, i) { return 100 * (d - s.cs_half[i]); }), borderColor: C.teal, borderDash: [2, 2], pointRadius: 0},
      {label: '0', data: s.n.map(function () { return 0; }), borderColor: C.grey, pointRadius: 0, borderWidth: 1}]},
      options: {maintainAspectRatio: false, scales: {x: {title: {display: true, text: T.usersSeen}, ticks: {maxTicksLimit: 6}}, y: {title: {display: true, text: 'pp'}}},
        plugins: {legend: {labels: {boxWidth: 12}}}}});
    var h = c.hte, ds = [];
    [['x_learner', 'X-learner', C.blue], ['dr_learner', 'DR-learner', C.violet]].forEach(function (k) {
      ds.push({label: k[1], data: h[k[0]].qini.qini, borderColor: k[2], pointRadius: 0}); });
    ds.push({label: T.rand, data: h.x_learner.qini.random, borderColor: C.grey, borderDash: [4, 4], pointRadius: 0});
    chart('r-qini', {type: 'line', data: {labels: h.x_learner.qini.frac.map(function (f) { return Math.round(100 * f) + '%'; }), datasets: ds},
      options: {maintainAspectRatio: false, scales: {x: {title: {display: true, text: T.frac}}}}});
    var t = '<table class="ccm-table"><thead><tr><th>' + T.budget + '</th><th>X-learner</th><th>DR-learner</th><th>' + T.rand + '</th></tr></thead><tbody>';
    h.x_learner.policy.forEach(function (r, i) {
      t += '<tr><td>' + pct(r.budget, 0) + '</td><td>' + num(r.per_1000, 1) + '</td><td>' + num(h.dr_learner.policy[i].per_1000, 1) + '</td><td>' + num(h.random.policy[i].per_1000, 1) + '</td></tr>'; });
    document.getElementById('r-pol').innerHTML = '<h4>' + T.per1000 + '</h4>' + t + '</tbody></table>';
    var hl = D.hillstrom, ht = '<table class="ccm-table"><thead><tr><th>' + T.arm + '</th><th>' + T.metric + '</th><th>' + T.effect + '</th><th>' + T.pHolm + '</th></tr></thead><tbody>';
    ['mens', 'womens'].forEach(function (arm) { ['visit', 'conversion', 'spend_w'].forEach(function (m) {
      var e = hl.effects[arm][m].adjusted, ph = hl.holm[arm + ':' + m];
      ht += '<tr><td>' + T[arm] + '</td><td>' + T[m] + '</td><td>' + (m === 'spend_w' ? 'US$ ' + e.diff.toFixed(3) : (100 * e.diff).toFixed(2) + ' pp') + '</td><td>' + (ph < 1e-4 ? '< 0.0001' : ph.toFixed(4)) + '</td></tr>'; }); });
    document.getElementById('r-hill').innerHTML = ht + '</tbody></table>';
  }

  // ---------- tab 5: funnel ----------
  function tabFunnel(p) {
    var f = D.sce;
    p.innerHTML = '<h4>' + T.funnelT + '</h4><div class="ccm-chart"><canvas id="f-wave"></canvas></div>' +
      '<div class="ccm-split"><div><h4>' + T.bandT + '</h4><div class="ccm-chart ccm-chart-s"><canvas id="f-band"></canvas></div></div><div id="f-seg"></div></div>' +
      '<h4>' + T.belT + '</h4><div id="f-bel"></div>';
    var w = f.funnel_wave, lab = w.map(function (r) { var s = String(r.wave); return s.slice(0, 4) + '-' + s.slice(4); });
    var sl = {}; (f.sloos || []).forEach(function (r) { sl[r.date.slice(0, 7)] = r.value; });
    function sloosAt(s) { var y = +s.slice(0, 4), m = +s.slice(5); var q = Math.floor((m - 1) / 3) * 3 + 1; var k = y + '-' + (q < 10 ? '0' : '') + q; return sl[k] == null ? null : sl[k]; }
    chart('f-wave', {type: 'line', data: {labels: lab, datasets: [
      {label: T.approval, data: w.map(function (r) { return 100 * r.approval_rate; }), borderColor: C.teal, yAxisID: 'y'},
      {label: T.ns, data: w.map(function (r) { return 100 * r.north_star; }), borderColor: C.blue, yAxisID: 'y'},
      {label: T.applied, data: w.map(function (r) { return 100 * r.applied_card; }), borderColor: C.amber, yAxisID: 'y'},
      {label: T.disc, data: w.map(function (r) { return r.wave === 201310 ? null : 100 * r.discouraged_card; }), borderColor: C.red, yAxisID: 'y'},
      {label: T.sloos, data: lab.map(sloosAt), borderColor: C.grey, borderDash: [4, 4], pointRadius: 0, yAxisID: 'y2', spanGaps: true}]},
      options: {maintainAspectRatio: false, scales: {y: {title: {display: true, text: '%'}, min: 0, max: 100}, y2: {position: 'right', grid: {drawOnChartArea: false}, title: {display: true, text: 'SLOOS'}},
        x: {ticks: {maxTicksLimit: 8}}}, plugins: {legend: {labels: {boxWidth: 12}}}}});
    var b = f.funnel_band.filter(function (r) { return r.band !== 'missing'; });
    chart('f-band', {type: 'bar', data: {labels: b.map(function (r) { var i = ['<620', '620-679', '680-719', '720-760', '>760', "don't know"].indexOf(r.band); return T.bands[i]; }), datasets: [
      {label: T.applied, data: b.map(function (r) { return 100 * r.applied_card; }), backgroundColor: C.amber},
      {label: T.approval, data: b.map(function (r) { return 100 * r.approval_rate; }), backgroundColor: C.teal},
      {label: T.disc, data: b.map(function (r) { return 100 * r.discouraged_card; }), backgroundColor: C.red}]},
      options: {maintainAspectRatio: false, scales: {y: {max: 100, title: {display: true, text: '%'}}}}});
    var segName = PT ? {'Settled prime': 'Estável, score alto', 'Settled': 'Estável', 'Active shoppers': 'Busca crédito', 'Discouraged': 'Desistente', 'Stretched': 'No limite', 'Thin file': 'Pouco histórico'} : {};
    var s = '<h4>' + T.segT + '</h4><table class="ccm-table"><thead><tr><th></th><th>' + T.share2 + '</th><th>' + T.appr + '</th><th>' + T.disc + '</th><th>' + (PT ? 'Atraso' : 'Late') + '</th></tr></thead><tbody>';
    f.segments.classes.forEach(function (c) { s += '<tr><td>' + (segName[c.name] || c.name) + '</td><td>' + pct(c.share, 0) + '</td><td>' + pct(c.approval, 0) + '</td><td>' + pct(c.theta.discouraged_any, 0) + '</td><td>' + pct(c.theta.late30, 0) + '</td></tr>'; });
    document.getElementById('f-seg').innerHTML = s + '</tbody></table>';
    var bt = '<table class="ccm-table"><thead><tr><th>' + T.belief + '</th><th>' + T.n + '</th><th>' + (PT ? 'Média declarada' : 'Mean stated') + '</th><th>' + T.obs + '</th><th>' + T.model + '</th></tr></thead><tbody>';
    f.beliefs.table.forEach(function (r) { var lo = r.bbin.match(/[\d.]+/g); bt += '<tr><td>' + Math.round(100 * lo[0]) + (PT ? ' a ' : ' to ') + Math.min(100, Math.round(100 * lo[1])) + '%</td><td>' + r.n + '</td><td>' + pct(r.belief, 0) + '</td><td>' + pct(r.obs, 0) + '</td><td>' + pct(r.model, 0) + '</td></tr>'; });
    document.getElementById('f-bel').innerHTML = bt + '</tbody></table>';
  }

  function init(data) {
    D = data;
    root.innerHTML = '';
    var tabs = el('div', {'class': 'ccm-tabs'}), pane = el('div');
    var fns = [tabOdds, tabHistory, tabDesign, tabRead, tabFunnel];
    T.tabs.forEach(function (t, i) {
      var b = el('button', {type: 'button'}, t);
      b.addEventListener('click', function () { tabs.querySelectorAll('button').forEach(function (x) { x.classList.remove('on'); }); b.classList.add('on'); Object.keys(charts).forEach(function (k) { charts[k].destroy(); delete charts[k]; }); fns[i](pane); });
      tabs.appendChild(b);
    });
    root.appendChild(tabs); root.appendChild(pane);
    tabs.firstChild.classList.add('on'); fns[0](pane);
  }
  root.innerHTML = '<p>' + T.loading + '</p>';
  fetch(root.getAttribute('data-src')).then(function (r) { return r.json(); }).then(init);
})();
