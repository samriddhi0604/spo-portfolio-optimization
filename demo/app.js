(function () {
  'use strict';
  var $ = function (id) { return document.getElementById(id); };
  var NS = 'http://www.w3.org/2000/svg';
  var pct = function (x, d) { return (x * 100).toFixed(d == null ? 1 : d) + '%'; };
  var num = function (x, d) { return Number(x).toFixed(d == null ? 2 : d); };
  var money = function (x) { return Math.round(x).toLocaleString('en-US'); };

  fetch('results.json').then(function (r) { return r.json(); }).then(init).catch(function (e) {
    $('headline').textContent = 'Could not load results.json (' + e.message + ')';
  });

  function init(D) {
    var T = D.test, view = 'test';
    $('seed').textContent = D.settings.seed;

    function data() {
      if (view === 'test') {
        return { dates: D.dates.slice(T.start_index - 1), spo: T.spo, base: T.baseline,
          label: 'Out-of-sample only: ' + T.start_date + ' to ' + T.end_date + ' (' + T.n_days + ' trading days the models never saw during training)',
          p: T.p_value, better: T.days_spo_better, n: T.n_days, marks: [] };
      }
      return { dates: D.dates, spo: D.spo, base: D.baseline,
        label: 'Whole backtest: ' + D.dates[0] + ' to ' + D.dates[D.dates.length - 1] + '. The first 80% of it overlaps the data the models were trained and tuned on, so it flatters both.',
        p: D.comparison.p_value, better: D.comparison.outperformance_periods, n: D.dates.length - 1, marks: [{ date: D.val_end_date }] };
    }

    function render() {
      var d = data(), S = d.spo.metrics, B = d.base.metrics;
      var diff = S.sharpe_ratio - B.sharpe_ratio, sig = d.p != null && d.p < 0.05;
      var who = diff > 0 ? 'SPO' : 'the two-step baseline';
      $('headline').textContent = (view === 'test' ? 'On data neither model had seen, ' : 'Over the whole backtest, ') + who + ' had the higher Sharpe ratio (' +
        num(S.sharpe_ratio) + ' for SPO, ' + num(B.sharpe_ratio) + ' for the baseline)' + (sig ? '.' : ', but the gap is not statistically meaningful.');
      $('honest').textContent = d.label + ' Welch t-test p = ' + (d.p == null ? 'n/a' : d.p.toFixed(3)) + '. SPO had the better day on ' + d.better + ' of ' + d.n + ' days.' +
        (view === 'test' ? ' Switch to "Whole backtest" to see the bigger gap, and why you should not trust it.' : '');
      document.querySelectorAll('.tab').forEach(function (t) { t.classList.toggle('on', t.dataset.v === view); });

      var stats = [
        ['Sharpe ratio', num(S.sharpe_ratio), 'baseline ' + num(B.sharpe_ratio), S.sharpe_ratio > B.sharpe_ratio],
        ['Annual return', pct(S.annual_return), 'baseline ' + pct(B.annual_return), S.annual_return > B.annual_return],
        ['Max drawdown', pct(S.max_drawdown), 'baseline ' + pct(B.max_drawdown), S.max_drawdown > B.max_drawdown],
        ['Sortino ratio', num(S.sortino_ratio), 'baseline ' + num(B.sortino_ratio), S.sortino_ratio > B.sortino_ratio]
      ];
      $('stats').innerHTML = stats.map(function (s) {
        return '<div class="stat' + (s[3] ? ' stat--good' : '') + '"><div class="stat__k">SPO ' + s[0] + '</div><div class="stat__v">' + s[1] + '</div><div class="stat__s">' + s[2] + '</div></div>';
      }).join('');

      var sv = d.spo.values, bv = d.base.values, ds = d.dates;
      lineChart($('chart-equity'), ds, [{ v: sv, c: '#ff6a45' }, { v: bv, c: '#a9a598' }], { fmt: money, ticks: 4, marks: d.marks,
        tip: function (i) { return ds[i] + '  SPO ' + money(sv[i]) + '  Base ' + money(bv[i]); } });
      lineChart($('chart-dd'), ds, [{ v: d.spo.drawdown, c: '#ff6a45' }, { v: d.base.drawdown, c: '#a9a598' }], { fmt: function (x) { return pct(x, 0); }, ticks: 3,
        tip: function (i) { return ds[i] + '  SPO ' + pct(d.spo.drawdown[i]) + '  Base ' + pct(d.base.drawdown[i]); } });
      $('chart-note').textContent = (view === 'test' ? 'Both lines restart at 100,000 on the first unseen day. ' : 'The dashed line marks where unseen data begins (' + D.val_end_date + '). ') +
        'Both models are trained once, then rebalance every 5 trading days with a 0.1% cost per trade. Hover or touch the chart for values.';

      var names = { sharpe_ratio: ['Sharpe ratio', 'return per unit of risk', 1, 2], sortino_ratio: ['Sortino ratio', 'like Sharpe, counts only downside', 1, 2],
        annual_return: ['Annual return', 'average yearly gain', 1, 'p'], annual_volatility: ['Annual volatility', 'how much returns swing (lower is calmer)', -1, 'p'],
        max_drawdown: ['Max drawdown', 'worst fall from a peak', 1, 'p'], cvar_95: ['CVaR 95%', 'average loss on the worst 5% of days', 1, 'p'],
        calmar_ratio: ['Calmar ratio', 'return divided by max drawdown', 1, 2], win_rate: ['Win rate', 'share of days with a gain', 1, 'p'] };
      var rows = ['sharpe_ratio', 'sortino_ratio', 'annual_return', 'annual_volatility', 'max_drawdown', 'cvar_95', 'calmar_ratio', 'win_rate'];
      var t = '<tr><th>Metric</th><th>SPO</th><th>Baseline</th></tr>';
      rows.forEach(function (k) {
        var n = names[k], s = S[k], b = B[k], f = function (x) { return n[3] === 'p' ? pct(x, 2) : num(x); };
        var spoWins = n[2] === 1 ? s > b : s < b;
        t += '<tr><td>' + n[0] + '<small>' + n[1] + '</small></td><td class="' + (spoWins ? 'win' : '') + '">' + f(s) + '</td><td class="' + (!spoWins ? 'win' : '') + '">' + f(b) + '</td></tr>';
      });
      $('metrics').innerHTML = t;
      $('stat-note').textContent = 'Highlighted = better on that metric. This is one run on one synthetic dataset with one seed. Re-running with a different seed can change who wins, so treat it as a demonstration of the method, not proof that SPO is better.';
    }
    document.querySelectorAll('.tab').forEach(function (b) { b.addEventListener('click', function () { view = b.dataset.v; render(); }); });
    render();

    var h = D.history, ep = h.val_sharpe.map(function (_, i) { return 'epoch ' + (i + 1); });
    lineChart($('chart-val'), ep, [{ v: h.val_sharpe, c: '#c8361b' }], { fmt: function (x) { return num(x, 1); }, ticks: 3, light: true,
      tip: function (i) { return ep[i] + '  Sharpe ' + num(h.val_sharpe[i]); } });
    lineChart($('chart-loss'), ep, [{ v: h.spo_loss, c: '#c8361b' }, { v: h.baseline_loss, c: '#8a8679' }], { fmt: function (x) { return num(x, 3); }, ticks: 3, light: true,
      tip: function (i) { return ep[i] + '  SPO ' + num(h.spo_loss[i], 4) + '  Base ' + num(h.baseline_loss[i], 4); } });

    // config chips
    var cs = D.settings;
    $('cfg').innerHTML = [['assets', cs.n_assets], ['lookback', cs.lookback + ' days'], ['epochs', cs.epochs_run], ['λ prediction', cs.lambda_pred],
      ['λ decision', cs.lambda_decision], ['hidden units', cs.hidden_dim], ['max weight', pct(cs.max_weight, 0)], ['cost', pct(cs.transaction_cost)],
      ['rebalance', cs.rebalance], ['split', cs.split]].map(function (x) { return '<span>' + x[0] + ': ' + x[1] + '</span>'; }).join('');

    // weights slider
    var nW = D.spo.weights.length, step = 5;
    var slider = $('day'); slider.max = nW - 1;
    function bars(el, w, cls) {
      el.className = 'bars bars--' + cls;
      el.innerHTML = w.map(function (x, i) {
        return '<div class="bar"><span>' + D.assets[i].replace('_', ' ') + '</span><span><i style="width:' + (x * 100 / 0.2 * 0.9).toFixed(1) + '%"></i></span><span>' + pct(x) + '</span></div>';
      }).join('');
    }
    function draw() {
      var k = +slider.value, di = Math.min(k * step, D.dates.length - 1);
      $('day-label').textContent = D.dates[di] + ' (rebalance #' + (k + 1) + ' of ' + nW + ')';
      bars($('w-spo'), D.spo.weights[k], 'spo'); bars($('w-base'), D.baseline.weights[k], 'base');
    }
    slider.addEventListener('input', draw); draw();
  }

  // minimal SVG line chart with hover tooltip
  function lineChart(el, labels, series, o) {
    var W = 900, H = el.clientHeight || 300, L = 56, R = 12, T = 12, Bm = 26;
    var all = [].concat.apply([], series.map(function (s) { return s.v; }));
    var lo = Math.min.apply(null, all), hi = Math.max.apply(null, all);
    if (hi === lo) { hi += 1; lo -= 1; }
    var pad = (hi - lo) * 0.05; lo -= pad; hi += pad;
    var n = labels.length;
    var x = function (i) { return L + (W - L - R) * i / Math.max(1, n - 1); };
    var y = function (v) { return T + (H - T - Bm) * (1 - (v - lo) / (hi - lo)); };
    var s = '<svg viewBox="0 0 ' + W + ' ' + H + '" preserveAspectRatio="none">';
    for (var k = 0; k <= o.ticks; k++) {
      var v = lo + (hi - lo) * k / o.ticks;
      s += '<line class="ax" x1="' + L + '" x2="' + (W - R) + '" y1="' + y(v) + '" y2="' + y(v) + '"/><text x="' + (L - 8) + '" y="' + (y(v) + 4) + '" text-anchor="end">' + o.fmt(v) + '</text>';
    }
    s += '<text x="' + L + '" y="' + (H - 6) + '">' + labels[0] + '</text><text x="' + (W - R) + '" y="' + (H - 6) + '" text-anchor="end">' + labels[n - 1] + '</text>';
    (o.marks || []).forEach(function (m) {
      var i = labels.indexOf(m.date); if (i < 0) { i = labels.findIndex(function (d) { return d >= m.date; }); }
      if (i >= 0) s += '<line class="cursor" x1="' + x(i) + '" x2="' + x(i) + '" y1="' + T + '" y2="' + (H - Bm) + '"/>';
    });
    series.forEach(function (se) {
      var d = se.v.map(function (v, i) { return (i ? 'L' : 'M') + x(i).toFixed(1) + ' ' + y(v).toFixed(1); }).join('');
      s += '<path d="' + d + '" fill="none" stroke="' + se.c + '" stroke-width="2" vector-effect="non-scaling-stroke"/>';
    });
    s += '<line class="cursor" id="cur" y1="' + T + '" y2="' + (H - Bm) + '" style="display:none"/></svg><div class="tip" style="display:none"></div>';
    el.innerHTML = s;
    var svg = el.firstChild, cur = svg.querySelector('#cur'), tip = el.lastChild;
    function move(ev) {
      var r = svg.getBoundingClientRect(), cx = (ev.touches ? ev.touches[0].clientX : ev.clientX) - r.left;
      var i = Math.round(((cx / r.width) * W - L) / (W - L - R) * (n - 1)); i = Math.max(0, Math.min(n - 1, i));
      var px = x(i) / W * r.width;
      cur.setAttribute('x1', x(i)); cur.setAttribute('x2', x(i)); cur.style.display = '';
      tip.textContent = o.tip(i); tip.style.display = ''; tip.style.left = Math.max(110, Math.min(r.width - 110, px)) + 'px';
    }
    el.addEventListener('mousemove', move); el.addEventListener('touchmove', move, { passive: true });
    el.addEventListener('mouseleave', function () { cur.style.display = 'none'; tip.style.display = 'none'; });
  }
})();
