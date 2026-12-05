"""Undervisited Radar v4: 100-tree depth-4 GBM breakout forecaster.

Reads one Roblox snapshot (games with 14 days of visits) and writes the
ranked shortlist of eligible games (<25,000 visits) most likely to pass
100,000 visits in the next 30 days. Model: gradient-boosted regression on
log(future visits) over 50 features, plus a week-kind classifier that picks
the list length. Pure stdlib, deterministic. Weights live in weights.json
next to this file.
"""
import bisect
import json
import math
import os
import select
import sys

FEATURES = ['log_last', 'log_m3', 'log_m7', 'slope', 'slope7', 'slope_first',
    'ts', 'slope_ma', 'slope_ex', 'sust', 'slope_diff', 'pois_g', 'log_r75',
    'fav', 'sess', 'log_age', 'log_visits', 'log_need', 'nz', 'launch',
    'young', 'spike', 'max_med', 'max_m7', 'cv', 'cv7', 'last_m7', 'm7_m14',
    'm3_m7', 'slope_fav', 'slope7_fav', 'ts_fav', 'slope_sess', 'ts_sess',
    'fav_sess', 'plat', 'est', 'loglast_ts', 'loglast_slope', 'age_slope',
    'fav_launch', 'sess_launch', 'loglast_launch', 'vis_over_sum14',
    'both_pos', 'neg7', 'zeros7', 'spike_x_slope', 'sustain30', 'launch_slope']
LOG_NEED = FEATURES.index('log_need')
KMAP = {'none': 0, 'quiet': 2, 'normal': 4, 'viral': 10}
_W = None


def _ols(xs, ys):
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    return sxy / sxx if sxx else 0.0


def _median(v):
    s = sorted(v)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def _theil_sen(x, y):
    n = len(x)
    s = sorted((y[j] - y[i]) / (x[j] - x[i])
               for i in range(n) for j in range(i + 1, n))
    return _median(s) if s else 0.0


def _pois(d):
    # Poisson MLE for log mean = a + g*t, a few Newton steps.
    n = len(d)
    t = list(range(n))
    a = math.log(sum(d) / n + 1)
    g = 0.0
    for _ in range(12):
        mu = [math.exp(a + g * ti) for ti in t]
        r = [di - mi for di, mi in zip(d, mu)]
        ga = sum(r)
        gg = sum(ri * ti for ri, ti in zip(r, t))
        haa = sum(mu)
        hag = sum(mi * ti for mi, ti in zip(mu, t))
        hgg = sum(mi * ti * ti for mi, ti in zip(mu, t))
        det = haa * hgg - hag * hag
        if abs(det) < 1e-9:
            break
        da = (hgg * ga - hag * gg) / det
        dg = (haa * gg - hag * ga) / det
        a += da
        g += dg
        if abs(da) < 1e-6 and abs(dg) < 1e-6:
            break
    return g


def game_features(g, plat, est):
    # Daily visits are counts: clamp any stray negative to 0 so logs and
    # the Poisson fit never see a negative count.
    d = [max(0.0, float(v)) for v in g.get('daily_visits') or []]
    n = len(d)
    if n == 0:
        return [0.0] * len(FEATURES)
    last = d[-1]
    m3 = sum(d[-3:]) / min(3, n)
    m7 = sum(d[-7:]) / min(7, n)
    m14 = sum(d) / n
    ly = [math.log(v + 1) for v in d]
    x = list(range(n))
    slope = _ols(x, ly)
    tail7 = ly[-7:]
    slope7 = _ols(list(range(len(tail7))), tail7)
    slope_first = _ols(list(range(7)), ly[:7]) if n >= 7 else slope
    ts = _theil_sen(x, ly)
    ma = [(d[i] + d[i + 1] + d[i + 2]) / 3 for i in range(n - 2)] if n >= 3 else [m14]
    slope_ma = _ols(list(range(len(ma))), [math.log(v + 1) for v in ma])
    idx = max(range(n), key=lambda i: d[i])
    keep = [i for i in range(n) if i != idx]
    slope_ex = _ols(keep, [ly[i] for i in keep]) if len(keep) >= 2 else slope
    pg = _pois(d)
    fav = g['favorites'] / max(1, g['visits'])
    sess = g['avg_session_min']
    age = g['days_since_release']
    log_age = math.log(max(1, age))
    log_visits = math.log(g['visits'] + 1)
    log_need = math.log(max(1, 100000 - g['visits']))
    nz = sum(1 for v in d if v > 0)
    launch = 1.0 if nz <= 3 else 0.0
    young = 1.0 if age <= 7 else 0.0
    mx = max(d)
    med = _median(d)
    s14 = sum(d)
    spike = mx / max(1, m14)
    sd = math.sqrt(sum((v - m14) ** 2 for v in d) / n)
    tail = d[-7:]
    sd7 = math.sqrt(sum((v - m7) ** 2 for v in tail) / len(tail))
    cv = sd / max(1, m14)
    cv7 = sd7 / max(1, m7)
    nz_idx = [i for i, v in enumerate(d) if v > 0]
    launch_slope = _ols(nz_idx, [ly[i] for i in nz_idx]) if len(nz_idx) >= 2 else slope
    sustain30 = math.log(last * 30 + 1) - log_need
    ll = math.log(last + 1)
    return [ll, math.log(m3 + 1), math.log(m7 + 1), slope, slope7, slope_first,
        ts, slope_ma, slope_ex, min(slope_first, slope7), slope7 - slope_first,
        pg, math.log((m7 + 1) / (sum(d[:7]) / min(7, n) + 1)), fav, sess,
        log_age, log_visits, log_need, nz, launch, young, spike,
        mx / max(1, med), mx / max(1, m7), cv, cv7, last / max(1, m7),
        m7 / max(1, m14), m3 / max(1, m7), slope * fav * 10,
        slope7 * fav * 10, ts * fav * 10, slope * sess / 10, ts * sess / 10,
        fav * sess, plat, est, ll * ts, ll * slope, log_age * slope,
        fav * launch, sess * launch, ll * launch,
        log_visits - math.log(s14 + 1),
        1.0 if (slope_first > 0.03 and slope7 > 0.03) else 0.0,
        1.0 if slope7 < 0 else 0.0, float(sum(1 for v in tail if v == 0)),
        spike * slope, sustain30, launch_slope]


def snapshot_context(games):
    if not games:
        return 0.0, 1.0, 1.0
    slopes = []
    tot_first = tot_second = 0.0
    est_first = est_second = 0.0
    for g in games:
        d = g.get('daily_visits') or []
        if not d or any(v < 0 for v in d):
            continue
        ly = [math.log(v + 1) for v in d]
        slopes.append(_ols(list(range(len(d))), ly))
        tot_first += sum(d[:7])
        tot_second += sum(d[7:])
        if g['visits'] >= 25000:
            est_first += sum(d[:7])
            est_second += sum(d[7:])
    msa = _median(slopes) if slopes else 0.0
    plat = tot_second / tot_first if tot_first else 1.0
    est = est_second / est_first if est_first else 1.0
    return msa, plat, est


def classify_kind(msa, est):
    if msa < -0.008 and est < 1.02:
        return 'none'
    if msa > 0.025:
        return 'viral'
    if msa > 0.005:
        return 'normal'
    if msa > -0.008:
        return 'quiet'
    return 'none' if est < 1.0 else 'quiet'


def weights():
    global _W
    if _W is None:
        here = os.path.dirname(os.path.abspath(__file__))
        with open(os.path.join(here, 'weights.json')) as fh:
            _W = json.load(fh)
    return _W


def predict(W, f):
    mu, sd, edges = W['mu'], W['sd'], W['edges']
    xb = [bisect.bisect_left(edges[j], (v - mu[j]) / sd[j])
          for j, v in enumerate(f)]
    p = W['base']
    lr = W['lr']
    for tr in W['trees']:
        node = tr
        while len(node) > 1:
            node = node[2] if xb[node[0]] <= node[1] else node[3]
        p += lr * node[0]
    return p


def rank_snapshot(snap, W):
    games = snap.get('games') or []
    msa, plat, est = snapshot_context(games)
    k = KMAP[classify_kind(msa, est)]
    if k == 0 or not games:
        return []
    scored = []
    for g in games:
        if g.get('visits', 0) >= 25000:
            continue
        try:
            f = game_features(g, plat, est)
        except Exception:
            continue
        scored.append((predict(W, f) - f[LOG_NEED], g['id']))
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [gid for _, gid in scored[:k]]


def run_file(inp, outp):
    with open(inp) as fh:
        snap = json.load(fh)
    try:
        r = rank_snapshot(snap, weights())
    except Exception:
        r = []
    d = os.path.dirname(os.path.abspath(outp))
    if d:
        os.makedirs(d, exist_ok=True)
    # Atomic write: a crash mid-write must never leave a partial answer.
    tmp = outp + '.tmp'
    with open(tmp, 'w') as fh:
        json.dump({'ranked': r}, fh)
    os.replace(tmp, outp)


def run_dir(inp_dir, out_dir):
    if not os.path.isdir(inp_dir):
        return
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(inp_dir)):
        if name.endswith('.in'):
            run_file(os.path.join(inp_dir, name),
                     os.path.join(out_dir, name[:-3] + '.out'))


def main():
    a = sys.argv[1:]
    if len(a) == 2:
        run_file(a[0], a[1])
        return
    data = None
    if not sys.stdin.isatty():
        try:
            if select.select([sys.stdin], [], [], 0)[0]:
                data = sys.stdin.read()
        except Exception:
            data = None
    if data:
        try:
            snap = json.loads(data)
            print(json.dumps({'ranked': rank_snapshot(snap, weights())}))
            return
        except Exception:
            pass
    run_dir(os.environ.get('MAKEFUN_INPUT_DIR', '/input'),
            os.environ.get('MAKEFUN_OUTPUT_DIR', '/output'))


if __name__ == '__main__':
    main()
