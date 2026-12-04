"""Undervisited Radar: rank the Roblox games under 25,000 visits most likely
to pass 100,000 visits within the next 30 days.

Method: a gradient-boosted-tree model (weights.json, fitted on the 12 public
practice snapshots) forecasts each game's log future 30-day visits from its
14 daily counts, favorites share, session length, age and total visits.
One-day spikes are distrusted via robust slopes (Theil-Sen, 3-day moving
average, slope with the biggest day removed); favorites and session length
tell a real grower from one that is about to fade. Games are ranked by
forecast minus log(visits still needed to reach 100,000). The week kind is
read from the platform drift, and the list length adapts to it: a week where
nothing broke out gets an empty list, quiet weeks get 2 picks, normal weeks
5, viral weeks 10.

Pure standard library, deterministic: same input bytes give same output
bytes. Reads one JSON snapshot per case, writes {"ranked": [ids]}.
"""

import bisect
import json
import math
import os
import statistics
import sys

# ---------------------------------------------------------------- features

FEATURES = [
    'log_last', 'log_m3', 'log_m7', 'slope', 'slope7', 'slope_first',
    'ts', 'slope_ma', 'slope_ex', 'sust', 'slope_diff', 'pois_g',
    'log_r75', 'fav', 'sess', 'log_age', 'log_visits', 'log_need',
    'nz', 'launch', 'young', 'spike', 'max_med', 'max_m7', 'cv', 'cv7',
    'last_m7', 'm7_m14', 'm3_m7', 'slope_fav', 'slope7_fav', 'ts_fav',
    'slope_sess', 'ts_sess', 'fav_sess', 'plat', 'est', 'loglast_ts',
    'loglast_slope', 'age_slope', 'fav_launch', 'sess_launch',
    'loglast_launch', 'vis_over_sum14', 'both_pos', 'neg7', 'zeros7',
    'spike_x_slope',
]


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _std(xs):
    if not xs:
        return 0.0
    m = _mean(xs)
    return math.sqrt(sum((v - m) ** 2 for v in xs) / len(xs))


def _ols_slope(xs, ys):
    """Least-squares slope of ys against xs (numpy polyfit degree 1)."""
    n = len(xs)
    if n < 2:
        return 0.0
    mx = _mean(xs)
    my = _mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den else 0.0


def _theil_sen(xs, ys):
    """Median of all pairwise slopes (robust trend)."""
    slopes = []
    n = len(xs)
    for i in range(n):
        for j in range(i + 1, n):
            if xs[j] != xs[i]:
                slopes.append((ys[j] - ys[i]) / (xs[j] - xs[i]))
    return float(statistics.median(slopes)) if slopes else 0.0


def _pois_growth(d):
    """Poisson MLE for log mean = a + g*t, a few Newton steps."""
    n = len(d)
    t = [float(i) for i in range(n)]
    a = math.log(_mean(d) + 1.0)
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


def snapshot_context(games):
    """Platform drift: median growth slope over all games, and the
    established games' second-half vs first-half daily visits.

    Returns (msa, plat_ratio, est_ratio). Empty input -> neutral values.
    """
    if not games:
        return 0.0, 1.0, 1.0
    slopes = []
    for g in games:
        d = [float(v) for v in g['daily_visits']]
        if not d:
            continue
        ly = [math.log(v + 1.0) for v in d]
        slopes.append(_ols_slope(list(range(len(d))), ly))
    msa = float(statistics.median(slopes)) if slopes else 0.0
    n = len(games[0]['daily_visits']) if games[0]['daily_visits'] else 14
    tot = [0.0] * n
    est = [0.0] * n
    for g in games:
        d = [float(v) for v in g['daily_visits']]
        for i, v in enumerate(d):
            tot[i] += v
            if g['visits'] >= 25000:
                est[i] += v
    first = sum(tot[:7])
    plat = sum(tot[7:]) / first if first else 1.0
    efirst = sum(est[:7])
    estr = sum(est[7:]) / efirst if efirst else 1.0
    return msa, plat, estr


def game_features(g, plat, est):
    """The 48 features the forecast was fitted on, in FEATURES order."""
    d = [float(v) for v in g['daily_visits']]
    n = len(d)
    if n == 0:
        return [0.0] * len(FEATURES)
    nz = int(sum(1 for v in d if v > 0))
    last = d[-1]
    m3 = _mean(d[-3:])
    m7 = _mean(d[-7:])
    m14 = _mean(d)
    ly = [math.log(v + 1.0) for v in d]
    x = list(range(n))
    slope = _ols_slope(x, ly)
    slope7 = _ols_slope(list(range(min(7, n))), ly[-7:])
    slope_first = _ols_slope(list(range(7)), ly[:7]) if n >= 7 else slope
    ts = _theil_sen(x, ly)
    ma = [(d[i] + d[i + 1] + d[i + 2]) / 3.0 for i in range(n - 2)]
    slope_ma = _ols_slope(list(range(len(ma))),
                          [math.log(v + 1.0) for v in ma]) if ma else 0.0
    idx = max(range(n), key=lambda i: d[i])
    keep = [i for i in range(n) if i != idx]
    slope_ex = _ols_slope(keep, [ly[i] for i in keep]) if len(keep) >= 2 else slope
    pg = _pois_growth(d)
    fav = g['favorites'] / max(1, g['visits'])
    sess = g['avg_session_min']
    days = g['days_since_release']
    log_age = math.log(days) if days > 0 else 0.0
    med = float(statistics.median(d))
    s14 = sum(d)
    launch = 1.0 if nz <= 3 else 0.0
    f = {
        'log_last': math.log(last + 1.0),
        'log_m3': math.log(m3 + 1.0),
        'log_m7': math.log(m7 + 1.0),
        'slope': slope,
        'slope7': slope7,
        'slope_first': slope_first,
        'ts': ts,
        'slope_ma': slope_ma,
        'slope_ex': slope_ex,
        'sust': min(slope_first, slope7),
        'slope_diff': slope7 - slope_first,
        'pois_g': pg,
        'log_r75': math.log((m7 + 1.0) / (_mean(d[:7]) + 1.0)),
        'fav': fav,
        'sess': sess,
        'log_age': log_age,
        'log_visits': math.log(g['visits'] + 1.0),
        'log_need': math.log(max(1, 100000 - g['visits'])),
        'nz': float(nz),
        'launch': launch,
        'young': 1.0 if days <= 7 else 0.0,
        'spike': max(d) / max(1.0, m14),
        'max_med': max(d) / max(1.0, med),
        'max_m7': max(d) / max(1.0, m7),
        'cv': _std(d) / max(1.0, m14),
        'cv7': _std(d[-7:]) / max(1.0, m7),
        'last_m7': last / max(1.0, m7),
        'm7_m14': m7 / max(1.0, m14),
        'm3_m7': m3 / max(1.0, m7),
        'slope_fav': slope * fav * 10.0,
        'slope7_fav': slope7 * fav * 10.0,
        'ts_fav': ts * fav * 10.0,
        'slope_sess': slope * sess / 10.0,
        'ts_sess': ts * sess / 10.0,
        'fav_sess': fav * sess,
        'plat': plat,
        'est': est,
        'loglast_ts': math.log(last + 1.0) * ts,
        'loglast_slope': math.log(last + 1.0) * slope,
        'age_slope': log_age * slope,
        'fav_launch': fav * launch,
        'sess_launch': sess * launch,
        'loglast_launch': math.log(last + 1.0) * launch,
        'vis_over_sum14': math.log(g['visits'] + 1.0) - math.log(s14 + 1.0),
        'both_pos': 1.0 if (slope_first > 0.03 and slope7 > 0.03) else 0.0,
        'neg7': 1.0 if slope7 < 0 else 0.0,
        'zeros7': float(sum(1 for v in d[-7:] if v == 0)),
        'spike_x_slope': (max(d) / max(1.0, m14)) * slope,
    }
    return [f[k] for k in FEATURES]


# ------------------------------------------------------------------- model

_WEIGHTS = None


def _load_weights():
    global _WEIGHTS
    if _WEIGHTS is None:
        here = os.path.dirname(os.path.abspath(__file__))
        with open(os.path.join(here, 'weights.json')) as fh:
            _WEIGHTS = json.load(fh)
    return _WEIGHTS


def _tree_pred(node, xb):
    # node: [value] for a leaf, else [feature, bin_threshold, left, right]
    while len(node) > 1:
        j, th = node[0], node[1]
        node = node[2] if xb[j] <= th else node[3]
    return node[0]


def predict_log_fut(feats):
    """GBM forecast of log(future 30-day visits + 1)."""
    w = _load_weights()
    mu = w['mu']
    sd = w['sd']
    edges = w['edges']
    xb = []
    for j, v in enumerate(feats):
        z = (v - mu[j]) / sd[j]
        xb.append(bisect.bisect_left(edges[j], z))
    total = 0.0
    for tree in w['trees']:
        total += _tree_pred(tree, xb)
    return w['base'] + w['lr'] * total


# -------------------------------------------------------------- week kind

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


KMAP = {'none': 0, 'quiet': 2, 'normal': 5, 'viral': 10}


def solve_snapshot(snapshot):
    """Rank one snapshot's eligible games by breakout likelihood."""
    games = snapshot.get('games', [])
    msa, plat, est = snapshot_context(games)
    k = KMAP[classify_kind(msa, est)]
    if k == 0 or not games:
        return {"ranked": []}
    scored = []
    for g in games:
        if g['visits'] >= 25000:
            continue
        feats = game_features(g, plat, est)
        pred = predict_log_fut(feats)
        need = math.log(max(1, 100000 - g['visits']))
        scored.append((-(pred - need), g['id']))
    scored.sort()
    return {"ranked": [gid for _, gid in scored[:k]]}


# ---------------------------------------------------------------------- I/O

def _solve_file(in_path, out_path):
    try:
        with open(in_path) as fh:
            snapshot = json.load(fh)
        answer = solve_snapshot(snapshot)
    except Exception:
        answer = {"ranked": []}
    with open(out_path, 'w') as fh:
        json.dump(answer, fh)


def main(argv):
    if len(argv) == 3:
        _solve_file(argv[1], argv[2])
        return 0
    in_dir = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    out_dir = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    if os.path.isdir(in_dir):
        os.makedirs(out_dir, exist_ok=True)
        for name in sorted(os.listdir(in_dir)):
            if name.endswith('.in'):
                _solve_file(os.path.join(in_dir, name),
                            os.path.join(out_dir, name[:-3] + '.out'))
        return 0
    try:
        snapshot = json.load(sys.stdin)
        answer = solve_snapshot(snapshot)
    except Exception:
        answer = {"ranked": []}
    sys.stdout.write(json.dumps(answer))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
