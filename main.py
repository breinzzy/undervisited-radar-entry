#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one JSON snapshot of Roblox game records and writes a ranked shortlist
of game ids (at most 10, each under 25,000 total visits) most likely to pass
100,000 visits within the 30 days after the snapshot.

How it works (fitted on the 12 public practice snapshots):
  * Each game gets a gradient-boosted-tree forecast of log(future 30-day
    visits) from its 14 daily counts, favorites share, session length, age
    and total visits. The trees were fitted offline; their weights live in
    weights.json beside this file (a text data file).
  * Games are ranked by forecast minus log(visits still needed to reach
    100,000): the forecast relative to the gap it must close.
  * The snapshot's week kind is read from the platform drift (the median
    daily-growth slope over all games, and the established games' second-half
    vs first-half visits). A week where nothing broke out gets an empty
    list (any pick scores 0 there); quiet weeks get 2 picks, normal weeks 5,
    viral weeks 10. Picking fewer, surer games beats a long diluted list
    when only a few games break out, because every extra pick grows the
    score's denominator.
  * One-day spikes are distrusted: the forecast uses robust slopes (Theil-Sen,
    3-day moving average, slope with the biggest day removed) so a single
    spike day cannot fake sustained growth, and favorites/session tell a
    real grower (growth that lasts) from a fading one.

Runs with the standard library only, deterministically, well inside the
2-second cap. Entry point for the grader: every *.in file in
$MAKEFUN_INPUT_DIR (else /input) is answered with a *.out file in
$MAKEFUN_OUTPUT_DIR (else /output). With two arguments it answers one
input file to one output file; with data on stdin it answers on stdout.
"""

import json
import math
import os
import statistics
import sys

# ---------------------------------------------------------------- features

FEATURES = [
    'log_last', 'log_m3', 'log_m7', 'slope', 'slope7', 'slope_first',
    'ts', 'slope_ma', 'slope_ex', 'sust', 'slope_diff', 'pois_g',
    'log_r75', 'fav', 'sess', 'log_age', 'log_visits', 'log_need', 'nz',
    'launch', 'young', 'spike', 'max_med', 'max_m7', 'cv', 'cv7',
    'last_m7', 'm7_m14', 'm3_m7', 'slope_fav', 'slope7_fav', 'ts_fav',
    'slope_sess', 'ts_sess', 'fav_sess', 'plat', 'est', 'loglast_ts',
    'loglast_slope', 'age_slope', 'fav_launch', 'sess_launch',
    'loglast_launch', 'vis_over_sum14', 'both_pos', 'neg7', 'zeros7',
    'spike_x_slope',
]


def _ols_slope(xs, ys):
    """Least-squares slope of ys on xs (degree-1 fit)."""
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den else 0.0


def _theil_sen(xs, ys):
    slopes = []
    for i in range(len(xs)):
        for j in range(i + 1, len(xs)):
            slopes.append((ys[j] - ys[i]) / (xs[j] - xs[i]))
    return statistics.median(slopes) if slopes else 0.0


def _pois_growth(d):
    """Poisson MLE growth rate for log mean = a + g*t (Newton steps)."""
    n = len(d)
    t = list(range(n))
    a = math.log(sum(d) / n + 1.0)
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


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _pstdev(xs):
    if not xs:
        return 0.0
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))


def game_features(g, plat, est):
    """The 48 features the forecast was fitted on, in FEATURES order."""
    d = [float(v) for v in g['daily_visits']]
    n = len(d)
    if n == 0:
        return [0.0] * len(FEATURES)
    nz = sum(1 for v in d if v > 0)
    last = d[-1]
    m3 = _mean(d[-3:])
    m7 = _mean(d[-7:])
    m14 = _mean(d)
    ly = [math.log(v + 1.0) for v in d]
    xs = list(range(n))
    slope = _ols_slope(xs, ly)
    slope7 = _ols_slope(list(range(7)), ly[-7:])
    slope_first = _ols_slope(list(range(7)), ly[:7]) if n >= 7 else slope
    ts = _theil_sen(xs, ly)
    ma = [(d[i] + d[i + 1] + d[i + 2]) / 3.0 for i in range(n - 2)] if n >= 3 else list(d)
    slope_ma = _ols_slope(list(range(len(ma))), [math.log(v + 1.0) for v in ma])
    imax = max(range(n), key=lambda i: d[i])
    keep = [i for i in range(n) if i != imax]
    slope_ex = _ols_slope(keep, [ly[i] for i in keep]) if len(keep) >= 2 else slope
    pg = _pois_growth(d)
    visits = g['visits']
    fav = g['favorites'] / max(1, visits)
    sess = g['avg_session_min']
    med = statistics.median(d)
    spike = max(d) / max(1.0, m14)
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
        'log_age': math.log(g['days_since_release']),
        'log_visits': math.log(visits + 1.0),
        'log_need': math.log(max(1, 100000 - visits)),
        'nz': nz,
        'launch': 1.0 if nz <= 3 else 0.0,
        'young': 1.0 if g['days_since_release'] <= 7 else 0.0,
        'spike': spike,
        'max_med': max(d) / max(1.0, med),
        'max_m7': max(d) / max(1.0, m7),
        'cv': _pstdev(d) / max(1.0, m14),
        'cv7': _pstdev(d[-7:]) / max(1.0, m7),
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
        'age_slope': math.log(g['days_since_release']) * slope,
        'fav_launch': fav * (1.0 if nz <= 3 else 0.0),
        'sess_launch': sess * (1.0 if nz <= 3 else 0.0),
        'loglast_launch': math.log(last + 1.0) * (1.0 if nz <= 3 else 0.0),
        'vis_over_sum14': math.log(visits + 1.0) - math.log(sum(d) + 1.0),
        'both_pos': 1.0 if (slope_first > 0.03 and slope7 > 0.03) else 0.0,
        'neg7': 1.0 if slope7 < 0 else 0.0,
        'zeros7': float(sum(1 for v in d[-7:] if v == 0)),
        'spike_x_slope': spike * slope,
    }
    return [f[k] for k in FEATURES]


def snapshot_context(games):
    """Platform drift: median growth slope over all games, and the
    established games' second-half vs first-half daily visits."""
    if not games:
        return 0.0, 1.0, 1.0
    slopes = []
    for g in games:
        d = [float(v) for v in g['daily_visits']]
        if not d:
            continue
        ly = [math.log(v + 1.0) for v in d]
        slopes.append(_ols_slope(list(range(len(d))), ly))
    msa = statistics.median(slopes) if slopes else 0.0
    n = len(games[0]['daily_visits']) if games and games[0]['daily_visits'] else 14
    h = n // 2
    tot_first = tot_last = est_first = est_last = 0.0
    for g in games:
        d = g['daily_visits']
        tot_first += sum(d[:h])
        tot_last += sum(d[h:])
        if g['visits'] >= 25000:
            est_first += sum(d[:h])
            est_last += sum(d[h:])
    plat = tot_last / tot_first if tot_first else 1.0
    est = est_last / est_first if est_first else 1.0
    return msa, plat, est


def week_kind(msa, est):
    """quiet / normal / viral / none, from the platform drift."""
    if msa < -0.008 and est < 1.02:
        return 'none'
    if msa > 0.025:
        return 'viral'
    if msa > 0.005:
        return 'normal'
    if msa > -0.008:
        return 'quiet'
    return 'none' if est < 1.0 else 'quiet'


K_PER_KIND = {'none': 0, 'quiet': 2, 'normal': 5, 'viral': 10}

# ---------------------------------------------------------------- model


def _load_weights():
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, 'weights.json'), 'r', encoding='utf-8') as fh:
        return json.load(fh)


def _bin_value(v, edges):
    # index of the first edge >= v (same as searchsorted on the left)
    lo, hi = 0, len(edges)
    while lo < hi:
        mid = (lo + hi) // 2
        if edges[mid] < v:
            lo = mid + 1
        else:
            hi = mid
    return lo


def _tree_value(node, binned):
    while len(node) == 4:
        f, t, left, right = node
        node = left if binned[f] <= t else right
    return node[0]


def forecast(weights, feats):
    """Gradient-boosted-tree forecast of log(future 30-day visits)."""
    mu = weights['mu']
    sd = weights['sd']
    edges = weights['edges']
    binned = [_bin_value((x - m) / s, e) for x, m, s, e in zip(feats, mu, sd, edges)]
    total = weights['base']
    for tree in weights['trees']:
        total += weights['lr'] * _tree_value(tree, binned)
    return total


# ---------------------------------------------------------------- ranking


def rank_snapshot(snapshot, weights):
    games = snapshot['games']
    msa, plat, est = snapshot_context(games)
    kind = week_kind(msa, est)
    k = K_PER_KIND[kind]
    if k == 0:
        return []
    scored = []
    for g in games:
        if g['visits'] >= 25000:
            continue
        feats = game_features(g, plat, est)
        pred = forecast(weights, feats)
        need = math.log(max(1, 100000 - g['visits']))
        scored.append((-(pred - need), g['id']))
    scored.sort()
    return [gid for _, gid in scored[:k]]


# ---------------------------------------------------------------- I/O


def answer_text(snapshot, weights):
    return json.dumps({'ranked': rank_snapshot(snapshot, weights)}) + '\n'


def main(argv):
    weights = _load_weights()
    if len(argv) == 3:
        with open(argv[1], 'r', encoding='utf-8') as fh:
            snapshot = json.load(fh)
        with open(argv[2], 'w', encoding='utf-8') as fh:
            fh.write(answer_text(snapshot, weights))
        return 0
    in_dir = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    out_dir = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    cases = []
    if os.path.isdir(in_dir):
        cases = sorted(f for f in os.listdir(in_dir) if f.endswith('.in'))
    if cases:
        os.makedirs(out_dir, exist_ok=True)
        for name in cases:
            try:
                with open(os.path.join(in_dir, name), 'r', encoding='utf-8') as fh:
                    snapshot = json.load(fh)
                text = answer_text(snapshot, weights)
            except Exception:
                text = '{"ranked": []}\n'
            out_name = name[:-3] + '.out' if name.endswith('.in') else name + '.out'
            with open(os.path.join(out_dir, out_name), 'w', encoding='utf-8') as fh:
                fh.write(text)
        return 0
    data = sys.stdin.read()
    if not data.strip():
        return 0
    snapshot = json.loads(data)
    sys.stdout.write(answer_text(snapshot, weights))
    return 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv))
