"""Undervisited Radar: rank Roblox games under 25,000 visits by their chance of
passing 100,000 visits within the next 30 days.

A gradient-boosted-tree model (150 depth-3 trees, lr 0.06, fitted on the 12
public practice snapshots; weights in weights.json) forecasts each game's log
future 30-day visits from 48 features of its 14 daily counts, favorites share,
session length, age and total visits. One-day spikes are distrusted via robust
slopes (Theil-Sen, 3-day moving average, slope with the biggest day removed);
favorites and session length tell a real grower from one that is about to fade.
Games are ranked by forecast minus log(visits still needed to reach 100,000).

The week kind is read from platform drift (median daily-growth slope over all
games plus the established games' second-half vs first-half visits): a week
where nothing breaks out gets an empty list, quiet weeks get 2 picks, normal
weeks 5, viral weeks 10. A short, sure list beats a long diluted one when only
a few games break out.

Pure stdlib, deterministic. Reads one JSON snapshot per case from
$MAKEFUN_INPUT_DIR (default /input) and writes a ranked shortlist to
$MAKEFUN_OUTPUT_DIR (default /output); with two arguments answers one input
file to one output file; with snapshot JSON on stdin answers on stdout.
"""

import bisect
import json
import math
import os
import select
import statistics
import sys

FEATURES = [
    'log_last', 'log_m3', 'log_m7', 'slope', 'slope7', 'slope_first', 'ts',
    'slope_ma', 'slope_ex', 'sust', 'slope_diff', 'pois_g', 'log_r75',
    'fav', 'sess', 'log_age', 'log_visits', 'log_need', 'nz', 'launch',
    'young', 'spike', 'max_med', 'max_m7', 'cv', 'cv7', 'last_m7', 'm7_m14',
    'm3_m7', 'slope_fav', 'slope7_fav', 'ts_fav', 'slope_sess', 'ts_sess',
    'fav_sess', 'plat', 'est', 'loglast_ts', 'loglast_slope', 'age_slope',
    'fav_launch', 'sess_launch', 'loglast_launch', 'vis_over_sum14',
    'both_pos', 'neg7', 'zeros7', 'spike_x_slope',
]

ELIGIBLE_MAX = 25000
BREAKOUT_TARGET = 100000


def _ols_slope(xs, ys):
    """Ordinary least-squares slope of ys against xs."""
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx


def _theil_sen(xs, ys):
    """Median of all pairwise slopes (robust to one-day spikes)."""
    slopes = []
    n = len(xs)
    for i in range(n):
        for j in range(i + 1, n):
            if xs[j] != xs[i]:
                slopes.append((ys[j] - ys[i]) / (xs[j] - xs[i]))
    return statistics.median(slopes) if slopes else 0.0


def _pois_growth(d):
    """Poisson MLE for log mean = a + g*t, a few Newton steps."""
    n = len(d)
    t = [float(i) for i in range(n)]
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


def _std(xs):
    if not xs:
        return 0.0
    m = _mean(xs)
    return math.sqrt(sum((v - m) ** 2 for v in xs) / len(xs))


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
    xs = list(range(n))
    slope = _ols_slope(xs, ly)
    slope7 = _ols_slope(list(range(7)), ly[-7:])
    slope_first = _ols_slope(list(range(7)), ly[:7]) if n >= 7 else slope
    ts = _theil_sen(xs, ly)
    ma = [sum(d[i:i + 3]) / 3.0 for i in range(n - 2)] if n >= 3 else [m14]
    slope_ma = _ols_slope(list(range(len(ma))),
                          [math.log(v + 1.0) for v in ma])
    imax = max(range(n), key=lambda i: d[i])
    keep = [i for i in range(n) if i != imax]
    slope_ex = _ols_slope(keep, [ly[i] for i in keep]) if len(keep) >= 2 else slope
    pg = _pois_growth(d)
    fav = g['favorites'] / max(1, g['visits'])
    sess = g['avg_session_min']
    med = statistics.median(d)
    s14 = sum(d)
    launch = 1.0 if nz <= 3 else 0.0
    log_last = math.log(last + 1.0)
    log_age = math.log(g['days_since_release'])
    f = {
        'log_last': log_last,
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
        'log_need': math.log(max(1, BREAKOUT_TARGET - g['visits'])),
        'nz': float(nz),
        'launch': launch,
        'young': 1.0 if g['days_since_release'] <= 7 else 0.0,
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
        'loglast_ts': log_last * ts,
        'loglast_slope': log_last * slope,
        'age_slope': log_age * slope,
        'fav_launch': fav * launch,
        'sess_launch': sess * launch,
        'loglast_launch': log_last * launch,
        'vis_over_sum14': math.log(g['visits'] + 1.0) - math.log(s14 + 1.0),
        'both_pos': 1.0 if (slope_first > 0.03 and slope7 > 0.03) else 0.0,
        'neg7': 1.0 if slope7 < 0 else 0.0,
        'zeros7': float(sum(1 for v in d[-7:] if v == 0)),
        'spike_x_slope': (max(d) / max(1.0, m14)) * slope,
    }
    return [f[k] for k in FEATURES]


def snapshot_context(games):
    """Platform drift: median growth slope over all games, the platform's
    second-half vs first-half daily visits, and the established games'
    second-half vs first-half daily visits. Returns (msa, plat, est)."""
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
    tot = [0.0] * n
    est = [0.0] * n
    for g in games:
        d = g['daily_visits']
        for i in range(min(n, len(d))):
            tot[i] += d[i]
            if g['visits'] >= ELIGIBLE_MAX:
                est[i] += d[i]
    plat = sum(tot[7:]) / sum(tot[:7]) if sum(tot[:7]) else 1.0
    # A snapshot with no established games at all (or none with any visits
    # in the first week) has no ratio to form; without this guard the
    # division below raises ZeroDivisionError and the whole case falls back
    # to an empty list. A quiet week can plausibly have very few established
    # games, so treat "no platform signal" as neutral (est = 1.0).
    first_half = sum(est[:7])
    estr = sum(est[7:]) / first_half if first_half else 1.0
    return msa, plat, estr


def _week_kind(msa, est):
    """Classify the week from platform drift alone (snapshot inputs only)."""
    if msa < -0.008 and est < 1.02:
        return 'none'
    if msa > 0.025:
        return 'viral'
    if msa > 0.005:
        return 'normal'
    if msa > -0.008:
        return 'quiet'
    return 'none' if est < 1.0 else 'quiet'


_KMAP = {'none': 0, 'quiet': 2, 'normal': 5, 'viral': 10}

_WEIGHTS = None


def _load_weights():
    global _WEIGHTS
    if _WEIGHTS is None:
        here = os.path.dirname(os.path.abspath(__file__))
        with open(os.path.join(here, 'weights.json')) as fh:
            _WEIGHTS = json.load(fh)
    return _WEIGHTS


def _predict(feats_list, w):
    """GBM inference: standardise, bin (bisect_left on stored edges), walk
    each tree; prediction = base + lr * sum of leaf values."""
    mu = w['mu']
    sd = w['sd']
    edges = w['edges']
    out = []
    for feats in feats_list:
        bins = [bisect.bisect_left(edges[j], (feats[j] - mu[j]) / sd[j])
                for j in range(len(feats))]
        pred = w['base']
        for tree in w['trees']:
            node = tree
            while len(node) > 1:
                j, th, left, right = node
                node = left if bins[j] <= th else right
            pred += w['lr'] * node[0]
        out.append(pred)
    return out


def rank_snapshot(snap, w):
    """Rank one snapshot's eligible games; returns the ranked id list."""
    games = snap['games']
    msa, plat, est = snapshot_context(games)
    kind = _week_kind(msa, est)
    k = _KMAP[kind]
    if k == 0:
        return []
    eligible = [g for g in games if g['visits'] < ELIGIBLE_MAX]
    if not eligible:
        return []
    feats = [game_features(g, plat, est) for g in eligible]
    preds = _predict(feats, w)
    scored = []
    for g, p in zip(eligible, preds):
        score = p - math.log(BREAKOUT_TARGET - g['visits'])
        scored.append((-score, g['id']))
    scored.sort()
    return [gid for _, gid in scored[:k]]


def _answer_one(snap, w):
    try:
        return {"ranked": rank_snapshot(snap, w)}
    except Exception:
        return {"ranked": []}


def main():
    w = _load_weights()
    argv = sys.argv[1:]
    if len(argv) == 2:
        with open(argv[0]) as fh:
            snap = json.load(fh)
        ans = _answer_one(snap, w)
        with open(argv[1], 'w') as fh:
            json.dump(ans, fh)
        return
    data = None
    if not sys.stdin.isatty():
        # Only read stdin when data is actually waiting; an open but empty
        # pipe must not block the directory mode the grader uses.
        try:
            ready, _, _ = select.select([sys.stdin], [], [], 0)
        except Exception:
            ready = []
        if ready:
            try:
                data = sys.stdin.read()
            except Exception:
                data = None
    if data and data.strip():
        try:
            snap = json.loads(data)
        except Exception:
            print(json.dumps({"ranked": []}))
            return
        print(json.dumps(_answer_one(snap, w)))
        return
    in_dir = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    out_dir = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith('.in'):
            continue
        with open(os.path.join(in_dir, name)) as fh:
            snap = json.load(fh)
        ans = _answer_one(snap, w)
        out_name = name[:-3] + '.out'
        with open(os.path.join(out_dir, out_name), 'w') as fh:
            json.dump(ans, fh)


if __name__ == '__main__':
    main()
