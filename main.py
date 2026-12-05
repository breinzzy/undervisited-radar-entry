"""Undervisited Radar v3 — GBM breakout forecaster.

Reads one JSON snapshot of Roblox games (each with id, name, creator,
visits, favorites, avg_session_min, days_since_release and 14 daily
visit counts) and writes the ranked shortlist of eligible games
(visits < 25,000) most likely to pass 100,000 visits in the next 30 days.

Model: gradient-boosted regression (150 trees, depth 4, lr 0.08) on
log(future 30-day visits + 1), trained on the 12 public practice
snapshots. 50 features: per-game growth slopes (OLS, Theil-Sen,
moving-average, ex-max, Poisson MLE), staying-power signals
(favorites share, session length), age/level, spike/shape ratios,
platform drift ratios, plus sustain30 and launch_slope. A week-kind
classifier (platform drift) picks how many games to list: none -> 0,
quiet -> 2, normal -> 4, viral -> 10. Ranking score per game is the
predicted log future visits minus log(100,000 - visits).

Pure standard library, deterministic: same input always gives the same
bytes out. Run modes: directory mode (MAKEFUN_INPUT_DIR /
MAKEFUN_OUTPUT_DIR, defaults /input /output), two-argument single-file
mode, or stdin -> stdout.
"""
import json
import math
import os
import select
import sys
from bisect import bisect_left

FEATURES = [
    'log_last', 'log_m3', 'log_m7', 'slope', 'slope7', 'slope_first',
    'ts', 'slope_ma', 'slope_ex', 'sust', 'slope_diff', 'pois_g',
    'log_r75', 'fav', 'sess', 'log_age', 'log_visits', 'log_need',
    'nz', 'launch', 'young', 'spike', 'max_med', 'max_m7', 'cv', 'cv7',
    'last_m7', 'm7_m14', 'm3_m7', 'slope_fav', 'slope7_fav', 'ts_fav',
    'slope_sess', 'ts_sess', 'fav_sess', 'plat', 'est', 'loglast_ts',
    'loglast_slope', 'age_slope', 'fav_launch', 'sess_launch',
    'loglast_launch', 'vis_over_sum14', 'both_pos', 'neg7', 'zeros7',
    'spike_x_slope', 'sustain30', 'launch_slope',
]

KMAP = {'none': 0, 'quiet': 2, 'normal': 4, 'viral': 10}
WEIGHTS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            'weights.json')


def _ols_slope(xs, ys):
    """Least-squares slope of ys on xs (plain two-pass formula)."""
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = 0.0
    den = 0.0
    for x, y in zip(xs, ys):
        dx = x - mx
        num += dx * (y - my)
        den += dx * dx
    return num / den if den else 0.0


def _median(vals):
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return 0.0
    if n % 2:
        return s[n // 2]
    return (s[n // 2 - 1] + s[n // 2]) / 2.0


def _theil_sen(xs, ys):
    """Median of all pairwise slopes (robust trend)."""
    slopes = []
    n = len(xs)
    for i in range(n):
        for j in range(i + 1, n):
            slopes.append((ys[j] - ys[i]) / (xs[j] - xs[i]))
    return _median(slopes) if slopes else 0.0


def _pois_growth(d):
    """Poisson MLE growth rate for log mean = a + g*t, Newton steps."""
    n = len(d)
    if n == 0:
        return 0.0, 0.0
    a = math.log(sum(d) / n + 1.0)
    g = 0.0
    for _ in range(12):
        mu = [math.exp(a + g * t) for t in range(n)]
        r = [di - mi for di, mi in zip(d, mu)]
        ga = sum(r)
        gg = sum(ri * t for ri, t in zip(r, range(n)))
        haa = sum(mu)
        hag = sum(mi * t for mi, t in zip(mu, range(n)))
        hgg = sum(mi * t * t for mi, t in zip(mu, range(n)))
        det = haa * hgg - hag * hag
        if abs(det) < 1e-9:
            break
        da = (hgg * ga - hag * gg) / det
        dg = (haa * gg - hag * ga) / det
        a += da
        g += dg
        if abs(da) < 1e-6 and abs(dg) < 1e-6:
            break
    return g, a


def _std(vals, mean):
    n = len(vals)
    if n == 0:
        return 0.0
    return math.sqrt(sum((v - mean) ** 2 for v in vals) / n)


def snapshot_context(games):
    """Platform drift for the snapshot: (median slope, plat ratio, est ratio).

    msa is the median OLS slope of log(daily+1) over all games. plat is
    the platform's second-half / first-half daily visits; est is the
    same ratio over established games only (visits >= 25,000). Ratios
    fall back to 1.0 (neutral) when their denominator is zero, so a
    snapshot with no established games cannot crash the case.
    """
    if not games:
        return 0.0, 1.0, 1.0
    slopes = []
    tot_first = 0.0
    tot_second = 0.0
    est_first = 0.0
    est_second = 0.0
    for g in games:
        d = g.get('daily_visits') or []
        if len(d) >= 2:
            try:
                ly = [math.log(v + 1.0) for v in d]
            except ValueError:
                # A game with impossible daily counts (e.g. negative)
                # contributes nothing to the platform slope.
                ly = None
            if ly is not None:
                slopes.append(_ols_slope(list(range(len(d))), ly))
        first = sum(d[:7])
        second = sum(d[7:])
        tot_first += first
        tot_second += second
        if g.get('visits', 0) >= 25000:
            est_first += first
            est_second += second
    msa = _median(slopes) if slopes else 0.0
    plat = tot_second / tot_first if tot_first else 1.0
    est = est_second / est_first if est_first else 1.0
    return msa, plat, est


def classify_kind(msa, est):
    """Week kind from platform drift only (no outcome info)."""
    if msa < -0.008 and est < 1.02:
        return 'none'
    if msa > 0.025:
        return 'viral'
    if msa > 0.005:
        return 'normal'
    if msa > -0.008:
        return 'quiet'
    return 'none' if est < 1.0 else 'quiet'


def game_features(g, plat, est):
    """The 50 model features for one game, in FEATURES order."""
    d = [float(v) for v in (g.get('daily_visits') or [])]
    if not d:
        return [0.0] * len(FEATURES)
    n = len(d)
    nz = sum(1 for v in d if v > 0)
    last = d[-1]
    m3 = sum(d[-3:]) / len(d[-3:])
    m7 = sum(d[-7:]) / len(d[-7:])
    m14 = sum(d) / n
    ly = [math.log(v + 1.0) for v in d]
    xs = list(range(n))
    slope = _ols_slope(xs, ly)
    slope7 = _ols_slope(list(range(len(ly[-7:]))), ly[-7:])
    slope_first = _ols_slope(list(range(7)), ly[:7]) if n >= 7 else slope
    ts = _theil_sen(xs, ly)
    # 3-day moving-average slope (convolve with uniform 1/3 weights)
    ma = []
    for i in range(n - 2):
        ma.append(d[i] * (1.0 / 3.0) + d[i + 1] * (1.0 / 3.0)
                  + d[i + 2] * (1.0 / 3.0))
    slope_ma = _ols_slope(list(range(len(ma))),
                          [math.log(v + 1.0) for v in ma]) if ma else 0.0
    # slope with the single biggest day removed
    idx = max(range(n), key=lambda i: d[i])
    keep = [i for i in range(n) if i != idx]
    slope_ex = _ols_slope(keep, [ly[i] for i in keep]) if len(keep) >= 2 else 0.0
    pois_g, _ = _pois_growth(d)
    fav = g.get('favorites', 0) / max(1, g.get('visits', 0))
    sess = g.get('avg_session_min', 0)
    days = g.get('days_since_release', 1)
    log_age = math.log(max(1, days))
    visits = g.get('visits', 0)
    log_need = math.log(max(1, 100000 - visits))
    launch = 1.0 if nz <= 3 else 0.0
    young = 1.0 if days <= 7 else 0.0
    med = _median(d)
    s14 = sum(d)
    log_last = math.log(last + 1.0)
    # extra v3 features: sustain last-day level for 30 days vs the need,
    # and the slope over nonzero days only (launch shape)
    sustain30 = math.log(last * 30.0 + 1.0) - log_need
    nz_idx = [i for i in range(n) if d[i] > 0]
    if len(nz_idx) >= 2:
        launch_slope = _ols_slope(nz_idx, [ly[i] for i in nz_idx])
    else:
        launch_slope = slope
    return [
        log_last, math.log(m3 + 1.0), math.log(m7 + 1.0),
        slope, slope7, slope_first, ts, slope_ma, slope_ex,
        min(slope_first, slope7), slope7 - slope_first, pois_g,
        math.log((m7 + 1.0) / (sum(d[:7]) / len(d[:7]) + 1.0)),
        fav, sess, log_age, math.log(visits + 1.0), log_need,
        float(nz), launch, young,
        max(d) / max(1.0, m14),
        max(d) / max(1.0, med), max(d) / max(1.0, m7),
        _std(d, m14) / max(1.0, m14),
        _std(d[-7:], m7) / max(1.0, m7),
        last / max(1.0, m7), m7 / max(1.0, m14), m3 / max(1.0, m7),
        slope * fav * 10.0, slope7 * fav * 10.0, ts * fav * 10.0,
        slope * sess / 10.0, ts * sess / 10.0,
        fav * sess, plat, est,
        log_last * ts, log_last * slope, log_age * slope,
        fav * launch, sess * launch, log_last * launch,
        math.log(visits + 1.0) - math.log(s14 + 1.0),
        1.0 if (slope_first > 0.03 and slope7 > 0.03) else 0.0,
        1.0 if slope7 < 0 else 0.0,
        float(sum(1 for v in d[-7:] if v == 0)),
        (max(d) / max(1.0, m14)) * slope,
        sustain30, launch_slope,
    ]


def load_weights():
    with open(WEIGHTS_PATH) as fh:
        return json.load(fh)


def predict(w, feats):
    """GBM regression prediction: standardize, bin, walk the trees."""
    xb = []
    for j, x in enumerate(feats):
        sd = w['sd'][j] or 1.0
        z = (x - w['mu'][j]) / sd
        xb.append(bisect_left(w['edges'][j], z))
    pred = w['base']
    for tree in w['trees']:
        node = tree
        while len(node) > 1:
            j, th, left, right = node
            node = left if xb[j] <= th else right
        pred += w['lr'] * node[0]
    return pred


def rank_snapshot(snapshot, w):
    """Rank eligible games in one snapshot; returns the id list."""
    games = snapshot.get('games') or []
    if not games:
        return []
    msa, plat, est = snapshot_context(games)
    kind = classify_kind(msa, est)
    k = KMAP[kind]
    if k == 0:
        return []
    scored = []
    for g in games:
        visits = g.get('visits', 0)
        if visits >= 25000:
            continue
        try:
            feats = game_features(g, plat, est)
            pred = predict(w, feats)
        except Exception:
            # One malformed game must not zero the whole case: skip it
            # and rank the remaining games.
            continue
        score = pred - math.log(max(1, 100000 - visits))
        scored.append((-score, g['id']))
    scored.sort()
    return [gid for _, gid in scored[:k]]


def run_case(data, w):
    """One snapshot dict -> {"ranked": [...]}; never raises."""
    try:
        snapshot = json.loads(data) if isinstance(data, str) else data
        return {"ranked": rank_snapshot(snapshot, w)}
    except Exception:
        return {"ranked": []}


def run_file(in_path, out_path, w):
    try:
        with open(in_path) as fh:
            data = fh.read()
        result = run_case(data, w)
    except Exception:
        result = {"ranked": []}
    parent = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(parent, exist_ok=True)
    with open(out_path, 'w') as fh:
        json.dump(result, fh)
        fh.write('\n')


def main(argv):
    w = load_weights()
    if len(argv) == 3:
        run_file(argv[1], argv[2], w)
        return 0
    # stdin mode only when data is actually waiting (never block)
    if select.select([sys.stdin], [], [], 0)[0]:
        data = sys.stdin.read()
        if data.strip():
            json.dump(run_case(data, w), sys.stdout)
            sys.stdout.write('\n')
            return 0
    in_dir = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    out_dir = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith('.in'):
            continue
        run_file(os.path.join(in_dir, name),
                 os.path.join(out_dir, name[:-3] + '.out'), w)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
