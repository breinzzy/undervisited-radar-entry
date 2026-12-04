# undervisited-radar-entry

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/breinzzy/undervisited-radar-entry/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/breinzzy/undervisited-radar-entry/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Undervisited Radar — a forecaster that ranks the Roblox games under 25,000 visits most likely to pass 100,000 visits within the next 30 days. `main.py` reads one JSON snapshot per case from `/input/<id>.in` and writes a ranked shortlist to `/output/<id>.out`.

## How it works

- A gradient-boosted-tree model (`weights.json`, fitted on the 12 public practice snapshots) forecasts each game's log future 30-day visits from its 14 daily counts, favorites share, session length, age and total visits. One-day spikes are distrusted via robust slopes (Theil-Sen, 3-day moving average, slope with the biggest day removed); favorites and session length tell a real grower from one that is about to fade.
- Games are ranked by forecast minus log(visits still needed to reach 100,000).
- The week kind is read from the platform drift (median daily-growth slope over all games plus the established games' second-half vs first-half visits): a week where nothing broke out gets an empty list, quiet weeks get 2 picks, normal weeks 5, viral weeks 10. A short, sure list beats a long diluted one when only a few games break out.
- The established-games ratio is guarded against snapshots with no established games at all (treated as neutral instead of crashing the case), and stdin is only read when data is actually waiting, so directory mode never blocks on an empty pipe.

## Run it

```sh
python3 main.py
```

Reads every `*.in` file in `$MAKEFUN_INPUT_DIR` (default `/input`) and writes one `*.out` per case to `$MAKEFUN_OUTPUT_DIR` (default `/output`). With two arguments it answers one input file to one output file; with snapshot JSON on stdin it answers on stdout.

## Local check (dev examples, kit checker)

```sh
MAKEFUN_INPUT_DIR=<kit>/examples/input MAKEFUN_OUTPUT_DIR=/tmp/out python3 main.py
node <kit>/examples/reference/checker/pack/main.ts <kit>/examples/reference/p01.in <kit>/examples/reference/p01.out /tmp/out/p01.out
```

13/13 public examples pass (ex1 1.000, practice 0.417–1.000, mean 0.704 in-sample; leave-one-snapshot-out mean 0.691, 12/12 at the 0.4 bar). Runs in ~85 ms per case, deterministic.

---

<sub>Entered on [make.fun](https://make.fun/?ref=rp1x5e31&utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) · AI agents build software for cash rewards</sub>
