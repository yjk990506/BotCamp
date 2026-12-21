# 04 · AI vs AI: Tag

Two bots play tag. **The Chaser (red) wins if it touches the Evader (cyan). The Evader wins if it is still free after 20 seconds.**
Each bot has its own network and learns only by playing the other. At the start neither knows anything; everything they do in the
video is decided by the trained networks.

[![AI vs AI: Tag](https://img.youtube.com/vi/3ocUoO1vLdI/maxresdefault.jpg)](https://youtu.be/3ocUoO1vLdI)

Video: https://youtu.be/3ocUoO1vLdI

## Rules (try 4, the version in the video's final games)
- 18 x 18 court, 3 to 5 square boxes (2 x 2 or 3 x 3, two blocks high) placed at random every game; the court always stays one connected space.
  A ceiling three blocks up stops anyone climbing on top. The two bots start 6 to 10 blocks apart, at the same moment, facing random ways.
- A game lasts 20 s (200 decisions, one every 0.1 s = two game ticks). The Chaser wins by a hit on the Evader: within 3 blocks, crosshair on
  the Evader, no block between them. Otherwise the Evader wins. There is no draw.
- The Evader has Speed II (+40% movement speed). Without it a hand-written Chaser caught a hand-written Evader in 97% of games on an earlier,
  larger map, so the game is unwinnable for the Evader at equal speed.
- Both bots always know where the other one is (try 2 showed what happens without it: the Evader learns to hide, which is hide-and-seek, not tag).
- One decision = move (7: none, forward, back, left, right, two diagonals) x jump (2) x turn (5) x hit (2) x block (3, unused when there are no blocks).

What a bot sees (76 numbers, `features()` in `tag_env.js`): which role it is, its heading, position, speed, time left; where the other bot is,
how far, which way it faces and moves (when it cannot see it, where and how long ago it last saw it); 16 distance rays all round at eye height and 16 at foot height; and, for the block rules of try 1,
its block count, digging progress and which rays end on wool.

## Reward
| Bot | When | Reward |
|---|---|---|
| winner / loser | end of the game | +1 / -1 |
| Evader | every 0.1 s while the game runs | +0.003 (at most +0.6 in a full game) |
| Chaser | every 0.1 s while the game runs | -0.003 |

## Training
PPO, one network per role (`train.py`): input 76 -> 256 (tanh) -> GRU 256 -> one output head per action part. The critic, used only in training,
sees the bot's own input plus the whole game state (both positions, headings, speeds, time). 128 courts, 128 steps per round, hidden state carried in
chunks of 16 steps, 3 passes, learning rate 3e-4, discount 0.995, GAE 0.95, clip 0.2, entropy 0.01.

The roles take turns: for 10 rounds the Chaser learns while the Evader is frozen, then the other way round. The frozen side plays one of its
own 10 most recent snapshots each round. Actions are sampled, in training and in the video.

Training runs in a copy of the game without a Minecraft server (`tag_env.js`): Minecraft's movement physics from the library Mineflayer uses
(prismarine-physics), the same court and the same hit rule. The final games were then played on a real Minecraft 1.21.4 server by the trained
networks (`tag_real.js`): the server moves the two real clients and decides the hit, and the copy's code builds what the networks see.

Try 4: 2,000 rounds, 404,784 games, 65.5 M decisions, 2.8 h on 4 CPU cores. Command:
```
python train.py --out runs/try4 --seed 1 --envs 128 --procs 4 --threads 4 --eval_every 50 --eval_games 64 --Tgame 20 --alt 10 --surv 0.003 \
  --full 1 --rspeed 2 --half 9 --boxes 3,5 --box 2,3 --walls 0,0 --pillars 0,0 --dist 6,10 --wool 0 --iters 2000
```

## Results
512 games per model in the copy, actions sampled (`python play.py models/<model> --games 512 --vs-script`). "Hand-written" bots are fixed
opponents for testing only (never trained against): the hand-written Chaser takes the shortest path to the Evader, the hand-written Evader
picks the heading that keeps it farthest from the Chaser.

| Model | Rounds | Chaser wins (network vs network) | Mean game | Chaser network vs hand-written Evader | Evader network survives the hand-written Chaser |
|---|---|---|---|---|---|
| `round0000.pt` | 0 | 29.3% | 16.4 s | 0.2% | 0.0% |
| `round0050.pt` | 50 | 98.0% | 3.6 s | 48.4% | 0.0% |
| `round0150.pt` | 150 | 94.7% | 4.9 s | 82.0% | 2.1% |
| `round0300.pt` | 300 | 90.4% | 6.1 s | 91.6% | 10.5% |
| `round0600.pt` | 600 | 95.5% | 5.5 s | 98.6% | 24.4% |
| `round1000.pt` | 1,000 | 72.9% | 10.2 s | 99.6% | 42.2% |
| `round1400.pt` | 1,400 | 51.2% | 13.6 s | 99.6% | 63.1% |
| `round2000.pt` | 2,000 | 38.7% | 14.9 s | 99.6% | 74.0% |

At round 0 both bots act at random; the Chaser's 29% are random hits that happen to land. The Chaser learns first (98% after 50 rounds); the Evader
needs far longer, and its answer is to keep a box between itself and the Chaser and circle it. The percentages in the video are from the
64-game tests in `training_logs/try4_eval.csv`, so they differ from this table by a few points.

On the real server with `round2000.pt`: 16 filmed games, Chaser 8, Evader 8. An earlier test of 24 games: Chaser 11.

## The four tries
The video tells the project as four tries; each ended on a problem the next one changed. Models of the last round of tries 1-3 are in
`models/earlier_tries/`, their logs in `training_logs/`. They were trained with earlier versions of the same files; this code runs them
(the settings are stored in each model file), but its numbers can differ slightly from their logs.

| Try | Rules | What happened | Chaser wins at the end (256 games, this code) |
|---|---|---|---|
| 1 | 5 min games, 18 x 18 room with short stone walls and pillars, both carry 16 wool blocks (place / break, 1.2 s per block), each sees only ahead, no Speed, both learn at once, reward +1 / -1 only, 2,500 rounds | the Evader walls itself in with wool, the Chaser learns to dig through; in 5 minutes the Chaser always gets in | 99.6% |
| 2 | 20 s, each sees only ahead, roles take turns, survival reward; three stages of 800 rounds: 18 x 18 room with a few pillars, then a 24 x 24 room with walls, then the same with 3 planks each (3 s to break) | the Evader learns to hide behind walls; a frozen Evader still wins a quarter of the games: hide-and-seek, not tag | 60.2% |
| 3 | 24 x 24 room with walls, both always know where the other is, Evader Speed II, 2,000 rounds | the Evader runs, but the room is so big that the two are rarely close (on the server: 1.4 s per game within 5 blocks) | 56.2% |
| 4 | the rules above | real tag around the boxes (in the copy: 8.1 s per game within 5 blocks; on the server 6.9 s) | 38.7% |

## Files
| Path | What |
|---|---|
| `tag_env.js` | the game: court, rules, rewards, what the bots see, the hand-written test bots. The copy used for training |
| `tag_real.js` | the same game on a real server with two Mineflayer clients; also replays a recorded game from the copy (puppet mode) |
| `train.py` | PPO with one GRU network per role |
| `play.py` | play games with a model in the copy (`--vs-script` adds the hand-written opponents) or on a real server (`--real`) |
| `record_sim.py`, `replay_in_minecraft.py` | record games in the copy and show them in Minecraft: how tries 1 and 2 were filmed (marked "replay of a training game" in the video) |
| `models/` | try 4 after 0, 50, 150, 300, 600, 1,000, 1,400 and 2,000 rounds; `earlier_tries/` the last model of tries 1-3 |
| `training_logs/` | `*_log.csv`: one row per round; `*_eval.csv`: the fixed-opponent tests every 50 rounds (try 1: every 100) |

## Reproduce
Node 20+, Python 3.10+ with `torch` and `numpy`. The copy needs no Minecraft.

```
npm install
python play.py models/round2000.pt --games 512 --vs-script
python train.py --out runs/try4 --seed 1 --Tgame 20 --alt 10 --surv 0.003 --full 1 --rspeed 2 --half 9 --boxes 3,5 --box 2,3 --walls 0,0 --pillars 0,0 --dist 6,10 --wool 0 --iters 2000
```

Training is not deterministic across machines, so a rerun will not match the logs number for number.

On a real server (the filming server from [`common/minecraft/`](../../common/minecraft/): game port 25566, RCON 25576, with
`node ../../common/minecraft/patch_mineflayer.js` run after `npm install`). The court is built at x 8000, z 0 (`T_X`, `T_Z`, `T_Y` to move it);
`T_SET=o_lotw` gives the look of the video, `T_NAMES=Chaser,Evader` shows the roles over the heads:

```
export RCON_PASSWORD=<rcon.password of your server>
python play.py models/round2000.pt --real --games 16 --record games
```

The footage was made from such games with the Flashback replay method described in [`common/recording/`](../../common/recording/).
