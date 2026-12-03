# 01 · 1 AI vs 100 Zombies

One bot, an iron sword, a shield, and 100 zombies in a walled 24x24 arena. The bot starts with a random neural network and
learns only from reward (PPO). Everything it does in the video is decided by the trained network.

[![1 AI vs 100 Zombies](https://img.youtube.com/vi/anQTqGqnG2M/maxresdefault.jpg)](https://youtu.be/anQTqGqnG2M)

Video: https://youtu.be/anQTqGqnG2M

## Rules
- Kit: iron sword + shield. No armour, no potions.
- The bot never gets hungry, so natural regeneration is always on (fast healing).
- 100 zombies arrive in waves; at most 30 are alive at once.
- An episode ends when the bot dies, when all 100 zombies are dead, or after 600 s of game time.
- One decision every 0.1 s: move (7) x jump (2) x turn (5) x use (none / sword hit / raise shield).
- Aim assist, fixed by us and not learned: a sword hit lands on the zombie closest to the crosshair within reach.

## Training stages
| Stage | Reward | Start from | Rounds | Episodes | Result |
|---|---|---|---|---|---|
| 1 survive | + per second alive, -3 on death | random network | 1,500 | 598 | learns to run laps; survives the full 600 s, 0 kills |
| 2 fight | survive + 1 per kill, sword-hit reward, damage penalty, +3 for all 100 | stage 1 | 2,300 | 1,730 | first full clear in episode 469; clears 40-60% of late training games |
| 3 fair | same as stage 2 | stage 2, round 2,300 | 181 | 451 | see below |

Episodes up to the model used for the final run: 598 + 1,730 + 310 = 2,638.

## The clock bug (found 2026-12-03)
Training runs the game faster than real time. The server could not keep up, but the bots' own clocks kept the requested speed,
so in stage 2 the bot got up to twice as many moves per world tick as it should. Stage 2 results are therefore not fair.

Fix: once a second the environment reads the server's real tick time and slows the bots' clock to match (`syncClock` in
`zombie_env.js`, on by default, `Z_SYNC=0` turns it off). Stage 3 is stage 2 continued with the fix.

Test at normal game speed, one episode at a time:

| Model | Games | All 100 killed |
|---|---|---|
| stage 2, round 2,300 (trained with the bug) | 7 | 1 |
| stage 3, round 100 (the final run in the video) | 6 | 6 |

Stage 3 was not stable: the share of training games won peaked around rounds 80-100 (about 40%) and fell afterwards
(10-25%). The video uses the round-100 model. Training games use sampled actions and run at 10x speed, so their win rate is
not the same measurement as the normal-speed test above.

## Files
| Path | What |
|---|---|
| `zombie_env.js` | the environment: Mineflayer bots on a local server, talks to Python over stdin/stdout |
| `games/mczombie.py` | Python side of the environment |
| `train.py` | PPO, one shared policy for all arenas |
| `eval_ckpt.py` | evaluate saved models |
| `zombie_record.py` | play one episode with a model and save the full log |
| `models/` | the models shown in the video, in story order |
| `training_logs/<stage>/` | `args.txt` (exact settings), `episodes.csv` (one row per episode), `log.csv` (one row per round) |
| `recording/` | how the footage was made: Flashback replay, camera path computed from the episode log, export |

## Reproduce
Needs a local Minecraft 1.21.4 server set up as in [`common/minecraft/`](../../common/minecraft/) (training server on 25565,
RCON 25575), Node 20+, Python 3.10+ with `torch` and `numpy`.

```
npm install
export RCON_PASSWORD=<rcon.password of your server>
python train.py --game mczombie --envs 8 --threads 4 --iters 1500 --out runs/survive \
  --kw '{"speed": 10, "total": 100, "steps": 6000, "wave": 100, "kit": "basic", "rew": "survive"}'
python train.py --game mczombie --envs 8 --threads 4 --iters 4000 --out runs/fight --init runs/survive/policy.pt \
  --kw '{"speed": 10, "total": 100, "steps": 6000, "wave": 100, "kit": "basic", "rew": "fight"}'
python eval_ckpt.py models/3_fair_round0100_final.pt --eps 8
```

Training is not deterministic (it depends on server timing), so a rerun will not match the logs number for number.

`recording/` is published as used for the video, with our folder layout replaced by `BOTCAMP_WORK` and `MC_ACCOUNT`; it has
not been run from this repository layout. It needs a paid Minecraft account, the Flashback mod, and the client setup in
[`common/recording/`](../../common/recording/).
