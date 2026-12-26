# 06 · AI vs AI: Parkour

One AI builds Minecraft parkour courses, another has to run them. **MAKER** places 8 platforms and wants **RUNNER** to fall. MAKER only
scores when its own teammate **TESTER** gets further on the same course, so an impossible course is worth nothing. All three start
from zero and train against each other for 2,000 rounds. Then RUNNER takes a final exam on 10 courses built by a human, against
**SOLO**, a runner that practised the same 2,000 rounds alone on random courses.

[![AI vs AI: Parkour](https://img.youtube.com/vi/CtN1kFAmpeg/maxresdefault.jpg)](https://youtu.be/CtN1kFAmpeg)

Video: https://youtu.be/CtN1kFAmpeg

## The game
- A course is a start pad (3x3) and 8 platforms, each a single block. MAKER chooses each platform relative to the previous one:
  1-5 blocks ahead, -2..+2 to the side, one block down / level / up, and one of three extras:
  none, a block 3 above the new platform (**low ceiling** over the landing) or a block 3 above the previous platform (**head-hitter**:
  a ceiling over the take-off). 225 choices per platform (`pk_env2.py`, `PK_NO_WALL=1`).
- A runner wins by standing on the last (gold) platform; it loses when it falls 3 blocks below the lowest platform or after 280 ticks.
- Each tick a runner chooses move (none / back / walk / sprint), jump or not, look (towards the next platform, or 20 degrees left or
  right) and strafe (none / left / right): 72 actions.
- A runner sees its velocity, whether it is on the ground, its jump cooldown, its facing, the next 4 platforms relative to itself,
  the time left and the solid blocks in a 5 x 6 x 7 box around it.

## Physics: an exact copy of Minecraft
Training runs in `pk_phys.py`, a Python copy of the player physics Mineflayer uses (prismarine-physics, full blocks only).
`pk_phys_check.py` replays random courses and random key presses in both and compares every tick: position and speed agree to 1e-9
(including jumps that hit a ceiling). On a real Minecraft 1.21.4 server, `pk_real_play.py` + `minecraft/pk_real.js` let a trained
network play live: the bot moves itself, as any client does, and every tick is replayed in the copy afterwards. Over 24 courses the
deviation was 0.0000 m on every tick. Reference distances match the Minecraft wiki (sprint-jump 7.127 m/s; a 4-block gap is
possible from a single block, 5 is not).

## Training
MAKER, RUNNER and TESTER are trained together with **PAIRED** (Dennis et al., NeurIPS 2020): MAKER's reward for a course is TESTER's
return minus RUNNER's return (never below 0); RUNNER (the "protagonist") and TESTER (the "antagonist") are trained with PPO on the
courses MAKER builds. Each round: 64 new courses.

Runner reward: +1/8 for each new platform reached, -0.0005 per tick, plus 0.5 x (distance gained towards the next platform) / 8.
The last term is a shaping reward: without it, runners never learned obstacles that need a detour.

Networks: 2 x 256 tanh MLPs for policy and value, PPO (4 epochs, 4 minibatches, lr 3e-4, clip 0.2, gamma 0.995, GAE 0.95), entropy
0.01 for the runners and 0.05 for MAKER (with 0.01 MAKER collapsed to one course template).
```
PK_NO_WALL=1 PK_SHAPE=0.5 python pk_train.py --env pk_env2 --mode paired --dent 0.05 --iters 2000 --B 64 --seed 1 --out runs/paired_s1
PK_NO_WALL=1 PK_SHAPE=0.5 python pk_train.py --env pk_env2 --mode dr --iters 2000 --B 64 --seed 1 --out runs/solo_s1    # SOLO: random courses
```
About 1.5-2 h per run on one CPU thread. `--mode sfl` (SFL, Rutherford et al. 2024) and `--bc 0.5` (RUNNER also imitates TESTER on
courses only TESTER finished, as in Mediratta et al. 2023) were tested too, see Results.

## Results
### MAKER's tricks (`results/progress_pairedH_s1.csv`, 64 MAKER courses per checkpoint)
- Head-hitters per course: 1.6 at round 0, 2.8 at 800, **4.6 at 1,300**. At 1,800 MAKER switches to low ceilings over the landing
  (3.7 per course) and drops head-hitters to 1.1.
- Finish rate on MAKER's courses at round 1,300: TESTER 64%, RUNNER 17%; at round 2,000: TESTER 31%, RUNNER 22%.
- Per head-hitter take-off at round 1,300 (`pk_failstep.py`, 512 courses): RUNNER falls 21%, TESTER 4%.

### Final exam (`results/ev_*.json`)
10 hand-made courses (`HELD_OUT` in `pk_train.py` and `pk_env2.py`), 64 runs each, 6 training runs per method:

| Method | Runs | Mean finish rate | Per run |
|---|---|---|---|
| PAIRED (RUNNER in the video, seed 1) | 6 | **0.594** | .67 .52 .62 .67 .49 .60 |
| PAIRED + imitation (`--bc 0.5`) | 6 | **0.622** | .65 .51 .65 .65 .57 .70 |
| Random courses (SOLO) | 6 | 0.460 | .49 .31 .56 .41 .62 .37 |
| SFL | 3 | 0.512 | .37 .57 .60 |

PAIRED vs random courses: +0.13 (Welch t 2.3); with imitation +0.16 (t 2.9). One 4-block straight gap course is finished by nobody.

## Files
| Path | What |
|---|---|
| `pk_train.py` | training (PAIRED, random courses, SFL, ACCEL); `--env pk_env2` is the game in the video |
| `pk_env2.py`, `pk_env.py` | the game: courses, runners, observations, rewards (`pk_env.py` = first version without obstacles) |
| `pk_phys.py`, `pk_phys_check.py` | Minecraft player physics copy and the tick-by-tick check against Mineflayer (`minecraft/pk_ref.js`) |
| `eval_model.py` | exam score of one model file |
| `pk_eval.py`, `pk_progress.py`, `pk_failstep.py`, `pk_solve.py` | evaluation of training runs, MAKER's courses over training, where runners fall, a search-based solver (which courses can be finished at all) |
| `pk_real_play.py`, `minecraft/pk_real.js` | a trained runner playing live on a real server |
| `minecraft/pk_film.py`, `pk_cam.py`, `pk_rcon.py` | filming: builds MAKER's courses block by block on the server, runs the bots, writes the replay camera |
| `models/` | the PAIRED run in the video (MAKER, RUNNER, TESTER) after 0, 400, 800, 1,300, 1,800 and 2,000 rounds; `solo_round1999.pt` |
| `training_logs/` | every run of the table: one row per round (`*.csv`) and the exam scores during training (`*.eval.csv`) |
| `results/` | final exam scores per run, MAKER's course statistics per checkpoint |

## Reproduce
Python 3.10+ with `torch` and `numpy`.
```
python eval_model.py models/maker_runner_tester_round1999.pt          # RUNNER
python eval_model.py models/maker_runner_tester_round1999.pt --role anta   # TESTER
python eval_model.py models/solo_round1999.pt                         # SOLO
```
Runs are sampled, so a rerun differs by a few points (RUNNER: 0.67 in `results/`, 0.65 in a rerun). Training is not deterministic
across machines.

## In Minecraft
Every run in the video is a trained network playing live on a Minecraft 1.21.4 server (via Mineflayer); nothing is animated. The
footage was recorded with the Flashback replay method in [`common/recording/`](../../common/recording/), cameras added afterwards
(`minecraft/pk_cam.py`). The practice time-lapse shows one fixed course and RUNNER at every 25th round from 0 to 400.
```
cd minecraft && npm install
export RCON_PW=<rcon.password of your server>
python ../pk_real_play.py <run folder with ckpt/> out.json 16      # filming server from common/minecraft/ (game port 25566, RCON 25576)
```
