# 02 · 1 AI vs 100 Skeletons

One bot, an iron sword, a shield, and 100 skeletons with bows around it in a walled arena. The bot first copies a hand-written
fighter (imitation), then keeps learning from reward alone (PPO). Everything it does in the video is decided by the trained network.

[![1 AI vs 100 Skeletons: 0 Kills](https://img.youtube.com/vi/QN0MOtqll5g/maxresdefault.jpg)](https://youtu.be/QN0MOtqll5g)

Video: https://youtu.be/QN0MOtqll5g

## Rules
- Kit: iron sword + shield (both unbreakable). No armour, no potions.
- No natural regeneration: health lost is never healed during a game. The bot never gets hungry.
- Arena: flat floor, barrier walls 13 blocks from the centre (25x25 blocks inside), no cover. Daytime; the skeletons wear a leather
  cap so they do not burn.
- All 100 skeletons are summoned at the first step: half evenly spaced on a circle of radius 9 around the centre, half on radius 11,
  turned by a random angle every game. The bot starts in the centre, facing a random direction.
- A game ends when the bot dies, when all 100 skeletons are dead (by any cause), or after 600 s of game time.
- One decision every 0.1 s: move (7) x jump (2) x turn (5) x use (none / sword hit / raise shield). The bot always looks level.
- No aim assist: a sword hit lands only on the skeleton under the crosshair within 3 blocks.
- Own kill = a skeleton that dies within 5 s of the bot's sword hitting it (the same window Minecraft uses to credit a player). Every
  other skeleton death is a team kill.

What the bot sees (97 numbers, `features()` in `skel_env.js`): its health, height, speed, whether its shield is up, time left,
share of skeletons dead, its position in the arena; the 8 nearest skeletons (position relative to where it faces, distance, height);
how many skeletons are alive; the 6 nearest flying arrows (position, height, velocity relative to the bot) and how many arrows are
in the air. A few inputs are left over from project 01's kit (bow, blocks) and are always constant here.

Reward `skel2` (per 0.1 s step, `skel_env.js`):

| Event | Reward |
|---|---|
| alive this step | +0.001 |
| an arrow took health this step (shield blocks take none) | -1 per hit |
| own kill | +1 |
| bot dies | -10 |
| all 100 skeletons dead, bot alive | +10 |

Team kills earn nothing by themselves; they only bring the +10 for all 100 closer.

## Training stages
| Stage | What | Start from | Length | Games | Result |
|---|---|---|---|---|---|
| 1 imitation | copy a hand-written fighter (behaviour cloning, `bc_skel.py`) | random network | 12 passes over the data | 8,185 teacher games (7,600 to learn from, 585 held out) | held-out games: picks the teacher's move 82.5%, turn 93.4%, use 94.0% of the time |
| 2 PPO | reward `skel2` (`train_rmappo.py`) | stage 1 | 986 rounds (stopped; 3,000 planned) | 2,250 | first full clear in game 1,054 (round 119); 12 full clears in all |

The teacher (`expert_skel.py`, version `v4c`) runs from the centre to the nearest corner, holds it with the shield up, hits
skeletons that come within reach, and hunts the last 15. Over its 8,185 recorded games it made 6.12 own kills per game on average,
lived 21.8 s, and never cleared the arena (`training_logs/imitation/teacher_games.csv`).

Why imitation first: before this, PPO from a random network got nowhere in our tries. The shield-only version stayed at 10-14 s
alive, about the same as an untrained bot, and a from-scratch run with a step-by-step curriculum never got past a single
skeleton with half health. Started from the imitation model, PPO took survival from 16 s (rounds 1-10) to 361 s (rounds 941-950). Those
earlier tries used other kits and rewards, and some ran before a spawn bug was fixed (games often started with far fewer than
100 skeletons, see `Z_SPAWN_FIX` in `skel_env.js`), so they are not a clean comparison. The control runs below are.

### Control runs: is imitation needed?
Same environment, reward, settings and length (986 rounds) as stage 2; only the starting point changes. One run each, except
from scratch (two seeds). Survival = mean of the `ep_s` column of `log.csv` (all four runs measured the same way; this is not the
same average as the 361 s in Results, which comes from `episodes.csv`).

| Start | Seed | Survival, rounds 1-20 | First round where the 20-round mean passes 200 s | Survival, rounds 937-986 | Own kills per game, rounds 937-986 |
|---|---|---|---|---|---|
| imitation, actor + critic (the run in the video) | 0 | 17 s | 343 | 230 s | 0.00 |
| imitation, actor only (critic starts fresh) | 0 | 17 s | 561 | 185 s | 0.00 |
| random network | 0 | 8 s | 547 | 188 s | 0.00 |
| random network | 1 | 8 s | 697 | 195 s | 0.00 |

- Imitation is not needed for the strategy: from a random network PPO also ends up never attacking and holding the shield up
  (shield blocks 0.3-0.4 -> about 50 per game).
- The run in the video got there faster (round 343 vs 547-697). With one run per imitation setting this is what happened here,
  not a measured effect; the two from-scratch seeds alone differ by 150 rounds.
- Only the imitation start has the "fights, then stops" story: from scratch the bot never learned to fight (own kills about
  0.6 a game at the start).

Logs: `training_logs/control/<run>/log.csv` (these runs log a few more columns: shield blocks, combos, full-charge hits, curriculum).
Commands: the stage 2 command below with `--stop_after 986`, plus `--seed 1` (second scratch run), no `--init` (scratch), or
`--init runs/skel06_bc/bc.pt --init_actor_only` (actor only).

Network (`train_rmappo.py`): 97 inputs -> 2 layers of 128 -> GRU memory (128) -> one output per action part. A critic of the
same shape estimates the value during training only. PPO: 24 arenas on two local servers at normal game speed, 128 steps per round.

## Results
Training games (actions sampled, normal game speed), from `training_logs/ppo/episodes.csv`, around the three PPO models in the video:

| Model | Training games before it | Rounds | Games | Seconds alive (mean) | Own kills per game | Skeletons dead per game | Full clears |
|---|---|---|---|---|---|---|---|
| `2_ppo_iter0050.pt` | 646 | 41-50 | 96 | 24.8 | 3.34 | 53.2 | 0 |
| `3_ppo_iter0200.pt` | 1,383 | 191-200 | 39 | 73.4 | 3.18 | 66.9 | 0 |
| `4_ppo_iter0950_final.pt` | 2,225 | 941-950 | 10 | 361.1 | 0.00 | 89.6 | 1 |

The bot learned to live longer by fighting less: its own kills fell from about 3 a game to 0 while the skeletons killed each other.

Filmed games of the final model (`4_ppo_iter0950_final.pt`, actions sampled, normal speed, 12 filming sessions):

| Games | Died | Reached 600 s | All 100 dead, bot alive | Seconds alive (mean / median) | Own kills per game | Skeletons dead per game |
|---|---|---|---|---|---|---|
| 452 | 443 | 7 | 2 | 136.9 / 104.5 | 0.05 | 89.5 |

In both full clears the bot killed 0 skeletons itself. The clear shown in the video lasted 223.2 s and the bot ended with 3 of 20
health (1.5 hearts); the other lasted 172.0 s and ended with 8 health. Over all 452 filmed games the shield was up in 99% of the
logged steps, and the bot was in a corner area (both coordinates more than 9 blocks from the centre) in 66% of them.

**About "they kill each other".** A skeleton hit by another skeleton's arrow is normal Minecraft behaviour: it can die from it and
it turns on the shooter. Nothing in this project makes that happen. What the bot learned is to use it: hide in a corner with the
shield up and let the crowd shoot itself. The corner-and-shield hold was already part of the hand-written teacher; PPO is what
made the bot stop attacking (own kills 3.3 -> 0) and simply wait.

Where every number comes from: `episodes` column of `training_logs/ppo/log.csv` summed up to rounds 50 / 200 / 950 (646 / 1,383 /
2,225); per-game rows of `training_logs/ppo/episodes.csv`; first line of `training_logs/imitation/bc.log` (7,600 + 585 games,
1,655,047 + 126,201 steps); last row of `training_logs/imitation/bc_log.csv` (accuracies); `teacher_games.csv` (teacher); the filmed
games' episode logs (not published: they are large, one JSON per game).

## Files
| Path | What |
|---|---|
| `skel_env.js` | the environment: Mineflayer bots on a local server, talks to Python over stdin/stdout |
| `games/mcskel.py` | Python side of the environment |
| `expert_skel.py` | the hand-written teacher, and the recorder for its games (imitation data) |
| `bc_skel.py` | stage 1: imitation (behaviour cloning) of the teacher's games |
| `train_rmappo.py` | stage 2: PPO with a GRU memory (written for several bots; here one bot per arena) |
| `eval_skel.py` | evaluate saved models without filming |
| `skel_record.py` | play one game with a model and save the full log |
| `skel_record_multi.py` | play many games at once, side by side, and save every game's log (used for the filmed games) |
| `models/` | the models shown in the video, in story order: `1_imitation.pt`, `2_ppo_iter0050.pt`, `3_ppo_iter0200.pt`, `4_ppo_iter0950_final.pt` |
| `training_logs/imitation/` | `bc_args.txt` (exact settings), `bc.log`, `bc_log.csv` (one row per pass), `teacher_games.csv` (one row per teacher game), `teacher_params.json` |
| `training_logs/ppo/` | `args.txt` (exact settings), `log.csv` (one row per round), `episodes.csv` (one row per game) |
| `training_logs/control/` | `log.csv` of the three control runs (`scratch_s0`, `scratch_s1`, `bcactor_s0`) |
| `recording/` | how the footage was made: Flashback replay, camera path computed from the game log, export |

`training_logs/ppo/episodes.csv` columns: round, skeletons dead (all causes), steps (0.1 s), died, all dead (cleared), skeleton
hurt events, own kills. The current code writes four more columns (curriculum level, shield blocks, combos, full-charge hits).

The teacher's demonstration games themselves (1.78 million steps, about 280 MB) are not included; `expert_skel.py --record`
makes new ones.

## Reproduce
Needs two local Minecraft 1.21.4 servers set up as in [`common/minecraft/`](../../common/minecraft/) (25565 with RCON 25575, and
25566 with RCON 25576), Node 20+, Python 3.10+ with `torch` and `numpy`.

```
npm install
export RCON_PASSWORD=<rcon.password of your servers>
python expert_skel.py --envs 24 --workers 6 --variants v4c --spawn_fix --minutes 150 --shard_eps 200 --record runs/expert_demos/spawn_fix
python bc_skel.py --data runs/expert_demos/spawn_fix --out runs/skel06_bc
python train_rmappo.py --game mcskel --envs 24 --T 128 --chunk 16 --lr 1e-4 --minibatches 4 --hid 128 --threads 3 --iters 3000 \
  --out runs/skel06_bc_ppo_skel2 --init runs/skel06_bc/bc.pt \
  --kw '{"speed":1,"kit":"sword","rew":"skel2","steps":6000,"workers":6,"servers":[[25565,25575],[25566,25576]],"extra_env":{"Z_SPAWN_FIX":"1"}}'
python eval_skel.py models/4_ppo_iter0950_final.pt --two --envs 24 --per_arena 2
```

Training is not deterministic (it depends on server timing), so a rerun will not match the logs number for number.
`skel_env.js` and `games/mcskel.py` gained opt-in options after this run (start-state curriculum, extra rewards, extra logging,
filming set); with the settings above they behave as in training.

`recording/` is published as used for the video, with our folder layout replaced by `BOTCAMP_WORK` and `MC_ACCOUNT`; it has
not been run from this repository layout. It needs a paid Minecraft account, the Flashback mod, and the client setup in
[`common/recording/`](../../common/recording/). `replay_multi.sh` films several arenas into one replay from a camera above their
middle. On 2026-12-08 we filmed 5 arenas per replay, but the server only sends a skeleton to a client within 128 blocks, so the
skeletons in the outer parts of the two end arenas were missing from the footage. The video was filmed again on 2026-12-09 with
4 arenas per replay, and `replay_multi.sh` now refuses any setup where an arena wall is more than 120 blocks from the camera.
