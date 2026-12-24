# 05 · Blind AI & Ghost AI

Two bots on one team have to cross a floor of magma. **BLIND can walk but sees nothing. GHOST sees every magma tile but cannot move: each
step it can only show one of 5 colours.** Nobody tells either of them what the colours mean. They start from random behaviour and, by
playing the game over and over, end up with a small code of their own that gets BLIND across in about 96% of games.

[![Blind AI & Ghost AI](https://img.youtube.com/vi/utzY0xs52nU/maxresdefault.jpg)](https://youtu.be/utzY0xs52nU)

Video: https://youtu.be/utzY0xs52nU

## The game
- A course 7 tiles wide and 12 rows long. Every game has a fresh layout: a zig-zag safe path from the start to the far side, and magma on
  part of the other tiles (each game draws its share of magma between 10% and 50%). Outside the course and around the start tile is lava.
- BLIND starts on a single tile in front of the course. Each step it does one of 5 moves: stay, forward, back, left, right.
  Stepping onto magma or off the course burns it and puts it back on the start tile. The same layout stays for the whole game.
- The game is won when BLIND steps past the last row. It is lost after 80 moves.
- Each step GHOST shows one of 5 colours (light blue, lime, blue, magenta, yellow). There is no "say nothing". BLIND gets the colour before
  it moves.

What each bot gets (`Field.obs()` in `train.py`):
- **BLIND**: which tile it is on, how many moves are left, the last 4 colours it received and its own last 4 moves. Nothing about the magma.
- **GHOST**: the magma, the course edges and the goal in a window around BLIND (the full width of the course, from one row behind BLIND to
  three rows ahead), where BLIND stands, and how many moves are left. GHOST never sees BLIND's moves before they happen.

## Reward
One reward for the team, shared by both bots:

| When | Reward |
|---|---|
| BLIND reaches the far side | +1 |
| BLIND burns | -0.1 |
| BLIND reaches a row it has not reached before in this game | +0.1 |
| every move | -0.01 |

## Training
PPO with two networks that are trained together but run separately: BLIND's (its input above -> 256 -> 256 -> 5 moves, tanh) and GHOST's
(its input -> 256 -> 256 -> 5 colours). A critic, used only during training, sees both inputs. Each bot's update has its own clipped PPO
ratio (`--sep 1`). GHOST also gets a small extra loss term (`--possig 0.05`) that pushes against showing the same colour no matter what
it sees: without it, several test runs ended with a GHOST that showed one colour almost all the time.

256 courses at once, 128 steps per round, 4 passes in 4 minibatches, learning rate 3e-4, discount 0.99, GAE 0.95, clip 0.2,
entropy 0.01. 300 rounds, 454,576 games, 2.0 h on 1 CPU thread. Command for the team in the video (seed 6):
```
python train.py --out runs/final --seed 6 --iters 300 --threads 1 --W 7 --L 12 --T 80 --K 5 --dens 0.5 --mix 1 --pad 1 --edge 1 \
  --nonull 1 --ego 1 --delay 0 --hist 4 --acts 1 --mine 0.1 --prog 0.1 --possig 0.05 --sep 1
```
`train.py` also keeps the options of the earlier experiments (curriculum, hand-written partners, a differentiable message channel, and so on);
they are listed at the top of the file and are all off in the command above.

## Results
Win rate of the team in the video during training: `python eval.py models/roundNNNN.pt` (4,000 games each, colours and moves sampled; a
rerun differs by about 1 point).

| Model | Rounds | Wins | Burns per game |
|---|---|---|---|
| `round0000.pt` | 0 | 0.0% | 28.0 |
| `round0010.pt` | 10 | 6.2% | 12.4 |
| `round0030.pt` | 30 | 6.8% | 9.4 |
| `round0040.pt` | 40 | 14.1% | 7.6 |
| `round0045.pt` | 45 | 24.0% | 6.4 |
| `round0055.pt` | 55 | 56.4% | 4.2 |
| `round0070.pt` | 70 | 86.5% | 1.8 |
| `round0100.pt` | 100 | 92.6% | 1.2 |
| `round0300.pt` | 300 | 95.8% | 0.4 |

The rounds 0-100 models come from a second run of the same command with `--ckevery 5` (a model every 5 rounds); its log is identical to the first run's
(`training_logs/final_team_rerun_every5.csv` vs `final_team.csv`). `round0300.pt` is the end of the first run.

With GHOST's colours removed at test time (BLIND receives no colour at all) the round-300 team wins 4.5%.

### The code they made up
Counted over 300 recorded games of `round0300.pt` (`record_games.py`):
- Most colours mean "forward". One colour, **yellow**, means "step sideways".
- The side is set by the colour shown just before the yellow: after **light blue** BLIND steps left in 86% of cases, after **magenta**
  right in 89%. So the forward colours also announce which way the next turn will go.
- Yellow several times in a row keeps BLIND going the same way (87%); at the edge of the course it turns back (80%).

### Test 1: swap one memory
`python memory_swap_test.py models/round0300.pt --side 5 --a 1 --b 4`: whenever yellow arrives, the colour before it in BLIND's memory is
swapped (light blue <-> magenta). BLIND's choice flips: with light blue in memory it went left 88% of the time; with magenta written in
instead it goes right 94%. The other way round: right 89% -> left 82%. BLIND really steers by that earlier colour.

### Test 2: a GHOST from another team
`python eval.py models/round0300.pt --ghost_from models/all_teams/ppo_joint_s9.pt`: BLIND with a GHOST trained in another run. With 4 such
GHOSTs (`ppo_joint_s9`, `ppo_joint_s10`, `ppo_joint_s1`, `ppo_perbot_s1`) the team wins 1-5% of games, against 96% with its own GHOST.
Each run made up its own code.

### All 20 teams
20 runs with the same game and reward: 10 with one joint PPO ratio for both bots (`ppo_joint_s1..10`) and 10 with one ratio per bot
(`ppo_perbot_s1..10`, the setting above; `ppo_perbot_s6` is the team in the video). Wins after 300 rounds (`eval.py`):

| Seed | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| `ppo_joint` | 92.7% | 76.4% | 86.5% | 89.2% | 82.3% | 31.0% | 38.6% | 52.9% | 94.4% | 89.7% |
| `ppo_perbot` | 90.7% | 68.2% | 79.9% | 68.4% | 19.8% | 95.8% | 60.4% | 46.9% | 23.5% | 79.5% |

5 of the 20 stay under 50%. In those, BLIND often stands still for long stretches (`ppo_joint_s7`: 28% of its moves are "stay"; one game
in the video has 47 in a row).

## Files
| Path | What |
|---|---|
| `train.py` | the game (grid copy, no Minecraft needed) and the PPO training |
| `eval.py` | win rate, burns, what BLIND does after each colour, what GHOST shows for each safe move; also with the colours removed (`--ghost_from` pairs BLIND with another team's GHOST) |
| `record_games.py` | record whole games of a model (layout, colours, moves) for replaying in Minecraft (`--ghost_from`, `--tamper` for the two tests) |
| `memory_swap_test.py` | Test 1 |
| `minecraft/` | replay a recorded game in Minecraft (below) |
| `models/` | the team in the video after 0, 10, 30, 40, 45, 55, 70, 100 and 300 rounds; `all_teams/` the 20 runs after 300 rounds |
| `training_logs/` | one row per round: win rate, burns per game, how much BLIND's moves depend on the colour (`listen_mi_bits`) and more |

## Reproduce
Python 3.10+ with `torch` and `numpy`.
```
python eval.py models/round0300.pt
python memory_swap_test.py models/round0300.pt --side 5 --a 1 --b 4
python train.py --out runs/final --seed 6 --iters 300 --threads 1 --W 7 --L 12 --T 80 --K 5 --dens 0.5 --mix 1 --pad 1 --edge 1 --nonull 1 --ego 1 --delay 0 --hist 4 --acts 1 --mine 0.1 --prog 0.1 --possig 0.05 --sep 1
```
Training is not deterministic across machines, so a rerun will not match the logs number for number.

## In Minecraft
The bots were trained in the grid copy. Every game in the video is a recorded copy game **replayed move by move in Minecraft 1.21.4**
(marked on screen): two players, Blind and Guide (GHOST), are teleported tile to tile, magma tiles are placed for that game's layout, and
GHOST's colour is shown as a burst of coloured particles. Nothing in Minecraft feeds back into the bots.
```
python record_games.py models/round0300.pt --out games.json --games 300
cd minecraft && npm install
python replay_timeline.py ../games.json 190 g190         # writes g190.build.txt, g190.anim.json, g190.keys.json, g190.meta.json
export RCON_PASSWORD=<rcon.password of your server>
node puppets.js &                                         # Blind and Guide join the server (filming server from common/minecraft/, game port 25566)
node play_timeline.js g190.build.txt && node play_timeline.js g190.anim.json
```
The course position is set at the top of `replay_timeline.py`. The footage was filmed with the Flashback replay method described in
[`common/recording/`](../../common/recording/); `g190.keys.json` is the follow camera. The on-screen HUD (GHOST's colour, BLIND's move) was
drawn afterwards from the `hud` events in the `.anim.json` file.
