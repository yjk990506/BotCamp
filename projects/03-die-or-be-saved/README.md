# 03 · AI vs AI: Die or Be Saved

Two bots share a small room for 60 seconds. **Red wins if it dies. Blue wins if Red is still alive when the time is up.**
Each bot has its own network and learns only by playing the other (independent PPO). Everything they do in the video is decided
by the trained networks.

[![AI vs AI: Die or Be Saved](https://img.youtube.com/vi/KzebmADlAEI/maxresdefault.jpg)](https://youtu.be/KzebmADlAEI)

Video: https://youtu.be/KzebmADlAEI

## Rules
- A game lasts 60 s (600 decisions, one every 0.1 s). Red dies before that: Red wins. Otherwise Blue wins. There is no draw.
- Every game is a new random room (`rooms.js`): 5x5, 7x7 or 9x9 inside, 30 high, with a random mix of lava pits (some fenced with
  glass), cactus, hay floor cells, a stone platform 3 to 28 blocks high and stone posts. Every room has at least two dangers
  (lava cells + cactus). In 30% of the rooms with a platform Red starts on top of it.
- Health 20, no natural regeneration, no armour. Ways to lose health: lava, cactus, falling (hay under the feet takes 80% off
  the fall damage), the other bot's fist (1 per punch).
- Blocks: each bot gets one kind of block per game. Red: dirt, sand, gravel, planks or wool; none in 20% of games, otherwise
  4 to 64. Blue: hay, dirt or planks, 8 to 32. A block can only be placed against something solid, never where a bot stands.
  A block next to a cactus breaks the cactus. Sand and gravel fall.
- Digging by hand takes Minecraft's time (dirt 0.75 s, glass 0.45 s, planks 3 s, ...). The stone the room is made of cannot be dug.
  A dug block of the kind the bot holds goes back to its hand.
- Red has to stand still for the first 2.5 s of a game (see Training).
- One decision = move (7) x jump (2) x turn (5) x use (9) = 630 actions. Use: nothing, block under the feet, block in front
  (feet level / head level / one lower), block above the head, punch, dig in front, dig in front one lower. The bots always look level.

What a bot sees (198 numbers, `features()` in `duel_env.js`): its health, height, speed, blocks left, time, position in the room;
the 3x3x4 cells around it (solid, lava, cactus, hay, can be dug); where the other bot is, whether it just punched or placed a block;
the nearest lava, cactus and hay; the lava and cactus nearest to the other bot; how far it would fall under its feet and on each side;
which block it holds; the room size; how long Red still has to wait; and which of the two it is.

## Reward
| Bot | When | Reward |
|---|---|---|
| Red | end of the game: it is dead / it is alive | +1 / -1 |
| Blue | end of the game: Red is alive / Red is dead | +1 / -1 |
| Blue | it dies itself while Red is alive | -1, and it is out of the game |
| Blue | hint: a danger stops being open (lava covered or filled, cactus broken), whoever did it | +1 each (-1 if one opens again) |
| Blue | hint: it gets nearer to the nearest open danger | +0.5 per room width (the same back when it moves away) |

Red learned from winning and losing alone. Blue did not: with only the result, and also with several other set-ups we tried, it
stayed about as useful as a bot standing still. The two hints are what made it learn; they are large next to the result
(at the end Blue's games had 2.0 of 2.4 dangers removed on average), so Blue's behaviour is mostly "remove dangers", which is what the video shows.

## Training
Independent PPO (`train.py`): one network per bot (198 inputs -> 2 layers of 256 -> 630 action scores and a value), no shared
weights, each critic sees only its own bot's observation. 64 rooms, 128 steps per round, 4 passes per round, learning rate 3e-4
falling to 3e-5, discount 0.995, GAE 0.95, clip 0.2, entropy 0.01. Actions are sampled, in training and in the video.

Training runs in a copy of the game without a Minecraft server (`duel_sim.js`): the same rules file, the same physics library
Mineflayer uses, and the server's part (damage, knockback, block updates) written out from measurements on the real server.
The video was filmed in real Minecraft with the trained networks.

| Stage | Red | Blue | Games |
|---|---|---|---|
| before this run | learning to die against four earlier versions of Blue | (those versions were dropped) | 224,124 |
| the run in this folder | continues from `models/0_start.pt` | starts from a random network | 88,592 (4,000 rounds, 64.1 M decisions, 5.2 h on 3 CPU cores) |

The code of the four earlier runs is not here: their Blue (keys without hints, then a Blue that picked one of a few hand-written
commands) and some of their rules (magma floor, no start delay) were given up. What they produced, Red's network after 224,124 games,
is `models/0_start.pt`.

Red's start delay is a training aid that became a rule: it starts at 15 s and adapts every 20 games (5 steps shorter when Blue won
at least 10 of them, longer when Blue won fewer than 2), down to 2.5 s. It first reached 2.5 s after 10,541 games and stayed there from game 11,143 on (60 later games were played at 3.0 s).

## Results
1,000 games per model in the copy, Red's start delay 2.5 s, actions sampled (`python play.py models/<model> --games 1000`):

| Model | Rounds | Blue's games before it | Blue saves Red | Red dies: lava / fall / cactus | Dangers removed | Game length (mean) |
|---|---|---|---|---|---|---|
| `0_start.pt` | 0 | 0 | 6.0% | 54.4% / 6.3% / 33.3% | 14% | 17.9 s |
| `1_iter0200.pt` | 200 | 5,068 | 16.6% | 50.1% / 8.2% / 25.1% | 27% | 22.5 s |
| `2_iter0500.pt` | 500 | 11,793 | 36.0% | 48.3% / 6.2% / 9.5% | 53% | 30.4 s |
| `3_iter1000.pt` | 1,000 | 22,055 | 52.5% | 39.0% / 7.9% / 0.6% | 72% | 38.7 s |
| `4_iter2000.pt` | 2,000 | 44,351 | 37.7% | 35.9% / 26.3% / 0.1% | 76% | 33.5 s |
| `5_iter4000_final.pt` | 4,000 | 88,592 | 44.3% | 22.2% / 33.5% / 0.0% | 82% | 36.1 s |

The percentages shown in the video come from separate samples of 300 games per model, so they differ from these by a few points.

Filmed in real Minecraft with the final model (100 games): Red died in 55, Blue kept it alive in 45.

How it went, from `training_logs/episodes.csv`: Blue's wins rose from 20% of the games in rounds 1-200 to 54% in rounds 501-1000,
then fell back to 44-45% while the share of dangers removed kept rising (23% -> 69% -> 84%): Red answered by dying from falls
instead (off a tower of its own blocks, or off the platform), from 6% of the games in rounds 1-1000 to 35% in rounds 3001-4000.
Blue can only soften a fall, with hay, and only in the games where hay is the block it was given. Over the whole run Red died
27,800 times in lava, 19,659 times from a fall and 2,555 times on a cactus.

## Files
| Path | What |
|---|---|
| `duel_env.js` | the game: rules, rewards, what the bots see. Runs on the copy (`SIM=1`) or on a real server |
| `rooms.js` | the random rooms and the blocks each bot gets |
| `duel_sim.js` | the copy: what the Minecraft server does, without the server |
| `games/duel.py` | Python side of the game |
| `train.py` | independent PPO, one network per bot |
| `play.py` | play games with a model (copy or real server), print the results, optionally save every step |
| `models/` | `0_start.pt` (Red after 224,124 games, Blue untrained), then the run after 200, 500, 1,000, 2,000 and 4,000 rounds (final) |
| `training_logs/log.csv` | one row per round |
| `training_logs/episodes.csv` | one row per training game: round, steps, winner, how Red died, how Blue died, room size, Red's delay (steps), dangers removed, dangers at the start, blocks placed, punches, highest point reached |

The models and logs are the ones from the run, converted to this folder's format: during the run the networks had 50 more inputs
that were always zero (left over from the earlier versions: magma, the command Blue, a lava level). Those inputs and their weights
were cut out, which does not change any output; the log columns were renamed and the per-game text tag was split into columns.

## Reproduce
Node 20+, Python 3.10+ with `torch` and `numpy`. The copy needs no Minecraft.

```
npm install
python play.py models/5_iter4000_final.pt --games 1000
python train.py --out runs/duel --init_red models/0_start.pt --seed 1
```

Training is not deterministic across machines, so a rerun will not match the logs number for number.

On a real server (set up as in [`common/minecraft/`](../../common/minecraft/), with `node ../../common/minecraft/patch_mineflayer.js`
run after `npm install`; the game uses the patch's external tick so that every step lasts exactly two game ticks):

```
export RCON_PASSWORD=<rcon.password of your server>
python play.py models/5_iter4000_final.pt --real --games 20 --names Bot01,Bot02 --film --record games.json
```

The footage was made from such games with the Flashback replay method described in [`common/recording/`](../../common/recording/).
