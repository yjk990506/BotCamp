![Botcamp](assets/banner.png)

# Botcamp

**AI that learns everything from zero.**

Botcamp trains AI from scratch with reinforcement learning and drops it into Minecraft challenges: 1 AI vs 100 zombies,
army wars, and whatever comes next. No scripts and no hard-coded tactics: every bot starts knowing nothing and learns by
failing, thousands of times. This repository holds the code behind the videos, so every result can be checked and reproduced.

YouTube: [@BotcampAI](https://www.youtube.com/@BotcampAI)

## Layout
| Folder | What |
|---|---|
| [`projects/`](projects/) | one folder per video project: environment, training code, configs, trained models, logs |
| [`common/minecraft/`](common/minecraft/) | local Minecraft server setup, bot speed-up patch, RCON tool |
| [`common/recording/`](common/recording/) | filming the bots in the real game: cinematic camera, client setup |
| [`characters/`](characters/) | Bot01 and the team bots (Minecraft skins + generator) |

## Projects
| # | Project | Video |
|---|---|---|
| 01 | [1 AI vs 100 Zombies](projects/01-zombie-1v100/) | [watch](https://youtu.be/anQTqGqnG2M) |
| 02 | [1 AI vs 100 Skeletons](projects/02-skeleton-1v100/) | [watch](https://youtu.be/QN0MOtqll5g) |
| 03 | [AI vs AI: Die or Be Saved](projects/03-die-or-be-saved/) | [watch](https://youtu.be/KzebmADlAEI) |
| 04 | [AI vs AI: Tag](projects/04-tag/) | [watch](https://youtu.be/3ocUoO1vLdI) |
| 05 | [Blind AI & Ghost AI](projects/05-blind-ghost/) | [watch](https://youtu.be/utzY0xs52nU) |
| 06 | [AI vs AI: Parkour](projects/06-parkour/) | [watch](https://youtu.be/CtN1kFAmpeg) |

## Licence
Code: MIT. Characters (`characters/`): CC BY-NC 4.0, see [`characters/LICENSE`](characters/LICENSE).
