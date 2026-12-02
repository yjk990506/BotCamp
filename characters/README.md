# Characters

**Unit 01** is the Botcamp AI: a visor bot with a cyan suit, two white dot eyes and its unit number on the chest.
Team battles use the same design in other colours, numbered 01-12.

![preview](preview.png)

- `skins/botcamp_<team>.png` = unit 01 of that team, `skins/botcamp_<team>_<NN>.png` = units 02-12.
  Teams: cyan (the hero), red, blue, yellow. 64x64 Minecraft Java skins (classic arms).
- `make_character.py` regenerates every skin (`pip install pillow`). Add a team by adding a colour to `TEAMS`.

The characters are the Botcamp channel's identity: free for personal and non-commercial use with credit (see `LICENSE`).
