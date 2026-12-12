# Minecraft: local server + bots

Botcamp agents learn from game state (positions, health, ...), not pixels. Each project runs its bots with
[Mineflayer](https://github.com/PrismarineJS/mineflayer) on a local Minecraft Java server and controls the world over RCON.

## Setup
1. Java 21 and the official Minecraft Java **1.21.4** server (`server.jar`) from minecraft.net. Run it once, accept the EULA in `eula.txt`.
2. Merge `server.properties.example` into the generated `server.properties`.
   Offline mode is for local training only: keep the server on localhost.
3. Node.js 18+: `npm install` here, then `node patch_mineflayer.js`.
4. Start: `java -Xms2G -Xmx4G -jar server.jar nogui`. Set `RCON_PASSWORD` to your `rcon.password`.

For filming, run a second server (another folder, `server-port=25566`, `rcon.port=25576`) so recording never touches training.

## Speed
`/tick rate <20 x N>` on the server plus `MC_SPEED=N` for the bots runs the game N times faster than real time.
Measured on a laptop CPU (i5-1240P, no GPU): 24 bots at 10x = about 1,900 bot steps per second. With many mobs the single-threaded
server becomes the limit: check `/tick query` and lower the speed if the average tick time reaches the target.

## Tools
- `rcon.js <port> "<command>" ...`: send server commands, e.g. `node rcon.js 25575 "tick query"`.
- `patch_mineflayer.js`: adds `MC_SPEED` to Mineflayer's physics clock, fixes the late respawn answer, and adds an external tick
  (`MC_EXT_TICK`, used by project 03: the environment ticks the bots itself, so a step is an exact number of ticks). Tested on 4.39.0.
  Safe to run again on an install patched with the older version of this script: it adds only what is missing.

## Late respawn answer (fixed 2026-12-04)
After a death Mineflayer answers the server's respawn teleport 1.5 s of real time later, with the respawn position. At 10x speed that is
15 s of game time: the answer arrives in the middle of the next episode. If the respawn point is close to the arena (about 12 blocks in
our case) the server accepts it and the living bot is moved to its respawn point. If it is far away the server rejects it and the bot
stays where it is (measured in project 01: respawn point about 3,000 blocks away, 13 of 13 late answers rejected, bot not moved).
The patch cancels the late answer when a newer teleport arrives and shortens the delay by `MC_SPEED`.
