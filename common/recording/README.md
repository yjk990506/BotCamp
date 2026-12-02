# Recording: real Minecraft footage of the bots

Bots train on a headless server with no graphics. To film them, a real Minecraft client joins a separate local server as an
invisible spectator, and `cam.js` drives its camera.

## Setup
1. Own Minecraft Java Edition (the filming client needs a real account).
2. `pip install portablemc` and `portablemc login <your email>` once.
3. Client mods (Fabric, Minecraft 1.21.4), put in `<client dir>/mods/`:
   - [Fabric API](https://modrinth.com/mod/fabric-api)
   - [CustomSkinLoader](https://modrinth.com/mod/customskinloader): shows our skins on offline-mode bots. Set `loadlist` to
     LocalSkin only and put skins in `CustomSkinLoader/LocalSkin/skins/<bot name>.png` (from `characters/skins/`).
   - [Invisible Player Armor](https://modrinth.com/mod/invisible-player-armor) (+ Mod Menu, Placeholder API): armour does not hide the skin.
4. Copy `options.txt.example` to `<client dir>/options.txt` (no pause when unfocused, chat hidden, short render distance).
5. On Linux without a screen: `sudo apt install xvfb ffmpeg`.

## Filming
```
./launch_client.sh <account>                          # client on hidden screen :99, joins localhost:25566
CAM_TARGET=<bot name> CAM_VIEWER=<account> node cam.js camera_schedules/action.json 120
ffmpeg -f x11grab -framerate 30 -video_size 1080x1920 -i :99 -t 120 out.mp4
```
- `cam.js` also hides the target's name tag (team with `nametagVisibility never`) and gives the viewer night vision.
- Software rendering (no GPU) reaches about 20 fps. For smooth video, run the game slower while filming (`/tick rate 6.67`,
  `CAM_SPEED=0.3333`) and speed the clip back up: `ffmpeg -i out.mp4 -vf "setpts=PTS/3,fps=30" out_1x.mp4`.
- Camera schedules: `default.json` (one calm tripod), `action.json` (wide opener, then close tripod cuts that follow the bot).
  Keep the camera on the side away from the sun (`dx < 0` at sunset), or the sky blows out.
