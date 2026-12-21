"""Botcamp characters: Bot01 (cyan) and the team bots (red, blue, yellow), as 64x64 Minecraft Java skins.
Visor-bot design: dark visor with two white dot eyes, white gloves and boots, bot number on the chest.
Run: python3 make_character.py   ->  skins/botcamp_<team>.png (bot 01) and skins/botcamp_<team>_<NN>.png (bots 02-12),
     skins/botcamp_chaser.png (red, C) and botcamp_evader.png (cyan, E) for 1v1 tag
Add a team: put a colour in TEAMS and run again."""
import os
import random
from PIL import Image

# part: (u, v, w, h, d) in the 64x64 skin layout, base layer and overlay layer
P = {'head': (0, 0, 8, 8, 8), 'hat': (32, 0, 8, 8, 8), 'body': (16, 16, 8, 12, 4), 'jacket': (16, 32, 8, 12, 4),
     'rarm': (40, 16, 4, 12, 4), 'larm': (32, 48, 4, 12, 4), 'rleg': (0, 16, 4, 12, 4), 'lleg': (16, 48, 4, 12, 4),
     'rsleeve': (40, 32, 4, 12, 4), 'lsleeve': (48, 48, 4, 12, 4), 'rpant': (0, 32, 4, 12, 4), 'lpant': (0, 48, 4, 12, 4)}


def faces(p):
    u, v, w, h, d = P[p]
    return {'top': (u + d, v, w, d), 'bottom': (u + d + w, v, w, d), 'right': (u, v + d, d, h), 'front': (u + d, v + d, w, h),
            'left': (u + d + w, v + d, d, h), 'back': (u + d + w + d, v + d, w, h)}


class Skin:
    def __init__(s):
        s.im = Image.new('RGBA', (64, 64), (0, 0, 0, 0))

    def paint(s, part, fn):
        """fn(face, x, y, w, h) -> RGB colour or None (leave transparent)"""
        for f, (x0, y0, w, h) in faces(part).items():
            for y in range(h):
                for x in range(w):
                    c = fn(f, x, y, w, h)
                    if c is not None:
                        s.im.putpixel((x0 + x, y0 + y), tuple(c) + (255,))

    def save(s, n):
        s.im.save(n)


def jit(c, a=6):   # slight per-pixel noise, like hand-painted skins
    return tuple(max(0, min(255, v + random.randint(-a, a))) for v in c)


def dk(c, a=0.8):
    return tuple(int(v * a) for v in c)


def edge(base, f, x, y, w, h, a=0.86):   # darker side edges give the blocks some volume
    c = jit(base, 3)
    return tuple(int(v * a) for v in c) if f not in ('top', 'bottom') and x in (0, w - 1) else c


TEAMS = {'cyan': (40, 200, 225), 'red': (225, 60, 55), 'blue': (50, 110, 230), 'yellow': (245, 195, 40)}
WHITE, BELT, VISOR = (242, 244, 247), (52, 56, 64), (22, 26, 34)
EYES = {(2, 3), (2, 4), (5, 3), (5, 4)}   # two tall white dots on the visor
# 3x5 pixel digits ("1" is 2 wide); two digits fill x 1..7 of the 8x12 chest face, rows 2..6
DIGITS = {'0': ['###', '#.#', '#.#', '#.#', '###'], '1': ['.#', '##', '.#', '.#', '.#'], '2': ['###', '..#', '###', '#..', '###'],
          '3': ['###', '..#', '###', '..#', '###'], '4': ['#.#', '#.#', '###', '..#', '..#'], '5': ['###', '#..', '###', '..#', '###'],
          '6': ['###', '#..', '###', '#.#', '###'], '7': ['###', '..#', '..#', '..#', '..#'], '8': ['###', '#.#', '###', '#.#', '###'],
          '9': ['###', '#.#', '###', '..#', '###']}


# role letters for 1v1 games (chest and back), 4 wide x 6 tall, x 2..5, rows 1..6 (row 8 is the belt)
LETTERS = {'C': ['####', '#...', '#...', '#...', '#...', '####'], 'E': ['####', '#...', '###.', '#...', '#...', '####']}


def letter_pixels(ch):
    return {(2 + c, 1 + r) for r, row in enumerate(LETTERS[ch]) for c, v in enumerate(row) if v == '#'}


def number_pixels(n):
    pts = set()
    for x0, d in ((1, f'{n:02d}'[0]), (5, f'{n:02d}'[1])):
        for r, row in enumerate(DIGITS[d]):
            pts |= {(x0 + c, 2 + r) for c, ch in enumerate(row) if ch == '#'}
    return pts


def unit(team_rgb, number):
    T, s = team_rgb, Skin()
    num = letter_pixels(number) if isinstance(number, str) else number_pixels(number)

    def head(f, x, y, w, h):
        if f == 'front' and 2 <= y <= 5 and 1 <= x <= 6:
            return WHITE if (x, y) in EYES else VISOR
        if f in ('left', 'right') and y in (3, 4) and x in (3, 4):
            return WHITE   # ear bolts
        return edge(T, f, x, y, w, h)
    s.paint('head', head)
    s.paint('hat', lambda f, x, y, w, h: dk(T, 0.75) if f == 'top' and x in (3, 4) and 1 <= y <= 6 else None)   # helmet ridge

    def body(f, x, y, w, h):
        if f in ('front', 'back' if isinstance(number, str) else 'front') and (x, y) in num:
            return WHITE
        if y == 8:
            return BELT
        return edge(T, f, x, y, w, h)
    s.paint('body', body)
    for a in ('rarm', 'larm'):   # white gloves
        s.paint(a, lambda f, x, y, w, h: edge(WHITE, f, x, y, w, h) if y >= 9 else (dk(T, 0.85) if y == 0 else edge(T, f, x, y, w, h)))
    for l in ('rleg', 'lleg'):   # white boots
        s.paint(l, lambda f, x, y, w, h: edge(WHITE, f, x, y, w, h) if y >= 9 else edge(dk(T, 0.88), f, x, y, w, h))
    return s


if __name__ == '__main__':
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'skins')
    os.makedirs(out, exist_ok=True)
    for t, c in TEAMS.items():
        for n in range(1, 13):
            random.seed(8)   # fixed noise: every run gives the same files
            unit(c, n).save(os.path.join(out, f'botcamp_{t}.png' if n == 1 else f'botcamp_{t}_{n:02d}.png'))
    for t, ch, nm in (('red', 'C', 'chaser'), ('cyan', 'E', 'evader')):   # 1v1 tag: role letter instead of a number
        random.seed(8)
        unit(TEAMS[t], ch).save(os.path.join(out, f'botcamp_{nm}.png'))
    print('skins written to', out)
