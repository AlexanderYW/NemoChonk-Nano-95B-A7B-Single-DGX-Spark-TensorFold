#!/usr/bin/env python3
"""Write scripts/banner.sh, the start.sh banner: NemoChonk, a chonky ginger tabby fat cat with a curling striped tail,
beside ALEXANDER YW in a chunky pixel font with a drop shadow, on a Mistral brand orange sunset gradient. Everything is
drawn here, two pixels a character cell (the upper half block with a foreground and a background colour), so the art
needs a truecolour terminal.

Usage: python3 -I scripts/make_banner.py > scripts/banner.sh
"""

SUBTITLE = "NemoChonk-Nano-95B · one DGX Spark"

# A chonky ginger tabby fat cat (35 x 32 pixels, centered at x=14, curling striped tail on the right):
# # orange fur, s darker tabby stripes, i pink inner ears, e dark eyes, h eye sparkles, n pink nose,
# m cat mouth, c cream muzzle/belly/tail-tip, w whiskers, p cream paws, d paw toe lines,
# t/T curling striped tail, g warm floor line.
CAT = """
...................................
.......#.............#.............
......###...........###............
......#i##.........##i#............
.....##ii###.s.s.###ii##...........
.....##iii###s#s###iii##...........
.....########s#s########...........
....#####################..........
....ss#################ss..........
..ww####he#########he####ww........
....####ee#########ee####..........
..ww######cccnnnccc######ww........
....#####cccccnccccc#####..........
....#####cccmmcmmccc#####..........
.....#####ccccccccc#####...........
....######s#######s######..........
...######ss#ccccc#ss######.........
..######ss#ccccccc#ss######........
..######s#ccccccccc#s######...ccc..
.######ss#ccccccccc#ss######.ctTTt.
.######s#ccccccccccc#s######.tT##tt
.#######ccccccccccccc#######..tt##t
.######scccccccccccccs######...ttTt
.#####sscccccccccccccss#####...t##t
.######scccccccccccccs######..ttTTt
..#####scccccccccccccs#####..tt##t.
..######sccccccccccccs#####.ttTTt..
...######cccccccccccc######tt##t...
....####ppppccccccpppp####ttTTt....
....###ppdppp####pppdpp###t##t.....
.....##ppdppp####pppdpp####tt......
..ggggggggggggggggggggggggggggg....
"""

# A 7 x 9 pixel font, two-pixel strokes.
FONT = {
    "A": ["..###..", ".##.##.", "##...##", "##...##", "#######", "#######", "##...##", "##...##", "##...##"],
    "L": ["##.....", "##.....", "##.....", "##.....", "##.....", "##.....", "##.....", "#######", "#######"],
    "E": ["#######", "#######", "##.....", "##.....", "######.", "##.....", "##.....", "#######", "#######"],
    "X": ["##...##", "##...##", ".##.##.", ".##.##.", "..###..", ".##.##.", ".##.##.", "##...##", "##...##"],
    "N": ["##...##", "###..##", "###..##", "####.##", "##.####", "##..###", "##..###", "##...##", "##...##"],
    "D": ["#####..", "######.", "##..###", "##...##", "##...##", "##...##", "##..###", "######.", "#####.."],
    "R": ["######.", "#######", "##...##", "##...##", "######.", "#####..", "##.###.", "##..###", "##...##"],
    "Y": ["##...##", "##...##", ".##.##.", ".##.##.", "..###..", "..###..", "..###..", "..###..", "..###.."],
    "W": ["##...##", "##...##", "##...##", "##.#.##", "##.#.##", "#######", "###.###", "##...##", "#.....#"],
}

# Mistral AI brand palette: bright yellow (#FFD800) -> gold (#FFAC00) -> Mistral orange (#FF7605) -> red-orange (#EB2A08).
MISTRAL = [
    (0.00, (255, 216, 0)),
    (0.30, (255, 172, 0)),
    (0.62, (255, 118, 5)),
    (1.00, (235, 42, 8)),
]
SHADOW = (74, 26, 10)
MUTED = (168, 152, 140)
FUR = [(0.0, (255, 182, 30)), (0.45, (255, 126, 10)), (1.0, (226, 68, 12))]
STRIPE = [(0.0, (202, 78, 10)), (1.0, (148, 38, 8))]
BELLY = [(0.0, (255, 236, 192)), (1.0, (242, 204, 146))]
CAT_COLOURS = {
    "i": (255, 152, 148),   # pink inner ears
    "e": (30, 18, 16),      # dark espresso eyes
    "h": (255, 250, 232),   # eye highlights
    "n": (255, 118, 134),   # pink nose
    "m": (146, 62, 30),     # cat mouth
    "w": (244, 218, 182),   # whiskers
    "p": (255, 246, 228),   # cream paws
    "d": (208, 168, 124),   # paw toe dividers
    "g": (96, 52, 32),      # warm floor bar
}
ESC = "\x1b"


def mix(stops, t):
    t = min(1.0, max(0.0, t))
    for (t0, c0), (t1, c1) in zip(stops, stops[1:]):
        if t <= t1:
            f = (t - t0) / (t1 - t0) if t1 > t0 else 0.0
            return tuple(round(a + (b - a) * f) for a, b in zip(c0, c1))
    return stops[-1][1]


def chonk():
    """The fat cat as a grid of colours (None: empty): Mistral orange ginger fur, darker tabby stripes, cream belly."""
    rows = [r for r in CAT.strip("\n").split("\n")]
    h, w = len(rows), max(map(len, rows))
    grid = []
    for y, row in enumerate(rows):
        out = []
        t = y / (h - 1)
        for x, ch in enumerate(row.ljust(w, ".")):
            if ch in ("#", "t"):
                out.append(mix(FUR, t))
            elif ch in ("s", "T"):
                out.append(mix(STRIPE, t))
            elif ch == "c":
                out.append(mix(BELLY, (y - 11) / 18))
            elif ch in CAT_COLOURS:
                out.append(CAT_COLOURS[ch])
            else:
                out.append(None)
        grid.append(out)
    return grid


def name(lines):
    """Rows of letters as one grid: Mistral orange gradient along the diagonal, a burnt-rust shadow one pixel down-right."""
    words = []
    for text in lines:
        cols = []
        for i, ch in enumerate(text):
            if i:
                cols.append(["."] * 9)
            glyph = FONT[ch]
            for x in range(7):
                cols.append([glyph[y][x] for y in range(9)])
        words.append(["".join(c[y] for c in cols) for y in range(9)])
    width = max(len(w[0]) for w in words) + 1
    pix = []
    for i, w in enumerate(words):
        if i:
            pix += ["." * width] * 2
        pix += [r.ljust(width, ".") for r in w] + ["." * width]
    h = len(pix)
    grid = []
    for y in range(h):
        out = []
        for x in range(width):
            if pix[y][x] == "#":
                out.append(mix(MISTRAL, (x + 0.6 * y) / (width + 0.6 * h)))
            elif x and y and pix[y - 1][x - 1] == "#":
                out.append(SHADOW)
            else:
                out.append(None)
        grid.append(out)
    return grid


def cells(grid):
    """Pixel rows two at a time as character cells: (char, foreground, background)."""
    if len(grid) % 2:
        grid = grid + [[None] * len(grid[0])]
    lines = []
    for y in range(0, len(grid), 2):
        row = []
        for top, bottom in zip(grid[y], grid[y + 1]):
            if top is None and bottom is None:
                row.append((" ", None, None))
            elif bottom is None:
                row.append(("▀", top, None))
            elif top is None:
                row.append(("▄", bottom, None))
            elif top == bottom:
                row.append(("█", top, None))
            else:
                row.append(("▀", top, bottom))
        lines.append(row)
    return lines


def render(row):
    s, cur = "", (None, None)
    for ch, fg, bg in row:
        if (fg, bg) != cur:
            s += ESC + "[0m"
            if bg == "bold":    # text: bold, no background
                s += ESC + "[1m"
            if fg:
                s += ESC + "[38;2;%d;%d;%dm" % fg
            if bg and bg != "bold":
                s += ESC + "[48;2;%d;%d;%dm" % bg
            cur = (fg, bg)
        s += ch
    return (s + ESC + "[0m").rstrip() if cur != (None, None) else s.rstrip()


def credit(width):
    """\"TensorFold by Ash Hart\" centred in `width`: the engine and its author in bold Mistral orange, "by" dimmed."""
    engine, author = "TensorFold", "Ash Hart"
    text = [(ch, mix(MISTRAL, 0.5 * i / (len(engine) - 1)), "bold") for i, ch in enumerate(engine)]
    text += [(ch, MUTED if ch != " " else None, None) for ch in " by "]
    text += [(ch, mix(MISTRAL, 0.5 + 0.5 * i / (len(author) - 1)) if ch != " " else None, "bold" if ch != " " else None)
             for i, ch in enumerate(author)]
    pad = max(0, (width - len(text)) // 2)
    return [(" ", None, None)] * pad + text + [(" ", None, None)] * max(0, width - pad - len(text))


def compose(words, gap=4):
    left = cells(chonk())
    lw = len(left[0])
    left += [[(" ", None, None)] * lw, credit(lw)]
    right = cells(name(words))
    rw = len(right[0])
    sub = SUBTITLE.rjust(rw)
    right += [[(" ", None, None)] * rw, [(ch, MUTED if ch != " " else None, None) for ch in sub]]
    top = 1
    n = max(len(left), top + len(right))
    out = []
    for i in range(n):
        l = left[i] if i < len(left) else [(" ", None, None)] * lw
        r = right[i - top] if 0 <= i - top < len(right) else []
        out.append(render(l + [(" ", None, None)] * gap + r))
    return out, lw + gap + rw


def function(fname, lines):
    body = "\n".join(lines)
    assert "'" not in body
    return "%s() {\n  printf '%%s\\n' '%s'\n}\n" % (fname, body)


def main():
    wide, wide_w = compose(["ALEXANDER", "YW"])
    narrow, narrow_w = compose(["ALEX", "ANDER", "YW"])
    print("# shellcheck shell=bash")
    print("# The start.sh banner: NemoChonk the fat cat beside ALEXANDER YW, truecolour Mistral-orange half-block art; TensorFold by Ash Hart under the cat.")
    print("# Generated by scripts/make_banner.py; `banner` prints the widest form the terminal fits (%d or %d+ columns), else nothing."
          % (wide_w, narrow_w))
    print()
    print(function("_banner_wide", wide))
    print(function("_banner_narrow", narrow))
    print("banner() {")
    print("  [[ -t 1 ]] || return 0                       # a log or a pipe: no art")
    print("  local cols")
    print("  cols=$(tput cols 2>/dev/null || echo 120)")
    print("  if (( cols >= %d )); then _banner_wide; elif (( cols >= %d )); then _banner_narrow; fi" % (wide_w, narrow_w))
    print("}")


if __name__ == "__main__":
    main()
