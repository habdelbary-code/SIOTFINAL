"""Generate the four pixel-art fatigue avatars for the dashboard.

Run: python -m app.tools.make_avatar_svgs
"""

from __future__ import annotations

from pathlib import Path

W, H = 112, 40
OUT = Path(__file__).resolve().parents[1] / "dashboard" / "assets" / "avatar"

# Palette: #000000 #B6465F #890620 #F0EFF4 #729B79, plus derived tints.
INK, ROSE, CRIMSON, MIST, GREEN = "#000000", "#B6465F", "#890620", "#F0EFF4", "#729B79"
LEVELS = [  # sky top, sky bottom, mountains, hills, grass, leaves (light, dark), sky body
    dict(sky=("#FFFFFF", MIST), mtn="#D9A3B0", hill="#A9C4AD", grass="#86AC8C", leaf=("#729B79", "#567C5D"), body="sun_high"),
    dict(sky=(MIST, "#E7E1EA"), mtn="#C77F91", hill="#9BB79F", grass="#7EA384", leaf=("#7E9B78", "#5F7C5B"), body="sun_low"),
    dict(sky=(ROSE, "#E9C3CC"), mtn=CRIMSON, hill="#7F9A82", grass="#6C8B71", leaf=("#8C9670", "#6E7754"), body="sunset"),
    dict(sky=(INK, "#3A0410"), mtn="#5C0416", hill="#3F5543", grass="#34473A", leaf=("#55705A", "#3F5545"), body="moon"),
]
SUN, MOON, TRUNK, TRUNK_DARK = "#FFD978", MIST, "#5A3A33", "#2B1A17"


def svg(level: int) -> str:
    L = LEVELS[level]
    px: dict[tuple[int, int], str] = {}

    def put(x, y, c):
        if 0 <= x < W and 0 <= y < H:
            px[(x, y)] = c

    # sky: two tones with a dithered band in between
    for y in range(H):
        for x in range(W):
            top = y < 12 or (y < 16 and (x + y) % 2 == 0)
            put(x, y, L["sky"][0] if top else L["sky"][1])
    # sun / moon / stars
    body = L["body"]
    if body == "moon":
        for x, y in [(9, 4), (23, 9), (40, 3), (61, 7), (77, 2), (103, 10), (33, 14)]:
            put(x, y, MOON)
        cx, cy = 92, 7
        for dx in range(-3, 4):
            for dy in range(-3, 4):
                if dx * dx + dy * dy <= 10 and not ((dx + 2) ** 2 + (dy - 1) ** 2 <= 8):
                    put(cx + dx, cy + dy, MOON)
    else:
        cx, cy = {"sun_high": (90, 7), "sun_low": (94, 13), "sunset": (97, 19)}[body]
        for dx in range(-4, 5):
            for dy in range(-4, 5):
                if dx * dx + dy * dy <= 17:
                    put(cx + dx, cy + dy, SUN)
    # mountains: two jagged ridges
    for x in range(W):
        ridge = 20 + abs((x % 38) - 19) // 2 - (3 if 30 < x < 70 else 0)
        for y in range(ridge, H):
            put(x, y, L["mtn"])
    # rolling hills
    for x in range(W):
        top = 27 + (abs((x % 24) - 12) // 4)
        for y in range(top, H):
            put(x, y, L["hill"])
    # meadow with small flowers
    for x in range(W):
        for y in range(32, H):
            put(x, y, L["grass"])
        if (x * 7) % 11 == 0:
            put(x, 33 + (x % 4), ROSE if x % 2 else MIST)
    # tree: trunk with a face, canopy that droops with fatigue
    tx = 52
    for y in range(20, 36):
        for x in range(tx, tx + 8):
            put(x, y, TRUNK_DARK if x in (tx, tx + 7) else TRUNK)
    put(tx - 1, 35, TRUNK_DARK); put(tx + 8, 35, TRUNK_DARK)   # roots
    ccx, ccy = tx + 4, 13 + level                                 # canopy sinks as fatigue rises
    rx, ry = 13 - level, 9 - level // 2
    for dx in range(-rx, rx + 1):
        for dy in range(-ry, ry + 1):
            if (dx / rx) ** 2 + (dy / ry) ** 2 <= 1.0:
                shade = L["leaf"][1] if (dy > ry // 3 or (dx * 3 + dy * 5) % 7 == 0) else L["leaf"][0]
                put(ccx + dx, ccy + dy, shade)
    if level >= 2:                                                # drooping leaf tips
        for dx in (-rx + 1, -rx + 4, rx - 4, rx - 1):
            for d in range(level):
                put(ccx + dx, ccy + ry + 1 + d, L["leaf"][1])
    # face on the trunk (y ~ 24-30)
    ey = 25
    eyes = {0: [(0, 0), (0, 1)], 1: [(0, 0), (0, 1)], 2: [(0, 1)], 3: [(0, 1)]}[level]
    for ex in (tx + 2, tx + 5):
        for _, dy in eyes:
            put(ex, ey + dy, INK)
        if level == 3:
            put(ex - 1, ey + 1, INK)
    mouth = {0: [(tx + 2, 29), (tx + 3, 30), (tx + 4, 30), (tx + 5, 29)],
             1: [(tx + 3, 29), (tx + 4, 29)],
             2: [(tx + 3, 30), (tx + 4, 30)],
             3: [(tx + 3, 30), (tx + 4, 29)]}[level]
    for p in mouth:
        put(*p, INK)
    if level == 0:   # cheeks
        put(tx + 1, 28, ROSE); put(tx + 6, 28, ROSE)
    if level == 3:   # zzz
        z = [(0, 0), (1, 0), (2, 0), (3, 0), (2, 1), (1, 2), (0, 3), (1, 3), (2, 3), (3, 3)]   # a 4x4 "Z"
        for ox, oy in ((65, 9), (71, 4)):
            for x, y in z:
                put(ox + x, oy + y, MOON)

    # run-length encode rows into rects to keep the file small
    rects = []
    for y in range(H):
        x = 0
        while x < W:
            c = px[(x, y)]
            x2 = x
            while x2 + 1 < W and px[(x2 + 1, y)] == c:
                x2 += 1
            rects.append(f'<rect x="{x}" y="{y}" width="{x2 - x + 1}" height="1" fill="{c}"/>')
            x = x2 + 1
    labels = ["fresh", "a little tired", "tired", "exhausted"]
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" shape-rendering="crispEdges" '
            f'role="img" aria-label="Tree avatar: {labels[level]}">\n<title>Tree avatar: {labels[level]}</title>\n'
            + "\n".join(rects) + "\n</svg>\n")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for lvl in range(len(LEVELS)):
        (OUT / f"fatigue_{lvl}.svg").write_text(svg(lvl), encoding="utf-8")
        print(f"wrote {OUT / f'fatigue_{lvl}.svg'}")


if __name__ == "__main__":
    main()
