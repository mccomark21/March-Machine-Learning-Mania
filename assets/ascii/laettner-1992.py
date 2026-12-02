"""Christian Laettner, Duke vs. Kentucky, 1992 East Regional final. ASCII, ANSI 24-bit color."""
import os
import re
import shutil
import sys
import time

W, H = 80, 15  # total frame size (title line included), SPEC rule 4
FH = H - 1
FLOOR = FH - 2
RIM_X, RIM_Y = 70, 4
BOARD_X = 76
HILL_X = 3
CATCH_X = 55  # Laettner catches near the far free-throw line
FPS = 15

DUKE_HI = (60, 120, 235)
UK_HI = (90, 150, 255)
WHITE = (240, 240, 240)
SKIN = (230, 190, 150)
SKIN2 = (140, 95, 65)
BALL = (240, 120, 30)
WOOD = (176, 120, 66)
WOOD2 = (150, 98, 52)
CROWD = (40, 50, 90)
CROWD2 = (60, 60, 75)
RIMC = (255, 90, 20)
NET = (245, 245, 245)
GLASS = (150, 190, 220)
TRAIL = (255, 200, 80)
CLOCK = (255, 60, 40)
SKY = (12, 14, 24)

TITLE = " CHRISTIAN LAETTNER  |  1992 East Regional Final  |  Duke 104, Kentucky 103 "

# phase boundaries (frame numbers)
# windup, pass flight, catch+land, one dribble, turnaround, jumper flight, party, replay, party
P_THROW, P_PASS, P_CATCH, P_DRIB, P_TURN, P_SHOT = 10, 34, 40, 47, 55, 71
PARTY = 8  # celebration frames before the replay
PARTY_END = 3 * FPS  # celebration frames after the replay: about 3 seconds
P_CAPTION = P_SHOT + 3
P_REPLAY = P_SHOT + PARTY
R_SLOW = 3  # replay frames per R_SRC live frames
R_SRC = 2
R_LIVE = ((P_SHOT - P_PASS) * R_SLOW) // R_SRC  # replay frames from the catch to the release+flight
R_TAIL = 4  # replay frames for the net snap
P_HOLD = P_REPLAY + R_LIVE + R_TAIL
TOTAL = P_HOLD + PARTY_END
CONFETTI = [(255, 255, 255), (60, 120, 235), (255, 210, 60), (240, 80, 80), (120, 220, 255)]
SPIN = "@Q@G"  # ball rotation cycle
SHADOW = (70, 45, 25)
TRAILS = [(255, 200, 80), (200, 140, 60), (140, 95, 50)]
BUG = (255, 210, 40)


def fg(c):
    return "\x1b[38;2;%d;%d;%dm" % c


def bg(c):
    return "\x1b[48;2;%d;%d;%dm" % c


class Grid:
    def __init__(self):
        self.ch = [[" "] * W for _ in range(FH)]
        self.co = [[SKY] * W for _ in range(FH)]

    def put(self, x, y, s, c, solid=False):
        for i, ch in enumerate(s):
            xx = x + i
            if 0 <= xx < W and 0 <= y < FH and (solid or ch != " "):
                self.ch[y][xx] = ch
                self.co[y][xx] = c


def background(g, t, cheer):
    hush = P_TURN <= t < P_SHOT
    for y in range(0, 2):
        for x in range(W):
            v = (x * 7 + y * 13) % 11
            if not cheer:
                # stillness: a frozen crowd, darker while the shot is in the air
                if v < 6:
                    c = (25, 30, 55) if hush else (CROWD if (x + y) % 3 else CROWD2)
                    g.put(x, y, "o" if y % 2 else ".", c)
                continue
            # eruption: waving arms and flashbulbs
            w = (x + t + y) % 4
            if y == 0:
                g.put(x, y, "\\o/"[w % 3] if v < 9 else " ", (90, 140, 255) if (x // 3) % 2 else WHITE)
            else:
                g.put(x, y, "o" if v < 9 else " ", (70, 90, 160))
            if (x * 31 + t * 17 + y * 7) % 53 == 0:
                g.put(x, y, "*", (255, 255, 230))
    for x in range(W):
        g.put(x, FLOOR, "=", WOOD if x % 4 else WOOD2)
        g.put(x, FLOOR + 1, "_", WOOD2)
    g.put(W // 2, FLOOR + 1, "|", WHITE)
    g.put(CATCH_X + 3, FLOOR + 1, "|", WHITE)
    for y in range(RIM_Y - 2, RIM_Y + 2):
        g.put(BOARD_X, y, "#", GLASS)
    for y in range(RIM_Y + 2, FLOOR):
        g.put(BOARD_X + 2, y, "|", (120, 120, 130))
    g.put(BOARD_X, RIM_Y + 2, "\\_", (120, 120, 130))
    g.put(RIM_X, RIM_Y, "======", RIMC)


def net(g, k):
    """k: frames since the ball reached the rim, or -1 when the net is at rest."""
    snap = {
        0: [" \\@|/", "  \\/"],
        1: [" |@ |", " |  |", "  \\/"],
        2: [" |  |", " | @|", " |  |", "  \\/"],
        3: [" \\  /", "  ||", "  \\/  @"],
        4: [" /||\\", "  \\/"],
        5: [" \\||/", "  /\\"],
    }
    rows = snap.get(k, [" \\||/", "  \\/"])
    for i, r in enumerate(rows):
        for j, ch in enumerate(r):
            g.put(RIM_X + j, RIM_Y + 1 + i, ch, BALL if ch == "@" else NET)


def clock(g, i):
    secs = max(0.0, 2.1 * (1 - i / (P_SHOT - 1))) if i < P_SHOT else 0.0
    txt = " 0:%04.1f " % secs
    if i >= P_SHOT and (i // 3) % 2:
        txt = "        "
    g.put(1, 2, "DUKE 102  UK 103 OT" if i < P_SHOT else "DUKE 104  UK 103 OT", WHITE)
    g.put(21, 2, txt, CLOCK)


def player(g, x, pose, jersey, trim, skin, num, lift=0):
    """Draw a 5-row player. Feet are on row FLOOR-1 at column x (center) when lift is 0."""
    y = FLOOR - 5 - lift
    arms = {
        "throw": ["\\O ", " #\\"],
        "up": ["\\o/", " # "],
        "catch": [" O ", "-#-"],
        "dribble": [" O ", "/#\\"],
        "shoot": [" O/", " #|"],
    }.get(pose, [" O ", "/#\\"])
    g.put(x - 1, y, arms[0], skin)
    g.put(x - 1, y + 1, arms[1], skin)
    g.put(x, y + 1, "#", jersey)
    g.put(x, y + 2, num, trim)
    legs = "/ \\" if lift or pose in ("throw", "dribble") else "| |"
    g.put(x - 1, y + 3, legs, jersey)
    if lift == 0:
        g.put(x - 1, y + 4, "^ ^", trim)


def fallen(g, x, num):
    """Kentucky player flat on the floor."""
    g.put(x - 3, FLOOR - 1, "o-##-<", UK_HI)
    g.put(x - 3, FLOOR - 1, "o", SKIN)
    g.put(x, FLOOR - 2, num, WHITE)


def kneel(g, x, num):
    g.put(x, FLOOR - 3, "o", SKIN)
    g.put(x - 1, FLOOR - 2, "/#", UK_HI)
    g.put(x - 1, FLOOR - 1, "_|", UK_HI)


def flight(x0, y0, x1, y1, t, peak):
    """True parabola: x linear in t, y = line + peak * 4t(1-t). Floats in, ints out."""
    x = x0 + (x1 - x0) * t
    y = y0 + (y1 - y0) * t - peak * 4 * t * (1 - t)
    return round(x), round(y)


def ball(g, x, y, i, trail=()):
    """Ball with a spin glyph, a fading trail, and a floor shadow."""
    for n, (tx, ty) in enumerate(trail[:3]):
        g.put(tx, ty, "o.."[n], TRAILS[n])
    g.put(x, FLOOR - 1, "_" if y < FLOOR - 4 else "o", SHADOW)
    g.put(x, y, SPIN[i % len(SPIN)], BALL)


def shooter(g, lx, k):
    """Laettner's turnaround jumper. k: frames since P_TURN."""
    pose, lift = ("shoot" if k < 6 else "up"), ((0, 1, 2, 2, 2, 1)[k] if k < 6 else 0)
    player(g, lx, pose, WHITE, DUKE_HI, SKIN, "32", lift)
    g.put(lx - 3, FLOOR - 6 - lift, "LAETTNER", DUKE_HI)


def shot_ball(g, lx, t, spin, step):
    """The jumper in flight at time t in [0, 1]. step: trail spacing in t."""
    pts = [flight(lx + 1, FLOOR - 8, RIM_X + 2, RIM_Y, max(0.0, t - d * step), 4) for d in range(4)]
    ball(g, *pts[0], spin, pts[1:] if t > 0 else ())


def replay(i):
    """Slow-motion instant replay from the catch to the net: wide framing, desaturated, REPLAY bug."""
    k = i - P_REPLAY
    if k < R_LIVE:
        g = frame(P_PASS + (k * R_SRC) // R_SLOW)
    else:
        g = Grid()
        background(g, P_TURN, False)
        clock(g, P_SHOT)
        lx = CATCH_X
        player(g, lx + 6, "up", UK_HI, WHITE, SKIN, "4")
        player(g, lx - 5, "up", UK_HI, WHITE, SKIN, "3")
        player(g, HILL_X, "", WHITE, DUKE_HI, SKIN2, "33")
        g.put(HILL_X - 2, FLOOR - 6, "HILL", DUKE_HI)
        shooter(g, lx, 6)
        net(g, k - R_LIVE)
    for y in range(FH):
        for x in range(W):
            c = g.co[y][x]
            m = sum(c) // 3
            g.co[y][x] = tuple((v + m) // 2 for v in c)
    g.put(W - 12, 1, "> REPLAY   " if (i // 4) % 2 else "  REPLAY   ", BUG, True)
    g.put(W - 12, 2, "  slow-mo  ", (170, 170, 170), True)
    return g


def frame(i):
    if P_REPLAY <= i < P_HOLD:
        return replay(i)
    g = Grid()
    party = i >= P_SHOT
    background(g, i, party)
    clock(g, i)
    net(g, i - P_SHOT if P_SHOT <= i < P_SHOT + 6 else -1)
    # Laettner drifts back toward the pass, then steps through the catch
    if i < P_PASS:
        lx = CATCH_X + 3 - (i * 3) // P_PASS
    elif i < P_CATCH:
        lx = CATCH_X + (1 if i < P_PASS + 3 else 0)
    else:
        lx = CATCH_X
    # Kentucky defenders contest, then fall after the shot
    if i < P_SHOT + 3:
        jump = P_PASS - 4 <= i < P_PASS
        player(g, lx + (4 if i < P_TURN else 6), "up", UK_HI, WHITE, SKIN, "4",
               lift=(1 if jump else 0) + (1 if P_PASS - 3 <= i < P_PASS - 1 else 0))
        player(g, lx - 5 - (1 if P_DRIB <= i < P_TURN and i % 2 else 0),
               "up" if P_TURN <= i < P_SHOT else "", UK_HI, WHITE, SKIN, "3",
               lift=1 if P_TURN + 3 <= i < P_TURN + 7 else 0)
    else:
        fallen(g, lx + 8, "4")
        kneel(g, lx - 14, "3") if i < P_SHOT + 8 else fallen(g, lx - 13, "3")
    # Grant Hill: wind up, step, release, follow through, then run to the pile
    if not party:
        hp = "" if i < 3 else ("throw" if i < P_PASS - 6 else "up" if i < P_PASS else "")
        hx = HILL_X + (1 if 5 <= i < P_PASS else 0)
    else:
        hp, hx = "up", min(lx - 7, HILL_X + (i - P_SHOT) * 3)
    player(g, hx, hp, WHITE, DUKE_HI, SKIN2, "33")
    g.put(hx - 2, FLOOR - 6, "HILL", DUKE_HI)
    if party:
        # the Duke bench rushes the floor
        for n, (start, stop, num) in enumerate([(-4, lx - 21, "21"), (-10, lx - 26, "12"), (-16, lx - 31, "30")]):
            bx = min(stop, start + (i - P_SHOT) * 3)
            if bx > 0:
                player(g, bx, "up" if bx == stop else "dribble", WHITE, DUKE_HI, SKIN if n % 2 else SKIN2, num,
                       lift=1 if bx == stop and (i + n) % 4 < 2 else 0)
    # Laettner footwork
    pose = None
    if i < P_PASS - 6:
        pose, lift = ("catch" if i % 8 < 4 else ""), 0
    elif i < P_PASS:
        pose, lift = "up", (1 if i < P_PASS - 4 else 2 if i < P_PASS - 1 else 1)
    elif i < P_CATCH:
        pose, lift = "catch", (1 if i == P_PASS else 0)
    elif i < P_DRIB:
        pose, lift = "dribble", 0
    elif i < P_TURN:
        k = i - P_DRIB
        pose, lift = ("catch" if k < 3 else "dribble" if k < 5 else "shoot"), 0
        lx += (-1, -1, 0, 1, 1, 0, 0, 0)[k]  # pump fake left, pivot back right
    elif i < P_SHOT:
        shooter(g, lx, i - P_TURN)
    else:
        pose, lift = "up", (1, 2, 2, 1, 0, 0)[(i - P_SHOT) % 6]
    if pose is not None:
        player(g, lx, pose, WHITE, DUKE_HI, SKIN, "32", lift)
        g.put(lx - 3, FLOOR - 6 - lift, "LAETTNER", DUKE_HI)
    # the ball
    if i < P_THROW:
        g.put(HILL_X + (1 if i < 5 else 2), FLOOR - 5 - (i // 2) % 2, "@", BALL)
    elif i < P_PASS:
        n = P_PASS - P_THROW
        pts = [flight(HILL_X + 2, FLOOR - 7, lx, FLOOR - 8, max(0, i - P_THROW - d) / n, 5)
               for d in range(4)]
        ball(g, *pts[0], i, pts[1:] if i - P_THROW > 0 else ())
    elif i < P_CATCH:
        g.put(lx, FLOOR - 7 - lift, "@", BALL)  # ball secured over his head
        if i < P_PASS + 2:
            g.put(lx - 1, FLOOR - 8, "*", TRAIL)
    elif i < P_DRIB:
        k = i - P_CATCH
        by = (FLOOR - 4, FLOOR - 3, FLOOR - 2, FLOOR - 1, FLOOR - 2, FLOOR - 3, FLOOR - 4)[k]
        g.put(lx + 2, by, SPIN[k % 4], BALL)
        if by == FLOOR - 1:
            g.put(lx + 1, FLOOR - 1, "\\ /", TRAIL)
    elif i < P_TURN:
        k = i - P_DRIB
        g.put(lx + (-2 if k < 3 else 1), FLOOR - 4 - (1 if k >= 5 else 0), "@", BALL)
        if k < 3:
            g.put(lx - 10, FLOOR - 4, "fake,", TRAIL)
        else:
            g.put(lx - 10, FLOOR - 3, "turn", TRAIL)
            g.put(lx - 3, FLOOR - 3, "~" if k % 2 else "-", TRAIL)
    elif i < P_SHOT:
        n = P_SHOT - P_TURN
        shot_ball(g, lx, (i - P_TURN) / n, i, 1 / n)
    else:
        k = i - P_SHOT
        if k >= 4:
            hy = min(FLOOR - 1, RIM_Y + 2 + (k - 4))
            if hy < FLOOR - 1 or k % 4 < 2:
                g.put(RIM_X + 3, hy if hy < FLOOR - 1 else FLOOR - 1 - (k // 2) % 2, "@", BALL)
        if (i // 4) % 2 == 0:
            g.put(30, 2, "*  GOOD!  DUKE WINS!  *", TRAIL)
        g.put(30, 3, "on to the Final Four", DUKE_HI)
        for j in range(40):
            cx = (j * 37 + 11) % W
            cy = 2 + (j * 3 + k) % 9
            cx = max(0, min(W - 1, cx + (k + j) % 3 - 1))
            if 2 <= cy < FLOOR - 1 and g.ch[cy][cx] == " ":
                g.put(cx, cy, "*,'`."[j % 5], CONFETTI[j % 5])
    if i >= P_CAPTION:
        cap = " THE SHOT | Laettner 31 pts, 10-10 FG, 10-10 FT | Duke to Final Four "
        for x in range(W):
            g.ch[FLOOR + 1][x] = " "
        n = len(cap) if i >= P_HOLD else min(len(cap), (i - P_CAPTION + 1) * 8)
        g.put((W - len(cap)) // 2, FLOOR + 1, cap[:n], (255, 220, 90))
        g.put(0, FLOOR + 1, "|", DUKE_HI)
        g.put(W - 1, FLOOR + 1, "|", DUKE_HI)
    return g


def render(g):
    out = [bg((0, 0, 0)) + fg(DUKE_HI) + "\x1b[1m" + TITLE.center(W)[:W] + "\x1b[22m"]
    for y in range(FH):
        line, last = [bg(SKY)], None
        for x in range(W):
            c = g.co[y][x]
            if c != last:
                line.append(fg(c))
                last = c
            line.append(g.ch[y][x])
        out.append("".join(line))
    return "\n".join(out) + "\x1b[0m"


ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


def check():
    frames = [render(frame(i)) for i in range(TOTAL)]
    for f in frames:
        assert not f.endswith("\n"), "newline after last row"
        lines = f.split("\n")
        assert len(lines) == H, "rows: %d, expected %d" % (len(lines), H)
        for ln in lines:
            vis = ANSI.sub("", ln)
            assert len(vis) == W, "row width: %d, expected %d" % (len(vis), W)
    assert (W, H) == (80, 15), "frame size must be 80x15"
    assert len(set(frames)) >= 24, "need 24 distinct frames"
    assert TOTAL >= 24
    print("OK %d frames" % TOTAL)


def main():
    os.system("")
    if "--check" in sys.argv:
        check()
        return 0
    cols, rows = shutil.get_terminal_size()
    if cols < W or rows < H:
        print("Terminal too small: %dx%d. Required size: %dx%d." % (cols, rows, W, H))
        return 1
    frames = [render(frame(i)) for i in range(TOTAL)]
    sys.stdout.write("\x1b[?25l\x1b[2J")
    try:
        i = 0
        while True:
            sys.stdout.write("\x1b[H" + frames[i % TOTAL])
            sys.stdout.flush()
            time.sleep(1 / FPS)
            i += 1
    except KeyboardInterrupt:
        pass
    finally:
        sys.stdout.write("\x1b[0m\x1b[?25h\x1b[2J\x1b[H")
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
