"""Render laettner-1992.py frames into one looping animated SVG.

Usage: python laettner-1992_svg.py [output.svg]
"""
import sys
from xml.sax.saxutils import escape

import importlib.util
import os

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("laettner", os.path.join(HERE, "laettner-1992.py"))
J = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(J)

FPS = 15
CW, CH = 8.4, 16          # cell width and height in px
FONT = 14


GAMMA = 0.7              # < 1 brightens; dark colors rise the most


def hexc(c):
    return "#%02x%02x%02x" % tuple(round(255 * (v / 255) ** GAMMA) for v in c)


def main(out):
    frames = [J.frame(i) for i in range(J.TOTAL)]
    colors = {}

    def cls(c):
        if c not in colors:
            colors[c] = "c%d" % len(colors)
        return colors[c]

    title = J.TITLE.center(J.W)[: J.W]
    width, height = J.W * CW, J.H * CH
    rowlen = J.W * CW

    def b36(n):
        d = "0123456789abcdefghijklmnopqrstuvwxyz"
        out = ""
        while True:
            out = d[n % 36] + out
            n //= 36
            if not n:
                return out

    # each distinct row is defined once and reused by every frame that shows it
    rowdefs, groups = {}, []
    for g in frames:
        uses = []
        for y in range(J.FH):
            runs, cur, buf = [], None, []
            for x in range(J.W):
                ch = g.ch[y][x]
                # a space takes the color of the run it is in, so same-color text merges across gaps
                c = cur if ch == " " else g.co[y][x]
                if c != cur and buf:
                    runs.append((cur, "".join(buf)))
                    buf = []
                cur = c
                buf.append(ch)
            runs.append((cur, "".join(buf)))
            if all(s.strip() == "" for _, s in runs):
                continue
            spans = "".join(
                escape(s) if c is None else '<tspan class="%s">%s</tspan>' % (cls(c), escape(s))
                for c, s in runs
            )
            key = (y, spans)
            if key not in rowdefs:
                rowdefs[key] = b36(len(rowdefs))
            uses.append('<use href="#%s"/>' % rowdefs[key])
        groups.append("".join(uses))

    n, dur = len(groups), len(groups) / FPS
    css = [
        "text{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:%dpx;white-space:pre}" % FONT,
        ".f{visibility:hidden;animation:k %gs infinite}" % dur,
        "@keyframes k{0%%{visibility:visible}%.4f%%{visibility:hidden}100%%{visibility:hidden}}" % (100 / n),
        ".t{fill:%s;font-weight:bold}" % hexc(J.DUKE_HI),
    ]
    css += [".%s{fill:%s}" % (k, hexc(c)) for c, k in colors.items()]
    for i in range(n):
        css.append(".f%d{animation-delay:%gs}" % (i, i / FPS - dur))

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %g %g" width="%g" height="%g" role="img" aria-label="ASCII animation of Christian Laettner hitting the 1992 buzzer-beater against Kentucky">' % (width, height, width, height),
        "<style>%s</style>" % "".join(css),
        '<rect width="%g" height="%g" fill="%s"/>' % (width, height, hexc(J.SKY)),
        '<rect width="%g" height="%g" fill="%s"/>' % (width, CH, hexc((8, 8, 8))),
        '<text class="t" x="0" y="%g" textLength="%g" lengthAdjust="spacing">%s</text>' % (CH - 4, rowlen, escape(title)),
    ]
    parts.append("<defs>")
    parts += [
        '<text id="%s" y="%g" textLength="%g" lengthAdjust="spacing">%s</text>' % (rid, (y + 2) * CH - 4, rowlen, spans)
        for (y, spans), rid in rowdefs.items()
    ]
    parts.append("</defs>")
    parts += ['<g class="f f%d">%s</g>' % (i, body) for i, body in enumerate(groups)]
    parts.append("</svg>")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(parts) + "\n")
    print("wrote %s: %d frames, %.1f KB" % (out, n, sum(len(p) for p in parts) / 1024))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "laettner-1992.svg"))
