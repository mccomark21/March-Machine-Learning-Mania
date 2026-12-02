# ASCII March Madness Moments: Shared Spec

Each candidate is one animation of one famous NCAA tournament moment. The user picks one
winner for the README. Written 2026-12-02.

## Files per candidate

- `assets/ascii/<slug>.py`: the terminal animation.
- `assets/ascii/<slug>_svg.py`: a renderer that writes `assets/ascii/<slug>.svg`, one looping animated SVG.
- `assets/ascii/<slug>.svg`: the rendered output. GitHub READMEs play animated SVG in an `<img>` tag.

Copy the pattern from `C:\Users\mccom\repos\ascii-dunks\jordan.py` and `jordan_svg.py`.
Do not edit anything in `ascii-dunks`.

## Hard rules

1. Use Python 3.11 and the standard library only.
2. Use ANSI 24-bit color (`\x1b[38;2;R;G;Bm`). Use the team colors of the moment.
3. On Windows, call `os.system("")` at start to enable VT processing.
4. Fit every frame in 80 columns by 15 rows, title line included. Do not write a newline after the last row. (Changed 2026-12-02 from 74x23: the user wants each animation to fit its herdr pane. Each pane layout rect is 86x17, so the interior is about 83x15.)
5. Redraw in place with `\x1b[H` and hide the cursor. Do not clear the screen each frame.
6. Loop until Ctrl+C. On exit, reset color, show the cursor, and clear the screen.
7. Target 12 to 20 fps. Use at least 24 frames per cycle.
8. Show a title line with the player, the year, and the game.
9. Support `--check`. It renders every frame once with no sleep, asserts the size limits, prints `OK <n> frames`, and exits 0.
10. Keep the SVG under 1 MB.

## Assignments (each agent takes only its own moment)

| Slug | Moment |
| --- | --- |
| `laettner-1992` | Christian Laettner, Duke vs. Kentucky, 1992 East Regional final. Grant Hill throws the full-court pass. Laettner catches, dribbles, turns and hits the buzzer-beater. |
| `charles-1983` | Lorenzo Charles, NC State vs. Houston, 1983 title game. Whittenburg's air ball, Charles' put-back dunk at the buzzer, Jim Valvano running onto the court looking for someone to hug. |
| `jenkins-2016` | Kris Jenkins, Villanova vs. North Carolina, 2016 title game. Arcidiacono brings the ball up and drops it back. Jenkins hits the trailing three at the buzzer. |

## Outcome

On 2026-12-02 the user picked `laettner-1992`. Three agents then built variants from it:
camera work, crowd and story, and motion. The user chose the crowd variant as the base. The
final version adds the slow-motion replay (wide framing only, from the catch through the
shot) and the motion work. It has 8 celebration frames before the replay and a longer
celebration after it. The user rejected the close-up shot because it "looks silly". The
other moments and variants were deleted. Only `laettner-1992.*` remains, and the README shows
its SVG.

## Run

```
python assets/ascii/<slug>.py          # animate
python assets/ascii/<slug>.py --check  # self-test
python assets/ascii/<slug>_svg.py      # write the SVG
```
