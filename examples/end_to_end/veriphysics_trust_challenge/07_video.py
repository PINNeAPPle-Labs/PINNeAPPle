"""Stage 7: the cuts, the stills for social and the thumbnail.

    python examples/end_to_end/veriphysics_trust_challenge/07_video.py [--out DIR] [--4k] [--silent]

Renders, from the files stage 5 wrote:

* the main cut, 73 s at 1920x1080 (or 3840x2160 with ``--4k``);
* a short cut of about 20 s, for a feed;
* the same short cut vertical (9:16, 1080x1920) and square (1:1, 1080x1080);
* a GIF of the short cut and the thumbnail.

Nothing is uploaded: the files land in ``--out`` (default ``~/Downloads/veriphysics-trust``). Video does not belong in
a git history; the scripts, the figures and the numbers that made it do.
"""
from __future__ import annotations

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path[:0] = [HERE, ROOT]

from vp_trust import config, video  # noqa: E402


def main() -> int:
    args = sys.argv[1:]
    out = args[args.index("--out") + 1] if "--out" in args else os.path.expanduser("~/Downloads/veriphysics-trust")
    os.makedirs(out, exist_ok=True)
    silent = "--silent" in args
    big = (3840, 2160) if "--4k" in args else (1920, 1080)
    res = config.RESULTS

    made = {}
    made["main"] = video.render(video.long_cut(res), os.path.join(out, "veriphysics_trust_1080p.mp4"),
                                size=big, fps=30, silent=silent)
    short = video.short_cut(res)
    made["short"] = video.render(short, os.path.join(out, "veriphysics_trust_short.mp4"), size=(1920, 1080),
                                 fps=30, silent=silent)
    made["vertical"] = video.render(short, os.path.join(out, "veriphysics_trust_9x16.mp4"), size=(1080, 1920),
                                    fps=30, silent=silent)
    made["square"] = video.render(short, os.path.join(out, "veriphysics_trust_1x1.mp4"), size=(1080, 1080),
                                  fps=30, silent=silent)
    made["thumbnail"] = video.thumbnail(res, os.path.join(out, "thumbnail.png"))
    gif = os.path.join(out, "veriphysics_trust.gif")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", made["short"], "-vf",
                    "fps=12,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse",
                    gif], check=True)
    made["gif"] = gif
    for k, v in made.items():
        print(f"{k:10s} {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
