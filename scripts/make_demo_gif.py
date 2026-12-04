# Copyright 2026 PT Rotopower
# SPDX-License-Identifier: Apache-2.0
"""Turn a screen recording of AutoFork into the README demo GIF.

Not a test: it shells out to ffmpeg and what it produces is a file the
engineer looks at.

    ./.venv/Scripts/python.exe scripts/make_demo_gif.py raw.mp4 --start 0:03 --end 1:40

Trim, speed-up and palette encoding happen in one ffmpeg pass. The generated
palette is the point: a GIF written without one falls back to a fixed
216-colour web palette, which is both uglier and larger on a screen recording
of a themed Qt app.

The other README path — dragging an .mp4 into a github.com comment box and
pasting the user-attachments URL it hands back — needs no conversion and no
script.

Recording notes:

- Record with ScreenToGif or OBS, never Xbox Game Bar. Game Bar captures the
  focused window, and the workflow crosses several top-level windows (the
  Training Studio, search results, the 3D rig).
- Launch with `poetry run autofork`, not the frozen exe: the exe's first start
  takes minutes while matplotlib builds its font cache.
- Set the Seed field before pressing Generate. The run is then reproducible
  (NFR-2), so a retake shows the same numbers as the take it replaces.
- Cut the training wait with --start/--end rather than raising --speed; past
  about 2x the cursor stops reading as a cursor.
"""
from __future__ import annotations

import argparse
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

DEFAULT_OUTPUT = Path("docs/assets/demo.gif")

# Smooth enough to follow the cursor, small enough that a ~60 s clip lands
# under SIZE_WARN_MB. Both are the first knobs to turn if it does not.
DEFAULT_FPS = 12
DEFAULT_WIDTH = 1000
DEFAULT_COLORS = 128
DEFAULT_SPEED = 2.0

SIZE_WARN_MB = 10.0


def parse_time(value: str) -> float:
    """Seconds from `SS`, `MM:SS` or `HH:MM:SS`; fractions allowed."""
    parts = value.split(":")
    if len(parts) > 3:
        raise argparse.ArgumentTypeError(f"not a timecode: {value!r}")
    seconds = 0.0
    for part in parts:
        try:
            seconds = seconds * 60 + float(part)
        except ValueError:
            raise argparse.ArgumentTypeError(f"not a timecode: {value!r}") from None
    if seconds < 0:
        raise argparse.ArgumentTypeError(f"negative time: {value!r}")
    return seconds


def video_filter(speed: float, fps: int, width: int, colors: int) -> str:
    steps = []
    if speed != 1.0:
        steps.append(f"setpts=PTS/{speed}")
    steps.append(f"fps={fps}")
    steps.append(f"scale={width}:-1:flags=lanczos")
    return (
        ",".join(steps) + ",split[a][b];"
        f"[a]palettegen=max_colors={colors}[p];"
        "[b][p]paletteuse=dither=bayer:bayer_scale=3"
    )


def ffmpeg_command(args) -> list[str]:
    command = ["ffmpeg", "-hide_banner", "-y"]
    # -ss and -t go before -i so ffmpeg seeks the input rather than decoding
    # and discarding; -t (a duration) rather than -to (a timestamp) because
    # -ss + -to as input options has changed meaning across ffmpeg versions.
    if args.start:
        command += ["-ss", f"{args.start:.3f}"]
    if args.end is not None:
        command += ["-t", f"{args.end - args.start:.3f}"]
    command += ["-i", str(args.input)]
    command += ["-vf", video_filter(args.speed, args.fps, args.width, args.colors)]
    command += ["-loop", "0", str(args.output)]
    return command


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("input", type=Path, help="the screen recording (mp4, mkv, ...)")
    parser.add_argument(
        "-o", "--output", type=Path, default=DEFAULT_OUTPUT,
        help=f"GIF to write (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--start", type=parse_time, default=0.0,
        help="trim everything before this timecode (default: 0)",
    )
    parser.add_argument(
        "--end", type=parse_time, default=None,
        help="trim everything after this timecode (default: end of file)",
    )
    parser.add_argument(
        "--speed", type=float, default=DEFAULT_SPEED,
        help=f"playback multiplier (default: {DEFAULT_SPEED})",
    )
    parser.add_argument("--fps", type=int, default=DEFAULT_FPS)
    parser.add_argument("--width", type=int, default=DEFAULT_WIDTH,
                        help="output width in pixels; height follows the aspect")
    parser.add_argument("--colors", type=int, default=DEFAULT_COLORS,
                        help="palette size, 2..256")
    return parser


def main() -> None:
    args = build_parser().parse_args()

    if shutil.which("ffmpeg") is None:
        sys.exit("ffmpeg is not on PATH — install it, or add its bin/ to PATH.")
    if not args.input.is_file():
        sys.exit(f"no such recording: {args.input}")
    if args.end is not None and args.end <= args.start:
        sys.exit(f"--end ({args.end:g}s) must be after --start ({args.start:g}s)")
    if args.speed <= 0:
        sys.exit("--speed must be positive")

    args.output.parent.mkdir(parents=True, exist_ok=True)

    command = ffmpeg_command(args)
    # flush: ffmpeg writes its own progress to stderr unbuffered, so without
    # this the command lands after the output it produced.
    print(shlex.join(command), flush=True)
    result = subprocess.run(command)
    if result.returncode != 0:
        sys.exit(result.returncode)

    # ASCII only past here: the Windows console is not UTF-8 by default and
    # mangles anything else.
    size_mb = args.output.stat().st_size / 1e6
    print(f"\n{args.output} - {size_mb:.1f} MB")
    if size_mb > SIZE_WARN_MB:
        print(
            f"That is over {SIZE_WARN_MB:g} MB and will be slow to load on the "
            f"README, and it is in git history for good once committed. "
            f"Re-run with --fps 10 --width 900, or trim harder."
        )


if __name__ == "__main__":
    main()
