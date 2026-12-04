# Plots how sorted the frames of one or more sorter runs are over time, as an SVG for the README.
#
# Each run needs to have been started with --no-overwriting-output, which makes the sorter write a
# "<output stem>_frames.csv" next to its frames. The frames are scored by build/judge, so that
# different sorters (CPU, CUDA) are all measured by the same program.
#
# Example:
#   python tools/plot_progress.py --input input_npy/elephant.npy --output media/progress.svg \
#       cpu=output_npy/cpu_frames.csv cuda=output_npy/cuda_frames.csv

import argparse
import csv
import math
import subprocess
from pathlib import Path

WIDTH, HEIGHT = 720, 420
LEFT, RIGHT, TOP, BOTTOM = 70, 110, 30, 55
CLASSES = ["s0", "s1", "s2", "s3"]


def judge(judge_path, kernel_radius, reference, npy_paths):
    result = subprocess.run(
        [judge_path, "--kernel-radius", str(kernel_radius), "--reference", str(reference), *map(str, npy_paths)],
        check=True,
        capture_output=True,
        text=True,
    )
    return [float(line.rsplit(",", 1)[1]) for line in result.stdout.splitlines()]


def time_to_target(points, target):
    """Returns the x at which the score first drops to target, linearly interpolated between frames, or None."""
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if y1 <= target < y0:
            return x0 + (x1 - x0) * (y0 - target) / (y0 - y1)
    return None


def nice_ceiling(value):
    magnitude = 10 ** (len(str(int(value))) - 1)
    for step in (1, 2, 2.5, 5, 10):
        if value <= step * magnitude:
            return step * magnitude
    return 10 * magnitude


def format_x(value, x_key):
    if x_key == "attempted_swaps":
        return f"{value / 1e9:g}B" if value >= 1e9 else f"{value / 1e6:g}M"
    return f"{value:g}"


def log_ticks(low, high):
    """Returns the 1, 2 and 5 steps of every power of ten between low and high, inclusive."""
    ticks = []
    magnitude = 10 ** math.floor(math.log10(low))
    while magnitude <= high:
        ticks += [step * magnitude for step in (1, 2, 5) if low <= step * magnitude <= high]
        magnitude *= 10
    return ticks


def render(series, x_key, y_max, target, hlines=(), log=False):
    data_x_max = max(x for points in series.values() for x, _ in points)
    plot_w, plot_h = WIDTH - LEFT - RIGHT, HEIGHT - TOP - BOTTOM

    if log:
        # Both axes are logarithmic, so that a sorter that drops quickly can be read, and the plot ends where the data ends
        positive_x = [x for points in series.values() for x, _ in points if x > 0]
        x_min = 10 ** math.floor(math.log10(min(positive_x)))
        x_max = data_x_max
        scores = [y for points in series.values() for _, y in points] + [value for _, value in hlines]
        y_min = 10 ** math.floor(math.log10(min(scores)))

        def px(x):
            return LEFT + (math.log10(max(x, x_min)) - math.log10(x_min)) / (math.log10(x_max) - math.log10(x_min)) * plot_w

        def py(y):
            return TOP + (1 - (math.log10(y) - math.log10(y_min)) / (math.log10(y_max) - math.log10(y_min))) * plot_h

        x_ticks = log_ticks(x_min, x_max)
        y_ticks = log_ticks(y_min, y_max)
    else:
        x_max = nice_ceiling(data_x_max)

        def px(x):
            return LEFT + x / x_max * plot_w

        def py(y):
            return TOP + (1 - y / y_max) * plot_h

        x_ticks = [x_max * i / 4 for i in range(5)]
        y_ticks = [y_max * i / 4 for i in range(5)]

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" role="img" aria-label="Sortedness score over time">',
        "<style>",
        ".bg{fill:#fff}text{fill:#1f2328;font:13px system-ui,sans-serif}",
        ".grid{stroke:#d0d7de;stroke-width:1}.target{stroke:#1f2328;stroke-width:1;stroke-dasharray:6 4}",
        ".line{fill:none;stroke-width:2.5;stroke-linejoin:round}",
        ".s0{stroke:#0969da}.s1{stroke:#d1580a}.s2{stroke:#1a7f37}.s3{stroke:#8250df}",
        ".l0{fill:#0969da}.l1{fill:#d1580a}.l2{fill:#1a7f37}.l3{fill:#8250df}",
        "@media(prefers-color-scheme:dark){",
        ".bg{fill:#0d1117}text{fill:#e6edf3}.grid{stroke:#30363d}.target{stroke:#e6edf3}",
        ".s0{stroke:#58a6ff}.s1{stroke:#ff9b52}.s2{stroke:#56d364}.s3{stroke:#bc8cff}",
        ".l0{fill:#58a6ff}.l1{fill:#ff9b52}.l2{fill:#56d364}.l3{fill:#bc8cff}",
        "}",
        "</style>",
        f'<rect class="bg" width="{WIDTH}" height="{HEIGHT}"/>',
    ]

    for y in y_ticks:
        out.append(f'<line class="grid" x1="{LEFT}" x2="{LEFT + plot_w}" y1="{py(y):.1f}" y2="{py(y):.1f}"/>')
        out.append(f'<text x="{LEFT - 8}" y="{py(y) + 4:.1f}" text-anchor="end">{y:g}</text>')
    for x in x_ticks:
        out.append(f'<text x="{px(x):.1f}" y="{TOP + plot_h + 20}" text-anchor="middle">{format_x(x, x_key)}</text>')

    x_label = ("seconds" if x_key == "seconds" else "attempted swaps") + (" (log scale)" if log else "")
    out.append(f'<text x="{LEFT + plot_w / 2}" y="{HEIGHT - 10}" text-anchor="middle">{x_label}</text>')
    out.append(f'<text transform="translate(16 {TOP + plot_h / 2}) rotate(-90)" text-anchor="middle">score (lower is better sorted)</text>')

    if target is not None:
        out.append(f'<line class="target" x1="{LEFT}" x2="{LEFT + plot_w}" y1="{py(target):.1f}" y2="{py(target):.1f}"/>')
        out.append(f'<text x="{LEFT + 6}" y="{py(target) - 6:.1f}">target {target:g}</text>')

    for label, value in hlines:
        out.append(f'<line class="target" x1="{LEFT}" x2="{LEFT + plot_w}" y1="{py(value):.1f}" y2="{py(value):.1f}"/>')
        out.append(f'<text x="{LEFT + plot_w - 6}" y="{py(value) - 6:.1f}" text-anchor="end">{label} ({value:.0f})</text>')

    # Lines that end close together would get labels on top of each other, so the lower labels are pushed down
    label_y, previous = {}, -math.inf
    for label, points in sorted(series.items(), key=lambda item: py(item[1][-1][1])):
        previous = label_y[label] = max(py(points[-1][1]) + 4, previous + 15)

    for cls, (label, points) in zip(CLASSES, series.items()):
        path = " ".join(f"{px(x):.1f},{py(y):.1f}" for x, y in points)
        out.append(f'<polyline class="line {cls}" points="{path}"/>')
        end_x = points[-1][0]
        out.append(f'<text class="l{cls[1:]}" x="{px(end_x) + 8:.1f}" y="{label_y[label]:.1f}" font-weight="600">{label}</text>')

    out.append("</svg>")
    return "\n".join(out) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", metavar="label=frames.csv", help="A label can end in @RADIUS to judge that run with its own kernel radius")
    parser.add_argument("--input", required=True, help="The unsorted .npy that all runs started from, scored as the starting point")
    parser.add_argument("--output", required=True, help="The SVG path to write")
    parser.add_argument("--kernel-radius", type=int, default=128, help="The judge's kernel radius, which is the same for all runs (default: 128)")
    parser.add_argument("--x", choices=["seconds", "attempted_swaps"], default="seconds")
    parser.add_argument("--target", type=float, help="Also report how long each run took to get a score below this (frames are interpolated)")
    parser.add_argument("--hline", action="append", default=[], metavar="label=value", help="Draw a dashed horizontal line, for example an asymptote; can be repeated")
    parser.add_argument("--log", action="store_true", help="Use logarithmic axes, and draw the unsorted score as a dashed line instead of the first point")
    parser.add_argument("--judge", default="build/judge")
    args = parser.parse_args()

    # The unsorted score hardly depends on the radius, so the first run's radius is used for it
    first_label = args.runs[0].split("=", 1)[0]
    first_radius = int(first_label.rsplit("@", 1)[1]) if "@" in first_label else args.kernel_radius
    input_score = judge(args.judge, first_radius, args.input, [args.input])[0]

    series = {}
    for run in args.runs:
        label, csv_path = run.split("=", 1)
        radius = args.kernel_radius
        if "@" in label:
            label, radius = label.rsplit("@", 1)
            radius = int(radius)
        with open(csv_path, newline="") as f:
            frames = list(csv.DictReader(f))
        scores = judge(args.judge, radius, args.input, [frame["npy_path"] for frame in frames])
        series[label] = [(0.0, input_score)] + [(float(frame[args.x]), score) for frame, score in zip(frames, scores)]

        print(f"{label}: {input_score:.1f} -> {scores[-1]:.1f} after {frames[-1][args.x]} {args.x}")
        for percent in (10, 5, 1):
            # None only if no frame is that close, which can't happen since the last frame is the final score
            reached = time_to_target(series[label], scores[-1] * (1 + percent / 100))
            print(f"{label}: within {percent}% of its final score after {reached:.1f} {args.x}")
        if args.target is not None:
            reached = time_to_target(series[label], args.target)
            if reached is None:
                print(f"{label}: never got below {args.target:g}")
            else:
                print(f"{label}: got below {args.target:g} after {reached:.1f} {args.x}")

    if args.log:
        # The unsorted score is a dashed line instead, since 0 can't be on a log axis
        series = {label: points[1:] for label, points in series.items()}
    hlines = [(h.split("=", 1)[0], float(h.split("=", 1)[1])) for h in args.hline]
    if args.log:
        hlines.insert(0, ("unsorted", input_score))
    svg = render(series, args.x, nice_ceiling(input_score), args.target, hlines, args.log)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(svg)


if __name__ == "__main__":
    main()
