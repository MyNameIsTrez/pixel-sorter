<h1 align="center">Pixel Sorter</h1>

<p align="center">
	Sorts the pixels of an image by color, without losing a single one.
</p>

<p align="center">
	<a href="https://github.com/MyNameIsTrez/pixel-sorter/actions/workflows/ci.yml"><img src="https://github.com/MyNameIsTrez/pixel-sorter/actions/workflows/ci.yml/badge.svg" alt="CI status"></a>
</p>

- **Lossless:** pixels are only swapped, so the output has exactly the same colors as the input. `tools/verify.py` checks this.
- **Perceptual:** colors are compared in CIELAB, where equal differences look equally different to the human eye.
- **Fast:** a C++ sorter that updates neighbor averages with sliding-window passes the compiler can vectorize.
- **Measurable:** `build/judge` scores how sorted an image is, and `tools/bench.py` plots that score over time.

## Quick start

You need a C++17 compiler, CMake, zlib and libpng, optionally OpenCV (for the demo) and CUDA, and Python with `pip install -r tools/requirements.txt` for the other scripts.

```bash
cmake -S . -B build && cmake --build build --parallel 4
build/pixel-convert input/heart.png input_npy/heart.npy
build/pixel-sorter input_npy/heart.npy output_npy/heart.npy --kernel-radius 5
build/pixel-convert output_npy/heart.npy output/heart.png
```

The sorter runs until you press Ctrl+C. It saves the result periodically and on exit, so you can run `build/pixel-convert` on it in another terminal to watch its progress.

`build/pixel-sorter-cuda` takes the same arguments and sorts on an NVIDIA GPU, which is far faster. It is only built when CUDA is installed.

Run `build/pixel-sorter --help` for all options. `--cheat-tile-size N` (CUDA only) restricts swaps to N x N tiles, as an experiment: on shuffled 2560x1600 noise with the same budget, tiles of 32 score 1702, tiles of 256 score 599, and swapping across the whole image scores 59 (lower is better). The one that matters most is `--kernel-radius`, which is how far away the neighbors that a pixel is compared against can be. A larger radius sorts better but is quadratically slower, and it should be much smaller than the image: the default of 128 sorts nothing on a tiny image like the 39x39 heart.

## How it works

The sorter repeatedly picks two random pixels and swaps them if that puts both next to pixels with more similar colors. A pixel's neighbors are all pixels within the kernel radius, and their average color comes from a horizontal and a vertical sliding-window pass over the image.

`build/pixel-convert` converts an image to CIELAB, stored losslessly as unsigned integers in a `.npy` file, and converts the sorted result back (the direction follows the file extensions).

## Reference

| Program | What it does |
| --- | --- |
| `build/pixel-convert in.png out.npy` | Converts an image to the `.npy` the sorter reads, and `build/pixel-convert in.npy out.png` converts a sorter result back to an image. It needs libpng. `--self-test` checks that all 2^24 RGB colors survive the round trip. |
| `tools/verify.py in.png out.png` | Checks that two images contain exactly the same colors, the same number of times. |
| `tools/generate_input.py` | Generates big inputs: `palette 3440 1440` tiles `input/palette.png`, and `all-colors` writes every RGB color once. |
| `tools/shuffle_npy.py SEED in.npy out.npy` | Shuffles the opaque pixels of a `.npy` with a seed, which makes a good, reproducible input. |
| `tools/lab_uint.py` | Proves that the unsigned integer encoding of CIELAB loses no information. |
| `tools/cheat_sort.py` | Sorts with hacks like global hex order, a Hilbert curve layout or independent tiles. The judge accepts them (the pixels are only moved) but scores them far worse than the real sorters, which proves it can't be fooled. |
| `build/pixel-sorter-demo` | The live camera demo above. |
| `build/judge` | Scores `.npy` files with the mean squared CIELAB difference between each pixel and the average of its surroundings. Lower is better sorted. With `--reference in.npy` it also fails unless the pixels are exactly the same as in the input, the same number of times. |

### Live camera demo

`build/pixel-sorter-demo` is built when OpenCV is installed. It sorts your camera image live, next to the original, with the score and FPS on top:

```bash
build/pixel-sorter-demo --fps 30
```

`--fps` sets the time budget of every frame (1000 / FPS milliseconds), so the faster the sorter, the more sorted the image gets within it: on an RTX 4060 at 30 FPS the CUDA sorter reaches an average score of about 13 on the default 320x180 image, against about 51 on the CPU (`--cpu`). `--width`, `--height` and `--kernel-radius` change the image size and the sorting, and `--frames N` quits after N frames and prints the averages.

### Benchmarking

<p align="center"><img src="media/progress.svg" alt="Judge score over time for the CPU and CUDA sorters" width="640"></p>

On a 4096x4096 palette with kernel radius 128 (GPU: NVIDIA GeForce RTX 4060 Laptop, 8 GB; CPU: AMD Ryzen AI 9 HX 370, 12 cores and 24 threads, of which the C++ sorter uses one; the laptop was on power saver), both axes are logarithmic and every frame is scored at radius 128. The C++ sorter ends at 55 after ten minutes, a score the greedy CUDA sorter passes after 22 seconds. The greedy CUDA sorter ends at 37. "CUDA best" sorts with kernel radius 512 for 30 seconds, then 256 for 60 seconds, then 128 for the rest with simulated annealing (`--cuda-anneal-temperature 3000000 --cuda-anneal-half-life 35000000000`), and ends at 23.9, the best score known so far. Its jump at 90 seconds is the annealing heating the image up again before it cools; the schedule is counted in attempted swaps, so it has to be matched to how long you plan to run. The dashed lines are the unsorted score (1834) and a target of 26, which only the third run reaches, after 6.5 minutes.

`tools/bench.py` runs a sorter for a number of seconds (default 60), judges every saved frame, and plots score against time in `build/bench/<name>/progress.svg`:

```bash
python tools/bench.py cpu --input input_npy/3440x1440_palette.npy --target 500
python tools/bench.py cuda --bin build/pixel-sorter-cuda --seconds 120 --log
```

Everything after `--` is passed to the sorter. `--target` also prints how long the sorter took to get below that score, and `--log` uses logarithmic axes. `tools/plot_progress.py` can put several runs in one graph. The inputs come from `tools/generate_input.py` (for example `python tools/generate_input.py palette 1080 2340`) and `build/pixel-convert`.

### Profiling

`tools/pgo.sh` rebuilds the sorter using a profile recorded from a short run, and `perf top -a` shows which instructions take the most time.

### Making a video

Run the sorter with `-n` to keep every saved frame, convert the frames with `build/pixel-convert`, and then run:

```bash
ffmpeg -framerate 1 -i output/elephant_%04d.png -crf 0 -s 1024x662 -sws_flags neighbor -r 30 output/output.webm
```

## Kernel radius

The CUDA sorter on a 4096x4096 image with kernel radius 8, 64 and 512, each judged with its own radius, so the three scores are not comparable with each other.

![Score over time for radius 8, 64 and 512](media/radius.svg)

Radius 512 levels off within about 100 s, while radius 8 and 64 are still improving after 600 s. Judged at radius 8 or 64, the image sorted with radius 512 is nevertheless the best of the three, because it forms one global layout instead of many patches. Details are in `RESEARCH.md`.

## Color spaces

The same 1024x1024 image of random RGB colors, sorted for 60 s with kernel radius 32 while comparing colors in three color spaces. Each result contains exactly the pixels of [the input](media/noise.png). Made with `tools/colorspace.py`.

| RGB | CIELAB | Oklab |
| --- | --- | --- |
| ![Sorted by RGB distance](media/sorted_rgb.png) | ![Sorted by CIELAB distance](media/sorted_cielab.png) | ![Sorted by Oklab distance](media/sorted_oklab.png) |
