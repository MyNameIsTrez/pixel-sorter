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
- **Measurable:** `build/judge` scores how sorted an image is, and `make bench` plots that score over time.

## Quick start

You need a C++17 compiler, CMake, `make`, zlib, and optionally libpng (for `pixel-convert`), OpenCV (for the demo) and CUDA. Python with `pip install -r tools/requirements.txt` runs the other scripts.

```bash
make
python tools/rgb2lab.py input/heart.png input_npy/heart.npy
build/pixel-sorter input_npy/heart.npy output_npy/heart.npy --kernel-radius 5
python tools/lab2rgb.py output_npy/heart.npy output/heart.png
```

The sorter runs until you press Ctrl+C. It saves the result periodically and on exit, so you can run `tools/lab2rgb.py` in another terminal to watch its progress.

`build/pixel-sorter-cuda` takes the same arguments and sorts on an NVIDIA GPU, which is far faster. It is only built when CUDA is installed.

Run `build/pixel-sorter --help` for all options. `--cheat-tile-size N` (CUDA only) restricts swaps to N x N tiles, as an experiment: on shuffled 2560x1600 noise with the same budget, tiles of 32 score 1702, tiles of 256 score 599, and swapping across the whole image scores 59 (lower is better). The one that matters most is `--kernel-radius`, which is how far away the neighbors that a pixel is compared against can be. A larger radius sorts better but is quadratically slower, and it should be much smaller than the image: the default of 100 sorts nothing on a tiny image like the 39x39 heart.

## How it works

The sorter repeatedly picks two random pixels and swaps them if that puts both next to pixels with more similar colors. A pixel's neighbors are all pixels within the kernel radius, and their average color comes from a horizontal and a vertical sliding-window pass over the image.

`tools/rgb2lab.py` converts an image to CIELAB, stored losslessly as unsigned integers in a `.npy` file, and `tools/lab2rgb.py` converts the sorted result back.

## Reference

| Program | What it does |
| --- | --- |
| `build/pixel-convert in.png out.npy` | The same as `tools/rgb2lab.py` and `tools/lab2rgb.py` (in either direction, by file extension), about 5 times faster, and it needs libpng. `--self-test` checks that all 2^24 RGB colors survive the round trip. |
| `tools/rgb2lab.py in.png out.npy` | Converts an image to the `.npy` the sorter reads. |
| `tools/lab2rgb.py in.npy out.png` | Converts a sorter result back to an image. |
| `tools/verify.py in.png out.png` | Checks that two images contain exactly the same colors, the same number of times. |
| `tools/generate_input.py` | Generates big inputs: `palette 3440 1440` tiles `input/palette.png`, and `all-colors` writes every RGB color once. |
| `tools/shuffle_npy.py SEED in.npy out.npy` | Shuffles the opaque pixels of a `.npy` with a seed, which makes a good, reproducible input. |
| `tools/lab_uint.py` | Proves that the unsigned integer encoding of CIELAB loses no information. |
| `tools/cheat_sort.py` | Sorts with hacks like global hex order, a Hilbert curve layout or independent tiles. The judge accepts them (the pixels are only moved) but scores them far worse than the real sorters, which proves it can't be fooled. |
| `build/pixel-sorter-demo` | The live camera demo above. |
| `build/judge` | Scores `.npy` files with the mean squared CIELAB difference between each pixel and the average of its surroundings. Lower is better sorted. With `--reference in.npy` it also fails unless the pixels are exactly the same as in the input, the same number of times. |

### Live camera demo

`make demo` builds `build/pixel-sorter-demo` when OpenCV is installed. It sorts your camera image live, next to the original, with the score and FPS on top:

```bash
make demo && build/pixel-sorter-demo --fps 30
```

`--fps` sets the time budget of every frame (1000 / FPS milliseconds), so the faster the sorter, the more sorted the image gets within it: on an RTX 4060 at 30 FPS the CUDA sorter reaches an average score of about 13 on the default 320x180 image, against about 51 on the CPU (`--cpu`). `--width`, `--height` and `--kernel-radius` change the image size and the sorting, and `--frames N` quits after N frames and prints the averages.

### Benchmarking

<p align="center"><img src="media/progress.svg" alt="Judge score over time for the CPU and CUDA sorters" width="640"></p>

On a 1080x2340 palette with kernel radius 100 (RTX 4060 Laptop and a CPU thread), the CUDA sorter gets below a score of 300 after 1.8 seconds, which the CPU sorter needs 20 seconds for, and it ends at 57 instead of 100 after two minutes.

`make bench` runs the sorter for `BENCH_SECONDS` (default 60), judges every saved frame, and plots score against time in `build/bench/<BENCH_NAME>/progress.svg`:

```bash
make bench BENCH_INPUT=input_npy/3440x1440_palette.npy BENCH_TARGET=500
```

Set `BENCH_BIN=build/pixel-sorter-cuda BENCH_NAME=cuda` to benchmark the GPU backend. `BENCH_ARGS` passes extra flags to the sorter. `BENCH_TARGET` also prints how long the sorter took to get below that score. `tools/plot_progress.py` can put several runs in one graph.

### Profiling

`make pgo` rebuilds the sorter using a profile recorded from a short run, and `perf top -a` shows which instructions take the most time.

### Making a video

Run the sorter with `-n` to keep every saved frame, convert the frames with `tools/lab2rgb.py`, and then run:

```bash
ffmpeg -framerate 1 -i output/elephant_%04d.png -crf 0 -s 1024x662 -sws_flags neighbor -r 30 output/output.webm
```
