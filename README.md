<h1 align="center">Pixel Sorter</h1>

<p align="center">
	Sorts the pixels of an image by color, without losing a single one.
</p>

<p align="center">
	<a href="https://github.com/MyNameIsTrez/pixel-sorter/actions/workflows/ci.yml"><img src="https://github.com/MyNameIsTrez/pixel-sorter/actions/workflows/ci.yml/badge.svg" alt="CI status"></a>
</p>

The sorter repeatedly picks two random pixels anywhere in the image, and swaps them if that puts both next to more similar colors. Pixels are only ever moved, so the output holds exactly the same colors as the input.

The goal of the project is to find the fastest way to sort an image as well as possible, both for huge images and for small ones such as camera frames.

## Quick start

You need a C++17 compiler, CMake, zlib and libpng. CUDA (for the GPU sorter) and OpenCV (for the camera demo) are optional.

```bash
cmake -S . -B build && cmake --build build --parallel 4
build/pixel-convert input/elephant.png elephant.npy
build/pixel-sorter elephant.npy sorted.npy --kernel-radius 5
build/pixel-convert sorted.npy sorted.png
```

The sorter runs until you press Ctrl+C, saving its result periodically and on exit. `build/pixel-sorter-cuda` takes the same arguments and sorts on an NVIDIA GPU, which is far faster.

Both sorters take `--lightness-weight`, `--mirror-borders`, `--passes` and annealing (`--anneal-temperature` with `--anneal-half-life`); see `--help`.

The option that matters most is `--kernel-radius`: how far away the neighbors that a pixel is compared against can be. It should be much smaller than the image, and the default of 128 is meant for images thousands of pixels wide. `--help` lists the other options.

## How sorted is it?

`build/judge` scores a `.npy` file with the mean squared Oklab difference (with lightness running from 0 to 100) between each pixel and the average of its square neighborhood. **Lower is better sorted.**

```bash
build/judge --kernel-radius 5 --reference elephant.npy sorted.npy
```

`--reference` makes it fail unless the output has exactly the pixels of the input. Any strategy that passes this check is allowed. Scores are only comparable between runs on the same input with the same radius.

## The blur score

The square neighborhood isn't the only way to say "sorted". `build/pixel-sorter-cuda --cuda-blur` instead lowers a score made of Gaussian blurs, which rewards images that look smooth from slightly further away and doesn't care about broad gradients. `build/judge --blur` measures it, and `--kernel-radius` plays no part. It needs an image of at least 64x64.

```bash
build/pixel-convert --colors 512 512 c512.npy
build/pixel-sorter-cuda c512.npy sorted.npy --cuda-blur
build/judge --blur --reference c512.npy sorted.npy
```

For images of millions of pixels that you let run until they stop improving, also pass `--cuda-blur-fraction 0.3`: it starts slower, but ends lower.

## A wallpaper

`tools/layout.py` renders an image of 4,096,000 colors, evenly spread over all 16.7 million, at 2560x1600. It needs the GPU sorter.

```bash
python tools/layout.py render MAP.npy wallpaper
```

The result is `wallpaper/final.png`. It is made in these steps:

1. The map, a 96x96 color plan, decides roughly where each color starts. Every color is still placed exactly once.
2. The GPU sorter sorts with a wide, nearly Gaussian neighborhood (`--cuda-passes 3`) that is mirrored at the edges (`--cuda-mirror-borders`), first at radius 256 and then 192.
3. A grain pass (`tools/dither_prototype.py`) makes short swaps that even out the fine grain. Its loop runs on the GPU in `build/pixel-grain`, or on the CPU if that is not built.
4. The judge checks that the pixels are still the ones that went in.

The map is what decides the composition, since the sorter hardly moves large areas afterwards. A map can be made from any sorted or hand-drawn picture with `layout.py board`, and changed with `layout.py move` (swap board squares) or `layout.py combine` (take a region from another map). RESEARCH.md records which layouts looked better.

## Performance

<p align="center"><img src="media/progress.svg" alt="Judge score over time for the CPU sorter, the greedy CUDA sorter and the annealed CUDA sorter" width="640"></p>

A shuffled 512x512 image of 262,144 different colors, sorted for 60 s with kernel radius 16, one run each. Both axes are logarithmic.

| Sorter | Score after 60 s |
| --- | --- |
| CPU, 1 thread | 4.8 |
| CUDA, greedy | 3.2 |
| CUDA, simulated annealing | **2.4** |

- More CPU threads don't help at this size: `--threads 8` also ends at 4.8, since the CPU sorter soon switches to a mode that runs on one thread. At 4096x4096 it makes early sorting 1.5 to 2 times faster.
- The greedy CUDA sorter passes the CPU's final score within 2 s.
- Simulated annealing also accepts some swaps that make things worse, less and less often as time passes. It trails the greedy sorter at first and overtakes it after about 16 s.
- The annealing schedule is counted in attempted swaps, so it has to be matched to how long you plan to run.

Measured on an NVIDIA GeForce RTX 4060 Laptop GPU (8 GB) and an AMD Ryzen AI 9 HX 370, with the laptop on power saver. To reproduce it:

```bash
pip install -r tools/requirements.txt
build/pixel-convert --colors 512 512 c512.npy

bench="--input c512.npy --kernel-radius 16 --seconds 60 --save-seconds 1 --log"
python tools/bench.py cpu $bench
python tools/bench.py greedy $bench --bin build/pixel-sorter-cuda
python tools/bench.py annealed $bench --bin build/pixel-sorter-cuda -- --cuda-anneal-temperature 3000000 --cuda-anneal-half-life 6000000000

python tools/plot_progress.py --input c512.npy --kernel-radius 16 --log --output media/progress.svg \
	"CPU, 1 thread=build/bench/cpu/run_frames.csv" \
	"CUDA greedy=build/bench/greedy/run_frames.csv" \
	"CUDA annealed=build/bench/annealed/run_frames.csv"
```

Experiments, measurements and negative results are written up in [RESEARCH.md](RESEARCH.md).

## Live camera demo

```bash
build/pixel-sorter-demo --fps 30
```

Sorts your camera image live, next to the original, with the score and FPS on top. Every frame gets 1000 / FPS milliseconds, so a faster sorter produces a more sorted image. What is on screen is two frames behind the camera picture it was made from: while one frame is sorted, the next is prepared and the previous one is shown. That leaves the sorter nearly all of the time. `--blur` sorts for the blur score on the GPU (the score on screen then refreshes every 30th frame, and a camera-sized image looks grainier than with the default in the same time), `--cpu` uses the CPU sorter, `--width`, `--height` and `--kernel-radius` change the image size and the sorting, and `--frames N` quits after N frames and prints the averages.

## Color spaces

The same 1024x1024 image of random RGB colors, sorted for 60 s with kernel radius 32 while comparing colors in three color spaces. Each result contains exactly the pixels of [the input](media/noise.png). Made with `tools/colorspace.py`.

| RGB | CIELAB | Oklab |
| --- | --- | --- |
| ![Sorted by RGB distance](media/sorted_rgb.png) | ![Sorted by CIELAB distance](media/sorted_cielab.png) | ![Sorted by Oklab distance](media/sorted_oklab.png) |

The sorters and the judge use Oklab.

## Tools

| Program | What it does |
| --- | --- |
| `build/pixel-sorter`, `build/pixel-sorter-cuda` | The CPU and GPU sorters. The CPU one takes `--threads N` (4 to 8 is about as fast as it gets). |
| `build/judge` | Scores how sorted `.npy` files are. |
| `build/pixel-convert` | Converts images to the `.npy` (Oklab, stored losslessly as integers) that the sorters read, and back; the file extensions pick the direction. `--colors W H out.npy` makes a shuffled image of evenly spread colors, `--all-colors out.npy` one of all 16.7 million, and `--self-test` checks the round trip. |
| `tools/bench.py`, `tools/plot_progress.py` | Run a sorter and plot its score over time. |
| `tools/experiment.py`, `tools/results_table.py` | Run one configuration, record it in `results/runs.jsonl`, and tabulate the records. |
| `tools/cheat_sort.py` | Baselines that skip the stochastic search, such as sorting by hex code or along a Hilbert curve. The judge accepts them and scores them far worse. |
| `tools/layout.py` | Makes, edits and renders wallpaper layout maps. |
| `tools/ascii_map.py` | Prints an image as a coarse grid of colored letters with chess-like coordinates. |
| `tools/grouping.py` | Measures how much each color is split into separate patches. |
| `tools/pair_test.py`, `tools/compare_test.py`, `tools/vision_test.py` | Write web pages for comparing images blind and testing which edges can be seen. |
| `tools/verify.py` | Checks that two PNGs contain exactly the same colors. |
| `tools/pgo.sh` | Rebuilds with profile-guided optimization. |

To make a video of a run, pass `-n` to keep every saved frame, convert the frames with `build/pixel-convert`, and combine them:

```bash
ffmpeg -framerate 1 -i frame_%04d.png -crf 0 -sws_flags neighbor -r 30 sorting.webm
```
