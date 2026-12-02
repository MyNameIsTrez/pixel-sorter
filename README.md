# Pixel Sorter

Sorts the pixels of an image by color. All of the original pixels are kept; they are only swapped around.

<p>
	<img src="media/palette_input.png" alt="This input palette isn't very sorted by color.">
	<img src="media/palette_output.png" alt="This output palette is pretty much optimally sorted by color.">
</p>

Here's the palette pasted 4 times into the shape of a heart, and then sorted:

https://github.com/MyNameIsTrez/pixel-sorter/assets/32989873/3a71be22-17b2-4e5f-8d89-183eb4c8907f

Sorting an image blurs it, but unlike normal blurring, no pixels are lost. Here the left half is untouched and the right half is sorted:

<p><img src="media/blurry_elephant.png" alt="Half is the input toy elephant and the other half is the blurry output toy elephant."></p>

## How it works

The program repeatedly attempts to swap two random pixels, and only does so if that places both next to pixels with more similar colors. A pixel's neighbors are all pixels within a kernel radius, and their average color is calculated using a horizontal and a vertical sliding-window pass.

Colors are compared in CIELAB rather than RGB, since equal CIELAB differences look equally different to the human eye. Here is the heart again, compared in RGB; notice the green splotches that look out of place:

https://github.com/MyNameIsTrez/pixel-sorter/assets/32989873/e36952c7-fbaf-4745-ad10-cd145d844d64

## Usage

You need a C++17 compiler, `make`, zlib, and Python with `pip install -r requirements.txt` for the conversion scripts.

```bash
make
python rgb2lab.py input/heart.png input_npy/heart.npy
build/pixel-sorter input_npy/heart.npy output_npy/heart.npy --kernel-radius 5
python lab2rgb.py output_npy/heart.npy output/heart.png
```

The sorter runs until you press Ctrl+C, saving the result periodically and on exit, so you can run `lab2rgb.py` in another terminal to watch its progress. Run `build/pixel-sorter --help` to see all options, such as `-n` to keep every saved frame.

The kernel radius should be much smaller than the image: the default of 100 sorts nothing on a tiny image like the heart (39x39).

## Programs

| Program | What it does |
| --- | --- |
| `rgb2lab.py`, `lab2rgb.py` | Convert an image to the `.npy` the sorter reads, and back. This is lossless. |
| `verify.py in.png out.png` | Checks that two images contain exactly the same colors, the same number of times. |
| `shuffle.py in.png out.png` | Shuffles the opaque pixels of an image, which makes a good sorter input. |
| `fill_mask.py in.png mask.png out.png` | Fills the white pixels of a black-and-white mask with the opaque pixels of an image. |
| `tools/generate_input.py` | Generates big inputs: `palette 3440 1440` tiles `input/palette.png`, and `all-colors` writes every RGB color once. |
| `tools/lab_uint.py` | Proves that the unsigned integer encoding of CIELAB loses no information. |
| `build/judge` | Scores `.npy` files: the mean squared CIELAB difference between each pixel and the average of its surroundings. Lower is better sorted. |

## Benchmarking

`make bench` runs the sorter for `BENCH_SECONDS` (default 60), judges every saved frame, and plots score against time in `build/bench/<BENCH_NAME>/progress.svg`:

```bash
make bench BENCH_INPUT=input_npy/3440x1440_palette.npy BENCH_TARGET=500
```

`BENCH_TARGET` also prints how long the sorter took to get below that score. `tools/plot_progress.py` can put several runs in one graph.

## Videos

Run the sorter with `-n`, convert the frames with `lab2rgb.py`, and then run:

```bash
ffmpeg -framerate 1 -i output/elephant_%04d.png -crf 0 -s 1024x662 -sws_flags neighbor -r 30 output/output.webm
```

## Profiling

`make pgo` rebuilds the sorter using a profile recorded from a short run, and `perf top -a` shows which instructions take the most time.
