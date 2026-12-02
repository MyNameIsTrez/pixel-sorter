# Pixel Sorter

Sorts the pixels of an image based on their color.

Before vs after:

<p>
	<img src="media/palette_input.png" alt="This input palette isn't very sorted by color.">
	<img src="media/palette_output.png" alt="This output palette is pretty much optimally sorted by color.">
</p>

Here's the `before` palette pasted 4 times into the shape of a heart, and then sorted:

https://github.com/MyNameIsTrez/pixel-sorter/assets/32989873/3a71be22-17b2-4e5f-8d89-183eb4c8907f

Here's the `before` palette pasted 64 times and sorted:

<img src="media/palette_output_large.png" alt="This large output palette is color sorted.">

Sorting an image blurs it, but the difference with normal blurring is that all of the original pixels are still there; the pixels have just been swapped around. In the below image the left half is untouched, and the right half is the blurry result after sorting:

<p><img src="media/blurry_elephant.png" alt="Half is the input toy elephant and the other half is the blurry output toy elephant."></p>

## How it works

The program repeatedly attempts to swap two random pixels, only performing the swap if that'd place them next to pixels with more similar colors.

Before sorting, `rgb2lab.py` is used to convert the pixels of the input image from RGB to CIELAB colors. CIELAB colors were designed based on empirical studies of how the human eye perceives color, and it allows us to do significantly more accurate color comparisons than can be done with RGB.

The [Color difference](https://en.wikipedia.org/wiki/Color_difference) article on Wikipedia describes how uniform color spaces like CIELAB allow getting an accurate color difference score with the formula `(R1 - R2)^2 + (G1 - G2)^2 + (B1 - B2)^2`, where `R1` is the red value of the 1st pixel:

> Uniform color space: a color space in which equivalent numerical differences represent equivalent visual differences, regardless of location within the color space.

So in order to judge whether swapping two pixels puts them closer to more similar colors, my C++ implementation uses an optimized 2D kernel scan across the neighboring pixels in a radius. It is split into a horizontal and vertical pass, and the loops have been unrolled, which make the compiler able to autovectorize the loops.

`lab2rgb.py` is used at the end of the program to convert the sorted CIELAB pixels back to RGB pixels. This is a completely lossless process.

To show that RGB doesn't reflect how the human eye perceives color, here's the same heart video from before, but with color comparisons done in RGB. Notice the green splotches that look out of place:

https://github.com/MyNameIsTrez/pixel-sorter/assets/32989873/e36952c7-fbaf-4745-ad10-cd145d844d64

## Installation

1. Clone this repository and `cd` into it
2. Install the requirements by running `pip install -r requirements.txt`
3. See all the options by running `python sort.py --help`

If installing the requirements fails, your Python version is probably too old or too new. Python 3.11 is known to work, and [pyenv](https://github.com/pyenv/pyenv) can install it alongside your current version.

## Usage

1. Generate `heart_rgb2lab.npy` by running `python rgb2lab.py input/heart.png input_npy/heart_rgb2lab.npy`
2. Start sorting by running `python sort.py input_npy/heart_rgb2lab.npy output_npy/heart_rgb2lab.npy`

The program will ask you which platform you want to use, and you can run `python tools/opencl_info.py` and `clinfo` to get a list of your available options.

If the program prints `pyopencl._cl.LogicError: clGetPlatformIDs failed: PLATFORM_NOT_FOUND_KHR`, it means you need to install OpenCL, which can be done with `sudo apt install pocl-opencl-icd`.

You can run `export PYOPENCL_CTX=0` to pick the 1st available driver ([source](https://mirgecom.readthedocs.io/en/latest/running/device-selection.html#opencl-device-selection)).

To track the sorting progress, you can open another terminal and run `python lab2rgb.py output_npy/heart_rgb2lab.npy output/heart_lab2rgb.png`, which outputs `output/heart_lab2rgb.png`.

Once you're satisfied with the result, you can stop the sorting by pressing Ctrl+C.

## Other included programs

### GPU code

I did not finish my PyOpenCL port of [CUDA-Shuffle](https://github.com/djns99/CUDA-Shuffle)'s `LCGBijectiveFunction` shuffling class.

### verify.py

Verifies that the color counts of the input and output image are identical.

`rgb2lab.py` converts an RGB image to LAB values, and writes it to a numpy `.npy` binary file. `lab2rgb.py` converts that back to an RGB image. `src/cpu/main.cpp` takes this `.npy` file as an input, and outputs another `.npy` file. This frees `sort.py` from needing color conversion code.

Example usage:

1. `python rgb2lab.py input/heart.png output/heart_rgb2lab.npy`
2. `python lab2rgb.py output/heart_rgb2lab.npy output/heart_lab2rgb.png`
3. `python verify.py input/heart.png output/heart_lab2rgb.png`

### fill_mask.py

Puts the opaque pixels of an input image into the white pixels of an input mask, and writes the result to an output image.

The heart shape was created using this program, from `input/heart.png` and the heart-shaped mask `masks/heart_1024.png`.

### tools/generate_input.py

Generates large input images into `input/`, which are too big to commit:

- `python tools/generate_input.py palette 3440 1440` tiles `input/palette.png` into `input/3440x1440_palette.png`.
- `python tools/generate_input.py all-colors` writes `input/all_colors.png`, which contains every one of the 16.7 million RGB colors once.

### shuffle.py

Shuffles the opaque pixels of an input image, and writes the result to an output image.

## How to turn the output images into videos

### webm

`ffmpeg -framerate 1 -i output/elephant_%04d.png -crf 0 -s 1024x662 -sws_flags neighbor -r 30 output/output.webm`

### mp4

mp4 files are larger and of lower quality than webm files, but are more widely supported.

`ffmpeg -framerate 1 -i output/elephant_%04d.png -crf 0 -s 1024x662 -sws_flags neighbor -c:v libx264 -pix_fmt yuv420p -r 30 output/output.mp4`

### gif

`ffmpeg -framerate 10.0 -i local/media/gifs/%1d.png -s 160x160 -sws_flags neighbor -r 30 output/gif.gif`

## C++ version

`src/cpu/main.cpp` is the optimized CPU implementation, and takes the same `.npy` files as the unfinished GPU version `sort.py`. Build it by running `make`, and run it with `build/pixel-sorter input_npy/heart.npy output_npy/heart.npy`. It needs zlib.

## Measuring how sorted an image is

`build/judge` (built by `make`) gives a `.npy` file a score: the mean squared CIELAB difference between every pixel and the average color of the pixels around it. This is the same thing the sorters minimize, but it is calculated independently of them. **A lower score means a better sorted image.** Sorting by hex color value or zipping an image can't game it, since only similar colors being next to each other lowers the score.

`build/judge --kernel-radius 100 input_npy/heart.npy output_npy/heart.npy` prints a `path,score` line per file. Scores are only comparable when they were calculated with the same kernel radius.

To compare sorters, `make bench` runs a sorter on an input for `BENCH_SECONDS` (default 60) with a fixed seed, scores every frame it saved, and writes a graph of score against time to `build/bench/<BENCH_NAME>/progress.svg`. Any of these can be overridden, for example:

```bash
make bench BENCH_INPUT=input_npy/3440x1440_palette.npy BENCH_TARGET=500
```

`BENCH_TARGET` also reports how many seconds the sorter needed to get below that score. `tools/plot_progress.py` can put several runs into a single graph.

## Profiling src/cpu/main.cpp

Clone [FlameGraph](https://github.com/brendangregg/FlameGraph), open a terminal in that directory, and run these commands:

```bash
sudo perf record -F 99 -p $(pgrep pixel-sorter) -g -- sleep 10 &&
sudo perf script > out.perf &&
./stackcollapse-perf.pl out.perf > out.folded &&
./flamegraph.pl out.folded > kernel.svg
```

Open `kernel.svg` in your browser and click around.

`make pgo` rebuilds the binary using a profile recorded from a short run (`PGO_SECONDS`, default 20) on `PGO_INPUT`, which by default is generated on demand from `tools/generate_input.py`.

You can view the generated assembly with Compiler Explorer [here](https://godbolt.org/z/Tjbrqn6b6).

`perf top -a` is an excellent sampler for finding assembly instructions that take the biggest percentage of the program's time, and it even shows the original lines alongside the assembly!
