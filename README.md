<h1 align="center">Pixel Sorter</h1>

<p align="center">
	Sorts the pixels of an image by color, without losing a single one.
</p>

<p align="center">
	<a href="https://github.com/MyNameIsTrez/pixel-sorter/actions/workflows/ci.yml"><img src="https://github.com/MyNameIsTrez/pixel-sorter/actions/workflows/ci.yml/badge.svg" alt="CI status"></a>
</p>

The sorter repeatedly picks two random pixels and swaps them if that puts both next to more similar colors. This project served to generate a desktop background.

<p align="center"><img src="media/background.jpg" alt="The sorted desktop background" width="640"></p>

A downscaled copy of that background. The original is 2560x1600, with 4,096,000 different colors.

## Quick start

You need a C++17 compiler, CMake, zlib and libpng. CUDA (GPU sorter) and OpenCV (camera demo) are optional.

```bash
cmake -S . -B build && cmake --build build --parallel 4
build/pixel-convert input/elephant.png elephant.npy
build/pixel-sorter elephant.npy sorted.npy --kernel-radius 5  # Ctrl+C to stop
build/pixel-convert sorted.npy sorted.png
```

`build/pixel-sorter-cuda` takes the same arguments and is far faster. See `--help` for the options.

- **Score:** `build/judge --kernel-radius 5 --reference elephant.npy sorted.npy` (lower is better, and it fails if any pixel was lost or added).
- **Wallpaper:** `python tools/layout.py render MAP.npy OUT_DIR` renders a 2560x1600 image on the GPU. A map is a rough color plan, made from any picture with `layout.py board`.
- **Camera:** `build/pixel-sorter-demo` sorts your camera image live.

## Performance

<p align="center"><img src="media/progress.svg" alt="Judge score over time for the CPU sorter, the greedy CUDA sorter and the annealed CUDA sorter" width="640"></p>

262,144 shuffled colors at 512x512, kernel radius 16, one 60 s run each, on a laptop RTX 4060 and Ryzen AI 9 HX 370 on power saver. Both axes are logarithmic. Final scores: CPU 4.7, CUDA greedy 3.3, CUDA with simulated annealing 2.4.

## More

[RESEARCH.md](RESEARCH.md) holds the experiments and measurements, including the negative results. The scripts in `tools/` describe themselves at the top of each file and need `pip install -r tools/requirements.txt`.
