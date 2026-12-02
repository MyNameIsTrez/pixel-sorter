# Research notes

Running notes on what was tried, measured and read, so that the next attempt doesn't repeat it. Scores are from `build/judge` (lower is better). Timings are from an RTX 4060 Laptop on power saver, so only compare numbers from the same session.

## Measured

| Question | Result |
| --- | --- |
| CUDA vs CPU speed (1080x2340 palette, radius 100) | 480 vs 6.1 million attempted swaps per second (about 79x). Time to score below 107: 2.0 s vs 116 s (about 58x). The CPU run is single-threaded. |
| Where a CUDA step spends its time (radius 100) | Swap kernel 1.53 ms (63%), neighbor totals recompute 0.91 ms (37%). The swap kernel is limited by random memory access, not arithmetic. |
| Run-to-run spread (5 and 40 billion attempts) | Sorter seeds: 1.3% and 2.5% standard deviation. Noise seeds: 3.5%. The spread does not shrink with more attempts, so differences below about 5% on a single run mean nothing. Runs with the same seed and noise are byte-identical. |
| Local vs global (`--cheat-tile-size`, 2560x1600 noise) | Tiles of 32: 1702, 256: 599, 1024: 127, global: 59. Hilbert order followed by global swaps: 68.3. Hilbert followed by tiles of 256: 306. |
| Swaps per recompute (`--cuda-swap-passes`) | 1 is best. |

## SASS of the swap kernel (sm_89, `cuobjdump -sass`)

Dump with `cuobjdump -sass -fun <mangled name> build/CMakeFiles/cuda_sorter.dir/src/cuda/cuda_sorter.cu.o`. There is no `ncu` or `nsys` on this machine, so SASS plus CUDA event timing is all we have.

- 704 instructions and 30 registers, no spills, no local memory.
- Memory traffic is small: 2 `LDG.128` (the two totals), 2 `LDG.64` (the two pixels), 2 `LDG.E`, 2 `STG.64` and one `RED.64` for the swap count (after a `VOTE.ANY`, so one atomic per warp).
- Compute is not small: 183 `IMAD`, 123 `LOP3`, 68 `SHF`, 14 `MUFU` (13 `MUFU.RCP`) and 13 `IMAD.HI.U32`. That is runtime integer division and float division, from `i % width`, `i / width`, the tile arithmetic (`tile_size` is a runtime value even when tiling is off) and the neighbor average (`total / count`).
- So the kernel is not purely memory bound. Cheap fixes to try: compile the tile path out with a template parameter, replace the divisions by width with a precomputed reciprocal multiply or by carrying x and y, and replace the per-pixel float division by a multiply with a reciprocal.

## What the libraries offer (CUDA 13.5, CCCL 3.5)

- cuRAND has Philox, but it is a generator, not a permutation, so it cannot make disjoint pairs by itself.
- Thrust's shuffle uses a 24 round Feistel bijection with cycle walking. We use 4 rounds, so it would be slower.
- CUB has scans and `device_for`. Our sliding-window totals are already linear time.
- Conclusion: no library speedup. The generator is not the bottleneck.

## Literature

- [Blue-noise samplers](https://arxiv.org/pdf/2105.12620): swaps several pixel pairs at once with no pixel in two pairs, the same idea as our Feistel pairing.
- [Photomosaic by rearranging](https://www.cs.hiroshima-u.ac.jp/cs/_media/apdcm17_photomosaic.pdf): GPU tile swaps, with simultaneous pairs found by edge coloring.
- [Simulated annealing on pixel colors](https://www.nayuki.io/page/simulated-annealing-demo): small CPU version of the same energy.
- [Parallel SA in GPUs](https://arxiv.org/pdf/2408.00018) and [GPU SA for QAP](https://arxiv.org/pdf/1208.2675): GPU annealing designs.
- [GPU parallel tempering](https://arxiv.org/pdf/1311.5582): replica exchange, needs several copies of the image.
- [Pixelification](https://pypi.org/project/pixelification/) and [sliced optimal transport](https://rreusser.github.io/notebooks/sliced-optimal-transport): cheap 1D sort starts.
- No published method was found that adds a smoothness penalty to a pixel-permutation energy.

## Ideas, in the order planned

1. Annealing: accept a worsening swap with probability exp(-delta/T), with T falling over the run. Compare with greedy at an exact attempt count, over several seeds.
2. Incremental neighbor totals instead of a full recompute after every step.
3. Smaller per-pixel data to reduce random-access traffic.
4. A smarter 2D starting arrangement (a 1D sort start did not beat noise).
5. Replica exchange, probably only worth it for small images.

## Results of the ideas

None run yet.
