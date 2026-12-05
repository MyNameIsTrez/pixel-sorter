# Research notes

Running notes on what was tried, measured and read, so that the next attempt doesn't repeat it. Scores are from `build/judge` (lower is better). Timings are from an RTX 4060 Laptop on power saver, so only compare numbers from the same session.

## Open items (list made 2026-12-05)

Older queues further down are partly done or overtaken. Checked against later sections by searching, not by rereading everything.

- 8 byte records (average plus palette index) for at most 65,536 colors, checked by byte identical output. Speed only. Left on 2026-12-05: a large change for speed, which is no longer where the gains are.
- Threads for the CPU sorter's minority mode, without which small images gain nothing from `--threads`.
- The live demo's `--cpu` sorter still uses one thread. Needs the camera to test, so it waits for the owner.
- Whole color exchanges, only for images where colors repeat many times (such as the tiled palette input). Untried. They cannot help the Cortex palette itself: each of its 255 colors occurs once, except one twice, so there they are plain pixel swaps, and that palette was already annealed at length (2026-12-04, below).
- Feedback controlled temperature (the owner's idea): untried. At 512x512 a rule for the starting temperature now covers much of what it was for (see the end). Its check at 4096x4096 (see the end) fits only the longer run.
- Wallpaper: measures that see snakes and edges; layout steering inside the CUDA sorter; softening the green ridge of the current background. Paused: the owner is happy with it.
- Unexplained: the swirls and brownish patch with local swaps.
- Not attempted and optional: proofs in Lean, NP-hardness.

Done since it was queued: comparison with a published method ("Blur, reassign, shrink").

## Measured

| Question | Result |
| --- | --- |
| CUDA vs CPU speed (1080x2340 palette, radius 100) | 480 vs 6.1 million attempted swaps per second (about 79x). Time to score below 107: 2.0 s vs 116 s (about 58x). The CPU run is single-threaded. |
| Where a CUDA step spends its time (radius 100) | Swap kernel 1.53 ms (63%), neighbor totals recompute 0.91 ms (37%). The swap kernel is limited by random memory access, not arithmetic. |
| Run-to-run spread (5 and 40 billion attempts) | Sorter seeds: 1.3% and 2.5% standard deviation. Noise seeds: 3.5%. The spread does not shrink with more attempts, so differences below about 5% on a single run mean nothing. Runs with the same seed and noise are byte-identical. |
| Local vs global (`--cheat-tile-size`, 2560x1600 noise) | Tiles of 32: 1702, 256: 599, 1024: 127, global: 59. Hilbert order followed by global swaps: 68.3. Hilbert followed by tiles of 256: 306. |
| Swaps per recompute (`--cuda-swap-passes`) | 1 is best. Superseded, see "Swap schedule of the greedy CUDA sort". |

## Nsight Compute profile (RTX 4060 Laptop, 1080x2340, radius 100, `ncu --set full`)

Profile first, then read SASS only where the profile points. Needs `nsight-compute` and `options nvidia NVreg_RestrictProfilingToAdminUsers=0` in `/etc/modprobe.d`. Command: `ncu --set full -o report --launch-skip 6 --launch-count 3 build/pixel-sorter-cuda in.npy out.npy -k 100 --max-attempted-swaps 100000000`. The report is saved as `.ncu-repz`.

| Kernel | Time | DRAM / L2 throughput | SM throughput | Stalled on |
| --- | --- | --- | --- | --- |
| `swap_kernel` | 1.74 ms | DRAM 39% | 10% | long scoreboard 50, LSU throttle 24 (cycles per issued instruction) |
| `horizontal_pass` | 0.62 ms | L2 66%, L1 hit 41% | 5% | memory |
| `vertical_pass` | 0.42 ms | DRAM 88% (225 GB/s) | 6% | memory |

- `swap_kernel` is neither compute nor bandwidth bound. It is latency and load-queue bound: 5.05M sectors for 158k load requests is 32 sectors per request, so every lane fetches its own 32 byte sector for an 8 or 16 byte value (71% of sectors are excess). The dependent random loads are what it waits for.
- The divisions and tile arithmetic seen in the SASS are irrelevant: SM throughput is 10%. Removing them would not help. (An earlier note suggested otherwise, before profiling.)
- `vertical_pass` is at 88% of DRAM bandwidth, so only moving fewer bytes helps (smaller intermediate data).
- `horizontal_pass` has 0.07 eligible warps per scheduler and 233 cycles per issued instruction, so it is latency bound, not at its limit.

Ideas this suggests:
1. Make the swap pairs coalesce: pair index `i` with `i ^ m` for a random `m` per step (and random row and column mixing). Each pair still occurs with equal probability across steps, and both sides of a warp read contiguous blocks. Quality per attempt must be measured, because every pair in one step then has the same offset.
2. Halve the intermediate data: store the horizontal sums as 16 bit (if the channel values are quantized to 8 bits, 201 values sum to under 65536) instead of 32 bit.
3. Fuse the horizontal and vertical passes through shared memory, if the halo allows.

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

1. Coalesced `i ^ m` pairing, then smaller intermediate totals (see the profile above).
2. Annealing: accept a worsening swap with probability exp(-delta/T), with T falling over the run. Compare with greedy at an exact attempt count, over several seeds.
3. Incremental neighbor totals instead of a full recompute after every step.
4. Smaller per-pixel data to reduce random-access traffic.
5. A smarter 2D starting arrangement (a 1D sort start did not beat noise).
6. Replica exchange, probably only worth it for small images.

## Results of the ideas

### Block pairing (`--cuda-block-pairing 1`, now the default)

Runs of 32 consecutive opaque pixels are paired through the Feistel permutation (of the run indices), and the second run is rotated by a random amount per pair. A warp reads two contiguous runs instead of 64 scattered pixels. Every pair of pixels in different runs is equally likely per step; only pairs inside one run never occur in a step.

| Measure | Single pixel pairing | Block pairing |
| --- | --- | --- |
| `swap_kernel` time per step | 1.74 ms | 0.27 ms (6.4x) |
| Sectors per load request | 32 | 12 |
| Memory throughput of `swap_kernel` | 39% | 95% (now bandwidth bound) |
| Time for 2e9 attempted swaps | 4.6 s | 2.5 s (1.85x) |
| Judge score at 5e9 attempts, seeds 1 to 3 (1080x2340, radius 100) | 75.7 (75.4, 74.3, 76.8) | 75.5 (75.6, 74.9, 76.7) |
| Judge score, 600x700 image with transparency, radius 20, 3e8 attempts, 6 seeds | mean 816 | mean 833 (inside the seed spread) |

Quality per attempt is unchanged within the noise and the histogram check passes, so it is a pure speedup. The per-step time is now about 1.3 ms, of which the totals recompute (about 1.04 ms) is 78%. That is the next target.

### Smaller row sums and a coalesced row pass

1. The sums between the two passes are packed into 64 bits (three 21 bit fields, each the sum divided by 4), instead of 128. The precision lost is below a thousandth of a color unit after averaging. Judge scores at 5e9 attempts, seeds 1 to 3: 75.6, 74.8, 76.8 (before: 75.6, 74.9, 76.7). 2e9 attempts: 2.48 s to 2.01 s.
2. The row pass (`horizontal_pass`) was half of a step (626 us, L1 82% busy) because neighboring lanes read different rows. It is now one block per row stretch: coalesced loads into padded shared memory, a block prefix sum (`cub::BlockScan`), and each output is a difference of two prefix values. The output is byte-identical to the old kernel (radius 5, 20, 100, 150, opaque and transparent images). 2e9 attempts: 2.01 s to 1.33 s.
3. Limits that follow from this: the kernel radius must be below 1024, and row sums must fit 23 bits before the division by 4 (radius up to about 200 with the default palette range); otherwise the sorter exits with a message.

Time for 2e9 attempted swaps at radius 100 on the 1080x2340 palette, in order: single pixel pairing 4.6 s, block pairing 2.5 s, packed sums 2.0 s, scan row pass 1.3 s (about 1.5 billion attempted swaps per second, 3.5x the start). The README graph predates all of this.

## Lower bound on the score

Asked whether a lower bound exists that could be an asymptote in the graph. Findings, none of them tested yet:

- The exact minimum is a quadratic assignment problem over millions of pixels, so it is out of reach.
- The score splits per channel: it is the sum of the L, a and b sums of squared differences, but all three share one permutation. Minimizing each channel alone gives a valid lower bound, but it is weak: a single channel can be laid out as a smooth ramp, so its minimum is close to zero. The coupling between the channels is what keeps the real score at 56 or so.
- Convexity gives another weak bound: a pixel whose color is inside the convex hull of its neighbors' colors can in principle have distance 0.
- An upper asymptote is easy: for a random arrangement the expected score is the total color variance, about 1811 for the palette, which matches the start of the curves.
- The practical lower asymptote is the best score reached by very long runs (a "best known" line), labeled as such, not as a bound.

## Block pairing is not a win (2026-12-02)

Block pairing (pairing runs of 32 consecutive pixels) made the swap kernel 6x faster, but it plateaus at a higher score, so it is now off by default (`--cuda-block-pairing RUN`, 0 or a power of two up to 32). Radius 100, 1080x2340, seed 1:

| setting | attempts | time | score |
| --- | --- | --- | --- |
| off | 3e9 | 5.1 s | 69.3 |
| off | 8e9 | 12.9 s | 60.0 |
| off | 2e10 | 31.9 s | 57.4 |
| run 32 | 2e10 | 12.6 s | 60.9 |
| run 32 | 1e11 | about 150 s | 59.4 (off: 56.1) |
| run 32, 600 s | 9.8e11 | 600 s | 58.6, still creeping down |
| off, 120 s | | 120 s | 56.3 |

Runs of 4, 8 and 16 at 2e10 attempts scored 61.3, 63.1 and 64.1 (one seed each, so within noise of 60.9). At equal time the unpaired sorter is already level at 13 s and clearly ahead afterwards, and per attempt it is much better. Hypothesis, not yet tested: the 32 pixels of a run have almost the same neighborhood and share a partner run, so their swap decisions are strongly correlated and many attempts are redundant, and pixels within 32 columns of each other never swap. To test it: count accepted swaps per attempt for both modes, and try pairing runs of 32 along the other axis or with a different partner per 8-pixel group.

## Benchmark with the scan row pass, unpaired (2026-12-02)

CUDA reaches 56.3 after 120 s and gets below 107 after 2 s. The CPU sorter reaches 102.0 after 120 s and gets below 107 after 108 s.

## pixel-convert

`pixel-convert --self-test` shows that all 2^24 RGB colors survive the round trip. It is about 5x faster than the Python scripts it replaced. It differs from the old float32 output by at most 1 stored unit on 50,246 of 16.7M pixels of the all-colors image, and every encode/decode combination of the C++ and Python versions round-trips exactly.

## Pixel and totals in one 32 byte record (2026-12-02)

Profile of the unpaired default at radius 100: the swap kernel takes 1.73 ms per step at 39% DRAM throughput (latency bound on four scattered sector loads per pair), the row pass 0.14 ms and the vertical pass 0.30 ms (both about 80% DRAM). The vertical pass now writes a 32 byte `Record` (totals plus the pixel it copies from the pixel array), so the swap kernel loads one sector per pixel instead of two. The output is byte-identical (same score 60.0039 at 8e9 attempts, seed 1), and the time for 8e9 attempts went from 12.9 s to 11.4 s (12% faster). The records are rebuilt every step, so the swap kernel only writes the pixel array.

## Why block pairing plateaus higher (2026-12-02)

At 1e10 attempts both modes accept the same number of swaps (15.7 million unpaired, 15.6 million with run 32), but the score is 59.0 unpaired and 62.5 paired. So the paired swaps are individually worth less. This fits the stale totals: the 32 pixels of a run have nearly the same neighborhood, so they make the same kind of move against the same stale average within one step, and the later ones overshoot. It is consistent with `--cuda-swap-passes` above 1 also being worse, but it is not proven (a test would be to stagger the lanes over several steps).

## Annealing (experiment, 2026-12-02)

`--cuda-anneal-temperature T0 --cuda-anneal-half-life H` accepts a worsening swap when its score difference is below `-T ln(u)`, with the temperature T halving every `half_life` attempts. Temperatures are in stored units squared (one Lab unit is 82 stored units). 1080x2340, radius 100, 2e10 attempts:

| schedule | seeds 1 to 5 | mean |
| --- | --- | --- |
| greedy | 57.4, 64.1, 64.5, 63.9, 60.8 | 62.1 |
| 1e6, 2e9 | 54.5, 60.2, 60.3, 61.6, 60.5 | 59.4 |
| 2e6, 2e9 | 52.4, ?, 61.7, ... | |

Too hot at the end ruins it (T0 1e6 with half-life 8e9 ends at 69, 1e7 at 96), so the final temperature has to be near zero. Greedy seeds differ by up to 11% here, much more than the 1.3 to 3.5% I measured earlier, which is why the large 4096x4096 image is the better test (below).

Large image, 4096x4096 palette, radius 100, seed 1, 1.3e11 attempts (about 8 per pixel, 3.5 minutes each):

| schedule | score |
| --- | --- |
| greedy | 36.5 |
| T0 1e6, half-life 1.3e10 | 34.9 |
| T0 2e6, half-life 1.3e10 | 28.6 |
| T0 4e6, half-life 1.3e10 | 26.5 |
| T0 8e6, half-life 1.3e10 | 25.8 |
| T0 4e6, half-life 1.0e10 | 26.7 |

Annealing lowers the large-image score by up to 29% at the same number of attempts, and the gain is still growing at 8e6, so hotter starts and longer schedules are the next thing to try. The half-life should leave T close to 0 at the end (here T0 / 1000). Single seeds, but the effect is far above the spread seen on this size.

Hotter starts on the same 4096x4096 setup (1.3e11 attempts, seed 1):

| T0 | half-life | score |
| --- | --- | --- |
| 8e6 | 1.3e10 | 25.8 |
| 1.6e7 | 1.3e10 | 26.7 |
| 3.2e7 | 1.3e10 | 26.0 |
| 1.6e7 | 1.6e10 | 28.0 |

From T0 4e6 upward the score is flat at about 26, so the start temperature is no longer the limit at this budget. One run of this sweep was killed because other processes ran the machine out of memory; it was redone.

## Largest image the CUDA sorter can take (from the code, not tested)

About 48 bytes of GPU memory per pixel (52 with transparency), so about 145 million pixels on the 8 GB GPU; at most 65535 rows (the y dimension of the row pass grid); and under about 536 million pixels because `run.cpp` counts channels in an `int`.

## Annealing against greedy over time (2026-12-02)

1080x2340, radius 100, seed 1, about 120 s: greedy 56.3; annealed (T0 8e6, half-life 7e9 attempts) 48.9, the best so far (the greedy 600 s run with block pairing was 58.6). Greedy is far ahead early (below 107 after 2.0 s against 46.8 s); annealed overtakes greedy at about 70 s. So the schedule should be chosen from the time budget.

## Image size and time to level off (2026-12-02)

Greedy CUDA, radius 100, "within X%" of each run's own final score:

| within | 1080x2340 (120 s run) | 4096x4096 (300 s run) |
| --- | --- | --- |
| 10% | 10 s | 102 s |
| 5% | 16 s | 152 s |
| 2% | 32 s | 212 s |
| 1% | 52 s | 252 s |
| final | 56.3 | 35.6, still falling |

Four seeds on 4096x4096 stopped at 2.6e10 attempts scored 45.7, 49.2, 51.1 and 47.5, so the seed spread of a half-converged large image is not smaller than that of the small image.

## Starting arrangements (experiments, 2026-12-02)

- Colors in 3D Hilbert order laid along a 2D Hilbert curve (1080x2340): starts at 364, but only reaches 80.6 after 2e10 greedy attempts (57.4 from noise). Hypothesis: swapping single pixels can't rearrange the large-scale blocks it starts with.
- Multiresolution: sort a quarter-size image (every 16th color, radius 25, annealed), upscale it bilinearly as a target map, assign the real pixels by matching Hilbert color order, then sort at full size. On 4096x4096 the small sort takes 66 s, the upscale 14 s, and the start scores 63.0; greedy refinement reaches 29.5 after 20 s and 22.2 after 193 s, against 35.6 for greedy from noise after 300 s. On 1080x2340 a ten times longer small sort improved the refined score from 54.9 to 52.9, and annealing the full-size refinement did not help. One seed, and `tools/multires.py` does the multiresolution pipeline (`tools/hilbert_start.py` was removed after the negative result).

## Seed spread on 4096x4096 (2026-12-02, radius 100)

Greedy, 1.3e11 attempts, seeds 1 to 4: 36.5, 38.0, 39.8, 37.2 (about 9% spread). The large image levels off much later but is not less noisy.

## Gradually growing the kernel radius, 1 to 128 (2026-12-02)

Hypothesis (from the repo owner): sorting with radius 1 until it stops improving, then 2, 4, ... 128, performs poorly compared with the other methods. `--cuda-radius-schedule 1,2,4,8,16,32,64,128 --plateau-percent 1 --plateau-seconds 10` on 4096x4096, seed 1. A stage ended once the score at its radius improved by less than 1% over 10 s.

| radius | stabilized after | score at that radius when it ended |
| --- | --- | --- |
| 1 | 128.7 s | 61.6 |
| 2 | 286.7 s | 43.0 |
| 4 | 214.8 s | 40.7 |
| 8 | 10.0 s (false plateau) | 89.8 |
| 16 | 221.6 s | 40.3 |
| 32 | 10.1 s (false plateau) | 92.3 |
| 64 | 161.6 s | 44.9 |
| 128 | 155.9 s | 51.3 |

Total 1189.5 s, final score at radius 128: 51.3. Baselines at radius 128: greedy from noise for the same 1190 s scores 36.8, multiresolution (1208 s) scores 26.3. So this run supports the hypothesis. Caveats: one seed, and the stop rule ended the radius 8 and 32 stages during their slow start (the score barely moves for the first seconds after a radius change). The rule now also requires a stage to lower its score by a tenth (or to last ten windows); the rerun follows.

Radius 512 now works on the CUDA backend: the row sums are shifted right by as many bits as the radius needs.

### Rerun with the corrected stop rule

Same command and seed.

| radius | stabilized after | total time so far | score at that radius when it ended |
| --- | --- | --- | --- |
| 1 | 128.9 s | 128.9 s | 61.6 |
| 2 | 287.9 s | 416.8 s | 43.0 |
| 4 | 209.0 s | 625.8 s | 41.0 |
| 8 | 235.6 s | 861.4 s | 40.0 |
| 16 | 239.1 s | 1100.5 s | 40.5 |
| 32 | 222.8 s | 1323.3 s | 41.0 |
| 64 | 221.4 s | 1544.6 s | 41.0 |
| 128 | 140.1 s | 1684.8 s | 52.5 |

Final score 52.5, so fixing the false plateaus did not help. Continuing greedily at radius 128 for 500 s more (2185 s in total) gives 44.4, still worse than greedy from noise after 1190 s (36.8) and multiresolution after 1208 s (26.3). This supports the hypothesis for this schedule and stop rule (one seed each).

Why (from looking at the images, not yet tested by experiment): the schedule's result has the same color family split over several separate patches (several blue and several white areas). Small radii decide where colors gather using only local information, so many separate centers form, and greedy swaps at larger radii do not merge distant patches. Multiresolution ends with one region per color family, because it decides the layout on a small image where the radius covers it. Every patch boundary adds to the score.

## Code of past experiments

Experiment code that is not in use is deleted; `git show <commit>:<path>` brings it back.

- Judge-exact swap rule prototype (NumPy, needs scikit-image): commit `e9c06eb`, `tools/experiments/`.

## Literature search on the whole problem (2026-12-02)

A short search by a subagent found no publication of exactly this problem (exact color permutation, CIELAB distance to a large box average, megapixels). That is not evidence of novelty: the family is well studied. "Read" means parts of the source were read, "snippet" means only search results were seen.

- [Linear Assignment Sorting and Distance Preservation Quality](https://arxiv.org/abs/2205.04255) (read): box-filter the grid into a target, reassign items to it, shrink the radius from large to small.
- [Self-Organizing Gaussian Grids, PLAS](https://arxiv.org/abs/2312.13299) (read): GPU grid sort with 4-way permutations in blocks against a blurred target, radius shrinking.
- [Direct binary search halftoning](https://doi.org/10.1117/12.135959) (snippet): swaps with exact filtered-error deltas.
- [Long-range conserved Ising coarsening](https://arxiv.org/abs/2410.13447) (read half) and [nonlocal exchange](https://arxiv.org/abs/1805.05775) (snippet): how patch size may grow over time.
- [Asynchronous annealing for placement](https://eprints.soton.ac.uk/469023/) (snippet): stale parallel annealing did better than synchronous.
- Self-organizing maps and the grid sorters above all go from large to small radius. No study of small to large was found.

Ideas to try from it: radius large to small judged at 128, blur-and-rematch moves, several levels visited repeatedly, 4-way permutations.

## Judge-exact swap rule (NumPy prototype, 2026-12-02)

The sorter decides a swap as if the neighborhood averages stayed fixed. To first order the judge's score changes with `r - K^T r` (r = pixel minus neighborhood average, K = averaging), not with the average. Prototype on 256x256 random colors, radius 8, random disjoint pairs with stale fields (not the CUDA sorter):

| run | score |
| --- | --- |
| current rule, 1000 attempts per pixel | 75.5 |
| judge-exact rule, 1000 attempts per pixel | 138 |
| current 500, then current 250 (3 seeds) | 129.6 |
| current 500, then judge-exact 250 (3 seeds) | 127.3 |

The two tables used different step sizes and counts of attempts, so compare only within them. From noise, the judge-exact rule is much worse. As a polish it is about 1.7% better per attempt, while needing extra box filter passes per step, so it was not implemented. Likely cause of the first result (not tested): for smooth structure `I - K` is small, and the exact gradient applies it twice, so the push on large-scale layout is far weaker.

## Judge radius 8, 64 and 512, and shrinking the radius from large to small (2026-12-02)

Greedy CUDA sorter from noise, 4096x4096, seed 1, 600 s each, judged with its own radius (`media/radius.svg`).

| radius | final score | within 10% of it | within 5% | within 1% |
| --- | --- | --- | --- | --- |
| 8 | 31.3 | 336 s | 446 s | 565 s |
| 64 | 30.9 | 251 s | 396 s | 552 s |
| 512 | 116.2 | 18 s | 28 s | 93 s |

Radii 8 and 64 had not levelled off, so their "within" times only describe this 600 s run.

Every final image judged at several radii (rows are what it was sorted with):

| sorted with | at 8 | at 64 | at 128 | at 512 |
| --- | --- | --- | --- | --- |
| 8 | 31.3 | 886.6 | 1544.8 | 1813.3 |
| 64 | 8.6 | 30.9 | 68.6 | 832.6 |
| 512 | 4.3 | 18.7 | 35.9 | 116.2 |

The radius 512 sort beats the radius 8 and 64 sorts even at their own radius. Its image is one smooth global layout; the others have many separate patches (radius 8 is still speckle). So scores at different radii do not rank sorts: a high level at radius 512 mostly reflects how much any smooth layout differs from so wide an average (not tested separately). The row sums are shifted by 4 bits at radius 512, which is too little precision loss to matter.

**Large to small.** Radius 512 for 120 s, then radius 128 for 480 s (greedy, the second run started from the first one's frame): **25.5** at radius 128 after 600 s. For comparison at radius 128: greedy from noise 36.8 after 1190 s, multiresolution 26.3 after 1208 s, growing radius 1 to 128 52.5 after 1685 s. This is the best result so far, in half the time. One seed. Not yet tried: shorter first stages, more steps (512, 256, 128), annealing, and combining it with multiresolution.

## Schedules from annealing, graduated optimization and self-organizing maps (2026-12-02, search results only, sources not read)

- [Hazan et al., graduated optimization](https://arxiv.org/pdf/1503.03712) and [Mobahi and Fisher, continuation methods](https://people.csail.mit.edu/hmobahi/pubs/aaai_2015.pdf): theory of solving a smoothed objective first. Large to small radius is of this kind.
- Self-organizing maps usually shrink the neighborhood radius exponentially. Idea: many geometric radius steps (or a continuous shrink) instead of one jump from 512 to 128.
- Lam and Delosme's schedule and its modified form adjust annealing to hold a target acceptance rate. Specific-heat based schedules cool slowly where the energy fluctuates most. Idea: replace the hand-picked temperature and half-life. The target rates come from sequential annealing with small moves, so they may not carry over: here almost all attempted swaps are rejected.

### Large to small, seeds 1 and 2

4096x4096, 600 s in total, scored at radius 128 (seed 3 skipped since 1 and 2 agree).

| run | seed 1 | seed 2 |
| --- | --- | --- |
| radius 512 for 30 s, then 128 | 25.25 | 25.23 |
| radius 512 for 120 s, then 128 | 25.45 | 25.62 |
| radius 128 only | 37.33 | 38.34 |

Large to small lowers the score by a third. The length of the first stage hardly matters between 30 and 120 s.

## Does CPU load disturb GPU runs? (2026-12-02)

30 s CUDA runs, power saver, busy loops on other threads, three repeats: idle 19.1 to 19.5 billion attempted swaps, one busy thread 19.6 to 19.7, all 24 threads 17.1 to 17.6 (about 10% less). So single-threaded CPU work can run beside GPU experiments; all-core work can't.

## First C++ sorter profile (2026-12-02)

`perf record -e cycles:u`, 40 s on 4096x4096, default radius, one thread: `get_neighbor_totals` 46%, `sort_minority` 17%, `should_swap` 13%, `sort_majority` 12%, `uniform_int_distribution` 8%.

The vertical pass of `get_neighbor_totals` walked down columns, jumping width * 32 bytes per step. Walking row by row with one running sum per column gives identical totals (checked against brute force in 588 size and radius cases) and makes the whole function about 4 times faster on 2048x2048 (108 ms to 27 ms, measured while a GPU run was active). The effect on the sorter's score over time is not measured yet.

## Short screening runs and a three step shrink (2026-12-02)

Scored at radius 128, seeds 1 / 2.

| run | score |
| --- | --- |
| 120 s, radius 128 only | 41.06 / 42.28 |
| 120 s, radius 512 for 6 s, then 128 | 26.33 / 26.31 |
| 120 s, radius 512 for 24 s, then 128 | 26.97 / 27.00 |
| 600 s, 512 for 30 s, 256 for 60 s, 128 for 510 s | 25.00 / 24.89 |

120 s runs rank greedy against large to small the same way as 600 s runs (which gave 37.3 / 38.3 and 25.25 / 25.23), and agree across seeds within 0.1 for large to small, so they are used for screening. Three steps are about 1% better than two on both seeds.

## First memory model of a CUDA step (2026-12-02, estimate, not yet profiled)

4096x4096 (16.8M pixels), radius 128, RTX 4060 Laptop. Peak DRAM about 256 GB/s (225 GB/s was reported as 88%). Measured rate: about 19.2e9 attempts in 30 s, so a step of 8.4M pairs takes about 13 ms. Bytes per step, counted from the code, assuming every access misses L2:

| part | bytes per pixel | MB per step |
| --- | --- | --- |
| swap kernel, one 32 byte record read per pixel (writes of accepted swaps not counted) | 32 | 537 |
| horizontal pass: pixels in (times 1.14 window overlap), row sums out | 17 | 290 |
| vertical pass: two row sums and one pixel in | 24 | 403 |
| vertical pass: records out | 32 | 537 |
| total | 105 | about 1770 |

That is at least 6.9 ms at peak bandwidth against 13 ms measured, so about half of a step is not explained by bandwidth. The earlier profile (1080x2340, radius 100) found the swap kernel latency bound, which would fit. To do: measure per kernel time and bytes with `ncu` at this size and plot both against the roofline (bytes and integer operations), and fix the table where it is wrong.

Lead from the table (done, see the next profile section): a record is 32 bytes but uses 20 (`totals.w` and 8 bytes of padding are idle). Packing the three totals into 64 bits with a larger shift would allow 16 byte records and save about 270 MB of vertical pass writes per step (15%). It should not speed up the unpaired swap kernel's loads, which fetch a 32 byte sector per pixel either way.

## Annealing and a finer shrink on large to small (2026-12-02)

120 s runs at 4096x4096, scored at radius 128, seeds 1 / 2. All start with 6 s at radius 512. Annealing applies to the 114 s at radius 128, temperature half life 7e9 attempts (`--cuda-anneal-temperature`).

| run | score |
| --- | --- |
| then 128 (baseline) | 26.33 / 26.31 |
| annealing from 250000 | 26.07 / 26.01 |
| annealing from 1000000 | 25.90 / 25.93 |
| annealing from 4000000 | 26.41 / 26.48 |
| 384 for 6 s, 256 for 8 s, 192 for 10 s, then 128 for 90 s | 26.34 / 26.32 |

Annealing adds about 1.5% on both seeds, far less than the 29% it gave over greedy at a single radius (radius 100, 1080x2340), which fits both addressing the same layout problem (not tested). Five radius steps change nothing at 120 s; they also give up 24 s of radius 128 time, so this does not settle the longer runs where three steps beat two by about 1%.

## Profile at 4096x4096 and 16 byte records (2026-12-02)

`ncu --set full` at radius 128 with the 32 byte records, per step:

| kernel | time | DRAM read + written | DRAM throughput | model said |
| --- | --- | --- | --- | --- |
| swap | 6.94 ms | 537 + 44 MB | 33% | 537 MB |
| vertical pass | 4.76 ms | 485 + 523 MB | 83% | 940 MB |
| horizontal pass | 1.10 ms | 134 + 118 MB | 90% | 290 MB |

The 12.8 ms total matches the measured rate, and the bytes match the model within 15%. The swap kernel is the longest and is far from bandwidth bound; the two passes are close to it.

The totals are now packed into 64 bits (three 21 bit fields), so a record is 16 bytes instead of 32. 2e10 attempts, radius 128: 30.2 s to 26.5 s (12% faster, both seeds). Judge scores, seeds 1 / 2: 51.70 / 53.93 before, 51.67 / 53.40 after. Profiled again: the vertical pass went from 4.76 to 2.98 ms (437 MB read, 254 MB written, still 91% of DRAM throughput), the swap kernel from 6.94 to 6.83 ms, so a step is 10.9 ms instead of 12.8. Next targets: the swap kernel's latency bound loads, then the vertical pass's reads.

Outputs are no longer byte identical with the old binary, since the totals lose a few hundredths of a stored unit at this radius.

## Three steps with annealing, 600 s (2026-12-02)

512 for 30 s, 256 for 60 s, then 128 for 510 s annealing from 1000000 with a half life of 3.5e10 attempts: 23.98 and 24.07 (seeds 1 and 2), against 25.00 and 24.89 without annealing. The annealed runs used the 16 byte record binary, which is 12% faster, so a control without annealing on that binary was run: 24.97 and 24.98. The faster binary alone changes nothing at 600 s, and annealing gives 3.8% (more than the 1.5% it gave at 120 s).

## C++ sorter speed (2026-12-02)

4096x4096, radius 128, seed 1, 1e8 attempts, one thread, wall time including startup. All outputs byte identical. Measured while a GPU run was going.

| change | time |
| --- | --- |
| after the row major vertical pass | 19.5 s |
| pairs drawn 16 ahead and prefetched, row sums written straight to their buffer | 16.5 s |

Then 32 bit neighbor totals where `window pixels * largest channel value` fits (up to radius about 220 for CIELAB palettes), with 64 bit as the fallback. Same seed, byte identical: 3e8 attempts went from 36.7 s to 16.5 s (2.2x), 1e8 from 17.0 s to 8.5 s. This was the lead from the next paragraph.

The loop in `update_neighbors` that adds a delta to every total in the window: GCC 16 autovectorizes it with permutes (`vpermt2q`, `vpermq`); written as a GCC 8 wide vector type it becomes one `vpaddq`. In a microbenchmark on a 257x257 window at random positions GCC takes about 130 us either way, clang 93 us for the plain loop and 280 us for a hand chunked one. In the sorter none of the variants changed the time (36.2 s against 36.4 to 37.0 s at 3e8 attempts), and a clang build was not faster, so the code was left as it was. The loop streams 2 MB per window from DRAM, so smaller totals (uint32) were the lead (done, above).

## Color group moves: a first test fails (2026-12-02)

512x512 palette image (255 distinct colors), radius 16, greedy CUDA sort for 30 s (score 33.731, matched exactly by the script). Then 3600 trials of the move proposed above: groups of the 1000, 10000 or 100000 nearest colors, a fraction 0.02, 0.2 or 1 of each, step `eta` 0.3 to 10, kept if the exact score drops. Code: `tools/experiments/color_groups.py` in commit e83efcf (`color_groups.py sorted.npy 16 3600`).

Result: 33.731 to 33.715 (0.05%) in about 9 minutes of one CPU thread, nearly all from 10000 pixel groups at `eta` 1. For comparison, 30 more seconds of the GPU sorter gave 33.45938786 greedy and 28.32767197 annealed.

Why: the score change splits exactly into a part the gradient predicts and the square of the residual change. The first was negative as intended, the second 5 to 30 times larger. For example 100000 pixels at `eta` 10: predicted -40.8, actual +229. Many pixels moving together in one direction add up in the neighbor averages, so the linear step overshoots badly. Groups of 1000 did nothing at all, because their nearest colors are copies of one color.

Not ruled out: steps solved against the quadratic term (for example a few iterations that recompute the gradient within the group before scoring), spatially separated subsets so moves don't add up, and images with more distinct colors.

## Annealing temperature and half life at 600 s (2026-12-02)

Three steps (512 for 30 s, 256 for 60 s, 128 for 510 s), annealing in the last stage, seed 1, 16 byte record binary. Greedy: 24.97.

| temperature | half life (attempts) | score |
| --- | --- | --- |
| 1000000 | 1e10 | 24.19 |
| 1000000 | 3.5e10 | 23.98 |
| 1000000 | 1e11 | 27.64 |
| 3000000 | 3.5e10 | 23.85 |
| 300000 | 3.5e10 | 24.22 |

The temperature is not critical between 3e5 and 3e6. Cooling too slowly is far worse than too fast; the likely cause is that the run ends while still hot (not checked).

Further runs, same design:

| temperature | half life | seed | score |
| --- | --- | --- | --- |
| 3000000 | 3.5e10 | 2 | 23.84 |
| 3000000 | 2e10 | 1 | 23.67 |
| 300000 | 1e11 | 1 | 24.41 |
| 30000 | 3.5e10 | 1 | 24.93 |

3e6 with 3.5e10 repeats across seeds (23.85, 23.84), a 4.5% gain over greedy. At 3e4 annealing does nothing (greedy 24.97). A long half life does not rescue a low temperature.

## README graph at 4096x4096 (2026-12-02)

Radius 128, seed 1, 600 s each, one run at a time. CPU ends at 55.0, greedy CUDA at 36.6, three step annealed at 23.9. Time to reach 56: CPU 561 s, greedy CUDA 21.7 s (26x). CPU startup takes about 4 s before the score moves. The annealed stage first raises the score from about 30 to about 390 before cooling brings it down: at temperature 3e6 many worsening swaps are accepted. Yet it ends below greedy, so something useful survives the heating, presumably the large scale layout (not checked). Worth trying: lower temperatures with a matching half life, which would waste less time undoing the earlier stages (3e5 gave 24.22 against 23.85, so lower alone is not enough).

## Idea: feedback controlled temperature (user's idea, 2026-12-02, not tried)

Instead of a fixed schedule in attempted swaps, the sorter periodically takes the score of the whole image and recalculates the temperature from it. Why it could help: the fixed schedule must be matched to the run length and to the image, and a half life that is too long ends far worse than greedy (27.6).

Candidate rules:
- Follow a target score curve: raise the temperature when the score is below the curve, lower it when above. The curve can be fitted from a good fixed schedule run.
- Steer by the acceptance fraction of worsening swaps (as in Lam and Delosme's adaptive schedule, from memory, to be checked).
- Cool when the score stops moving at the current temperature (equilibrium reached), which spends time only where the image is still changing.

To check first: what the periodic score costs on the GPU (the sorter already has a score kernel), and that the score alone is informative: while hot the score is high even though the large scale layout may be improving, so a score taken at a larger radius may be a better signal. Compare at equal attempted swaps against the fixed schedule, on at least two seeds and two run lengths, since adapting to the run length is the point.

## Subagent review (2026-12-02): confirmed findings

- Judge exploit, confirmed and fixed: `--reference` ignored the shape, so the pixels saved as one row in color order (nearest neighbor plus 2-opt tour of the 255 colors) scored 0.045 against 23.6 for the best real sort. The judge now requires the reference's shape and alpha positions.
- Bug, confirmed and fixed: `--cuda-swap-passes` above 1 broke the histogram, because later passes read stale colors from the records. Any earlier swap pass comparison made with records is invalid.
- A 64x64 grid of solid blocks (255 colors, block swaps annealed in numpy on an exact quadratic form, under a minute of one thread) scores 35.75 by the judge, better than 600 s of greedy sorting from noise (36.6). The agent's own run computed 33.7 (not judged). The blocks are only a starting layout, so check it against the no tiling rule.
- More annealing, three steps, 600 s: T 3e6 with half life 2e10 gives 23.67/23.57 (seeds 1/2, new best), half life 1e10 23.91, T 1e7 24.92, T 3e7 27.61.

## Subagent review: ideas not yet tested

Estimates are the agents' arithmetic, not measurements.

Starting layout and algorithms:
- Sort onward from the block layout with greedy and low temperature annealing. Compare with about 26 at 120 s from noise.
- Relabel whole colors on a finished sort: with `W_kl = 1_k' A 1_l` precomputed, an exact swap of two equal count colors costs O(255).
- Informed proposals: each pixel computes the color it wants, pair bucket (have A, want B) with (have B, want A). Breaks the unbiased invariant.
- Optimal transport steps: target `x - Ax/L`, assign all colors at once with exact counts (255 prices). Cheap first use: replace the Hilbert matching in tools/multires.py.
- Optimize region shapes (capacity constrained power diagram, or warp the block layout). First look at the color regions of the 23.6 image.

Judge:
- Multi scale score over several radii: the swap rule only needs a weighted target. First run the existing judge at r = 2, 8, 32, 128, 512 on saved outputs.
- The exact swap delta of the true score has a second term from `M = (I-K)'(I-K)`.
- Report grain (mean squared difference at distance 1 and 4) and the 99.9th percentile of the residual.
- Edge neutral window (local linear fit), after checking that the border band has a different residual.
- A score ladder per input (random, blocks, best known) instead of lower bounds, which are about 0.01 and useless.

Speed:
- Pairs of neighbors with `--cuda-block-pairing 2`, using both records of a 32 byte sector (estimate 1.3 to 1.45x, quality risk).
- Recompute totals every k steps, k from the swap rate (the stale record bug is now fixed).
- Match within a warp using `__shfl_sync`: many candidate partners per load.
- Exact 8x8 block sums updated by atomicAdd, box filtered and interpolated.
- Load only microbenchmark to see whether latency, TLB or DRAM rows limit the swap kernel.
- C++: drop the neighbor_counts load, share records, AVX-512 evaluation.

## Idea: compress pixel values while sorting (user's idea, 2026-12-02)

Fewer bytes per record should help, since the swap kernel does scattered loads and the vertical pass is DRAM bound. Many ways to analyze the image at the start and pick an encoding.

Lossless candidate for 8 byte records (from reading the code, not tried): the swap kernel only uses the neighbor average, which `get_neighbor_average` truncates to three uint16. So the vertical pass can do that division and store the average (6 bytes) plus a 16 bit palette index (2 bytes), for images with at most 65536 colors. The decisions should be identical, so the same seed should give a byte identical output, which is the test. Costs: a palette lookup per pixel in the swap kernel (255 colors fit in L1) and the division moving to the vertical pass. The border neighbor count is then also applied there.

Lossy options for images with more colors: color packed in 32 bits or less, a palette from clustering used only for swap decisions (the image keeps its exact colors), principal component axes fitted to the image's colors with fewer bits on the weak axes, block floating point averages. Measure the score at equal attempts first, then the speed.

Below 8 bytes is also of interest (user). Candidates, all arithmetic and untested: 6 bytes (average at 14+13+13 bits plus a byte index, awkward alignment), 4 bytes (average at 8 bits per channel plus a byte index, or 11+11+10 bits with the index in a separate array), 2 bytes (both the pixel and its average as palette indices, a very coarse average). All but the first are likely to change the score.

Caveat for all sizes: a scattered load fetches a whole 32 byte sector whatever the record size, so smaller records do not reduce the traffic of random pair loads. They shrink the vertical pass writes and the footprint (more L2 hits). To cut swap kernel sectors, smaller records need to be combined with using several records of a sector, as in the neighbor pair idea (4 byte records allow 8 per sector, with more correlated pairs).

**File format.** Files are still `.npy` (height x width x 4 uint16 CIELAB). Keeping it was decided because the format only matters for loading and saving, not for sorting. When alpha is dropped, decide whether the file becomes 3 channels. An earlier argument against palette indices (random table lookups) assumed a large table; with 255 colors it should stay in L1, to be measured.

## The test input is not noise (checked 2026-12-02)

The 4096x4096 palette input is `input/palette.png` (a 16x16 hand arranged palette of 255 distinct colors) tiled 256 times in each direction, not random pixels. Descriptions here of starting from "noise" mean this periodic tile. Its unsorted score (1834) is near the color variance, and random swaps destroy the period quickly, but no run has been compared against a shuffled version, so do that (`tools/shuffle_npy.py`) over several seeds before relying on it.

Other inputs worth having (user's points): all 16.7 million RGB colors fit exactly once in 4096x4096 (`tools/generate_input.py all-colors` writes them in a regular layout, so shuffle it first). Randomly generated colors depend strongly on the space they are drawn in: uniform linear light gives mostly bright colors after gamma encoding, unlike uniform sRGB tuples, and uniform CIELAB differs again. All colors once has no repeated colors, so it breaks every method that relies on a small palette (block layout, palette index records).

**Switched the benchmark input** (2026-12-02, `pixel-convert --all-colors`, unsorted score at radius 128: 4363.5) to all 16.7 million RGB colors, each once, shuffled with a fixed seed, at 4096x4096. It is generated on the fly, so no PNG needs to be stored (user). Afterwards redo the baselines (greedy, large to small, best annealing, two seeds) and the README graph, retune temperature and half life, and label older numbers as palette results. Do it after the block layout runs.

## Effect of video playback on benchmarks (2026-12-02)

Two 30 s rounds each, one sorter at a time. GPU attempts per second: 741/756 million without video, 702/691 with a video playing (about 7% slower). CPU one thread: 27.4/28.1 to 24.4/24.9 million (about 11% slower). gnome-shell runs on the RTX 4060 (47% SM in one snapshot). Do not take timed measurements while a video plays.

## Cheats the all colors input invites (untested)

- Construct the output directly (RGB cube along space filling curves into smooth gradients). Allowed under "anything goes", and a baseline to beat.
- Ignore the input and copy a prepared output, since the color set is known in advance. The judge accepts it; only counting all work in the time rules it out.

## Sorting onward from the 64x64 block layout (palette input, seed 1 only, stopped early for the input switch)

120 s: greedy 28.16, annealed 1e5 28.06, annealed 3e5 27.85 (half life 4e9). 600 s greedy 27.30. From the unsorted image greedy reaches about 41 at 120 s and 37 at 600 s, and three step annealing about 26 and 23.6. So a good starting layout helps greedy a lot, but did not beat the annealed runs from the unsorted image.

## Baselines on the all colors input (2026-12-02)

Radius 128 score, 600 s, `pixel-convert --all-colors`. Three step is 512 for 30 s, 256 for 60 s, 128 for 510 s. Annealed adds `--cuda-anneal-temperature 3000000 --cuda-anneal-half-life 20000000000` (tuned on the palette input) to the last stage.

| method | seed 1 | seed 2 |
| --- | --- | --- |
| greedy | 24.53 | 24.41 |
| three step | 17.08 | 17.06 |
| three step annealed | 18.06 | 18.14 |

Annealing hurts slightly here. Hypothesis, not tested: the temperature and half life do not suit this input. Sweep them.

## Annealing sweep on the all colors input (2026-12-02)

Seed 2, last stage only (radius 128, 510 s) from the saved image after the 512 and 256 stages.

| temperature | half life (attempted swaps) | score |
| --- | --- | --- |
| none | | 17.06 |
| 100,000 | 2e10 | 17.03 |
| 300,000 | 2e10 | 16.95 |
| 1,000,000 | 2e10 | 16.89 |
| 3,000,000 | 5e9 | 17.19 |
| 3,000,000 | 2e10 | 18.14 |

The palette input's temperature was too hot for this one. The best gain is about 1%, from one seed.

Proxy result, 2048x2048, radii 256/128/64, judged at 64, seed 2 (script: quarter attempts and half lives, stopped by attempts; each run about 2 to 2.3 minutes):

| temperature, full size half life | full size | proxy |
| --- | --- | --- |
| 1,000,000, 2e10 | 16.89 | 16.36 |
| 300,000, 2e10 | 16.95 | 16.21 |
| 100,000, 2e10 | 17.03 | 16.25 |
| none | 17.06 | 16.36 |
| 3,000,000, 5e9 | 17.19 | 16.21 |
| 3,000,000, 2e10 | 18.14 | 16.77 |
| greedy | 24.41 | 22.70 |

Seed 1 of the proxy, in the same row order: 16.22, 16.17, 16.25, 16.36, 16.08, 16.86, 22.48. The two proxy seeds differ by up to 0.9%. Both rank 3,000,000 with the short half life below no annealing (by 0.9 and 1.7%), while at full size seed 2 had it 0.8% above: possibly a size effect, but full size has only one seed.

Large differences carry over (greedy, the hottest setting). The settings within 1% do not keep their order. One seed each, so noise and a real size effect cannot be told apart from one seed.

Image size is part of the configuration (user, 2026-12-02): a different ranking at a small size is a result about that size. Tune at 1024, 2048 and 4096, see whether the best settings move smoothly with size, and fit that trend. Radius relative to image size and the cache fit both change with size.

## Idea: distance weighted kernel (user, 2026-12-02; later done as repeated box passes, `--passes`)

The 2023 OpenCL code (commit 86033e6) weighted neighbors by 1 / (distance squared + 1); today's sorters and judge use a flat square box. Weights keep the score meaningful when the radius covers the image. Options: cuFFT convolution (any weights, cost nearly independent of size; unmeasured), sum or repetition of box blurs (cheap, approximate), NPP nppiFilterBorder (direct, too slow at radius 128). Thrust and CUB have no convolution. The judge must change with it, so all baselines would need redoing. cuFFT may well be slower than our own implementation (user): it is general purpose, and we know things it cannot use, such as a fixed symmetric real kernel, uint16 input, that only a truncated average is needed, that stale or approximate results are acceptable, and that few pixels change per step late in a run. Measure cuFFT as the baseline to beat.

## Small images are a goal too (user, 2026-12-02)

The user's personal goal is highly sorted camera frames at 60 FPS, and 1024x1024 and 512x512 are interesting in themselves. Hypothesis (user): most optimizations that work small also work large, so experiment at about 10 s per run and confirm winners large. Next: the proxy settings at 1024 and 512, and the GPU's attempt rate at those sizes. Live use is another regime: about 48 attempts per pixel per frame at 512x512 (at 760 M attempts/s) against about 27,000 in the 600 s benchmark, and it can start from the previous frame's result.

Plan for the small color sets (user's idea of every Nth color): interleave the channel bits (green, red, blue, highest first), take every Nth value in that order, and stretch each channel's levels to 0..255. Taking every Nth #RRGGBB number directly would only thin out blue. The 4096 file must stay byte identical; the 2048 proxy image will change. Then measure attempt rate and time to plateau at 128, 256, 512 and 1024, and pick a screening size that is still short of the plateau at 10 s. The generator and benchmarks only support power of two dimensions (user agreed); the sorters keep accepting any size.

To measure (user, 2026-12-02): the cost of the swap counter's atomicAdd (one per warp with a swap, all on one address). A/B with and without it, same seed and attempts, outputs must be byte identical, early (many swaps) and late (few) in a run, plus ncu. In the same session: the __syncthreads in horizontal_pass, and the blocking cudaMemcpy of the counter after every step (GPU idle between steps; likely small at 4096, possibly dominant at 128), at a large and a small size.

Result for the atomic (2026-12-02): no measurable cost. 8e9 attempts, three runs each, with / without: 4096 early 10.4, 10.7, 10.7 / 10.5, 10.7, 10.7 s; late 10.5, 10.6, 10.6 for both; 512 late 4.3 s for both. Outputs byte identical. Also seen: 512x512 runs 1.9 G attempts/s against 0.76 at 4096 (cache fit is the guess, not confirmed), about 70 us per step.

Result for the per step counter read (2026-12-02): it left the GPU idle between short steps. Reading it every 64 steps instead gave, three runs each: 4096 (8e9 attempts) unchanged at 10.8 to 11.0 s; 512 (8e9 attempts) 4.5 to 4.0 s (1.13x); 128 (3e9 attempts) 12.7 to 8.6 s (1.48x). Outputs byte identical. Implemented as one read per 2^23 attempts, which is every step at 4096; the score buffer is now separate. The __syncthreads in horizontal_pass are not measured yet.

Implemented 2026-12-03 as `pixel-convert --colors width height output.npy`. It replaces `--quarter-colors`, whose 2048 image (commit b07c168) the proxy tables above used; the new 2048 image differs.

## Is the GPU fully used? (user, 2026-12-03)

No single part is the limit everywhere, but power is: a 4096 run draws 41 to 42 W of an enforced 42 W, SM clock about 1.4 of 3.1 GHz max, SW power cap active 99 to 100% of the time (`nvidia-smi dmon -s pucvt`). The laptop is on power saver; whether that sets the 42 W is not checked.

`ncu --set full`, one step each (clock control gives 1.9 GHz there, so not the real run's clock):

| kernel | 4096: time, DRAM, SM issue | 512: time, DRAM, SM issue |
| --- | --- | --- |
| swap | 9.2 ms, 30%, 6% | 35 us, 53% (L2 54%, L1 69%), 24% |
| vertical pass | 3.0 ms, 91%, 7% | 41 us, 45%, 12%, some SMs idle (16 blocks for 24 SMs) |
| horizontal pass | 1.1 ms, 90%, 29% | 25 us, 38%, 43% |

At 4096 the box passes are DRAM bandwidth bound. The swap kernel (70% of a step) uses neither bandwidth nor arithmetic: it already has the maximum resident warps, and they wait on scattered loads. To try: several pairs per thread with all loads issued before any decision, for more misses in flight (may be capped elsewhere, e.g. TLB or L1 miss queue, not measured). At 512 the vertical pass launches too few blocks to occupy all SMs: try shorter chunks. Under the power cap any extra activity may lower the clock, so judge every change by wall time.

## Size sweep: greedy, radius side/32, evenly thinned colors (2026-12-03, seed 1)

Score by attempts per pixel (RTX 4060 Laptop, seconds in brackets):

| per pixel | 128 | 256 | 512 | 1024 |
| --- | --- | --- | --- | --- |
| 30 | 674 | 670 | 677 | 668 |
| 300 | 162 | 160 | 164 | 160 |
| 3,000 | 49.6 (0.2) | 50.6 (0.2) | 51.9 (0.3) | 50.6 (1.1) |
| 10,000 | 34.2 (0.5) | 34.3 (0.6) | 34.1 (1.1) | 33.9 (3.7) |
| 30,000 | 28.7 (1.4) | 27.3 (1.7) | 26.0 (3.2) | 26.8 (12) |
| 100,000 | 26.8 (4.6) | 23.9 (6.2) | 21.9 (12) | |
| 300,000 | 26.0 (14) | 22.9 (19) | 20.3 (37) | |

Up to about 10,000 attempts per pixel the curves collapse onto one another, which supports screening at small sizes. They separate later, as small images level off higher. 512x512 at about 10 s (80,000 per pixel) is still improving: use it for screening.

## Annealing screen at 512x512 (2026-12-03)

Radius 16, 80,000 attempts per pixel (about 10 s), annealed from unsorted at one radius, two seeds. Data: `results/runs.jsonl`. Radius 16 score (seed 1 / 2); half life in attempts per pixel:

| temperature | 1,000 | 3,000 | 10,000 | 30,000 |
| --- | --- | --- | --- | --- |
| 300,000 | 21.5 / 21.5 | | 15.9 / 16.4 (at 10,000) | |
| 1,000,000 | 15.8 / 16.6 | 13.7 / 13.6 | 14.4 / 13.5 | 41.8 / 41.7 |
| 3,000,000 | 13.6 / 14.0 | 15.8 / 16.1 | 20.0 / 21.5 | 105 / 107 |
| 10,000,000 | | 19.2 / 20.5 | 27.4 / 27.3 | 306 / 306 |

Without annealing: 22.4 / 23.0. Temperature 100,000 is the same as none. So annealing lowers the score by about 40% here, against 1% in the full size sweep, which only annealed the last stage after the large radius stages. Not yet known whether single radius annealing from unsorted gives the same gain at full size: next.

Confirmed at full size (seed 2, one run): radius 128 only, from unsorted, 27,000 attempts per pixel (598 s), temperature 1,000,000, half life 3,000 attempts per pixel: 15.99, the best so far (previous 16.89; three step 17.06). The other two full size schedules were stopped in favour of screening small.

Finer grid at 512 (seeds 1 and 2, radius 16 score):

| temperature \ half life per pixel | 1,000 | 2,000 | 4,000 | 7,000 |
| --- | --- | --- | --- | --- |
| 500,000 | 20.3 / 19.3 | 18.3 / 17.8 | 15.9 / 15.8 | 14.2 / 15.1 |
| 1,000,000 | 15.8 / 16.7 | 14.0 / 14.4 | 13.2 / 13.1 | 13.4 / 12.7 |
| 2,000,000 | 13.1 / 14.0 | 13.0 / 13.6 | 13.7 / 14.6 | 15.3 / 16.7 |
| 3,000,000 | 13.6 / 14.0 | 14.7 / 15.5 | 16.5 / 16.5 | 17.6 / 17.8 |

A ridge of near equal settings bottoms out around 13.0 to 13.2: exponential cooling seems tuned out here (seed spread up to 8%). Hotter wants shorter half lives. Hypothesis: only a band of temperatures matters, and time spent in it decides. Test: hold one temperature, then quench greedily, to locate the band, and then cool slowly through just that band.

Band test (2026-12-03, negative). Holding one temperature for 60,000 attempts per pixel then quenching greedily for 20,000 was best at 200,000 to 400,000 (14.7 to 16.2; 50,000: 21.5; 1,400,000: 20.5). But cooling slowly through that band (start 400,000 to 1,000,000, end 50,000 to 150,000 over 70,000 per pixel, then 10,000 greedy) scored 15.1 to 18.2, worse than exponential cooling to near zero (13.0), and better the lower it ended. So the band hypothesis is wrong; the long cold stretch of the exponential schedule seems to matter (not tested directly). Next: other curve shapes, which need a sorter option.

Autotuner: held off (user and agent agree, 2026-12-03). Tables (`tools/results_table.py`) are enough for two or three settings; reconsider at five or six interacting ones. Gap: `tools/experiment.py` cannot yet record multi stage (chained) runs.

Radius stages before annealing (512, 2026-12-03, negative): a first stage at radius 32 or 64 (2,000 to 15,000 of 80,000 attempts per pixel, greedy or annealed), then annealed radius 16, judged at 16. Radius 32 first: 13.8 to 14.9; radius 64 first: 16.6 to 17.5; radius 16 only: 13.0. Already the shortest radius 64 stage does the damage. Guess, not checked on images: its large layout survives the later annealing.

## Experiment records for autotuning (user, 2026-12-03)

`tools/experiment.py` runs one config and appends config, score, time and commit hash to `results/runs.jsonl`, which an autotuner (for example Kernel Tuner) can read; a record is stale if `git diff <commit> -- src CMakeLists.txt` shows relevant changes (the runner refuses uncommitted code). Lines marked backfilled were imported from the screen above without times.

## Idea: other acceptance and cooling curves (prompted by the user, 2026-12-02, not tried)

The current rule accepts a swap that is worse by d with probability exp(-d / temperature) (Metropolis, drawn as a random threshold). Nothing known to us says that is best for a run of limited length. Try: heat bath (logistic) acceptance, threshold accepting (hard cutoff at the temperature), a curve fitted to data, and cooling shapes other than exponential halving.

## Kernel Tuner (user's suggestion, looked up 2026-12-02, search summaries only)

https://kerneltuner.github.io/kernel_tuner/stable tunes GPU kernels with search strategies including Bayesian optimization (https://arxiv.org/abs/2111.14991, reported better than its other strategies), simulated annealing, genetic algorithm, differential evolution, basin hopping and random sampling. Two uses: (a) compile time and launch parameters of the swap and box kernels for speed, its intended job; (b) the schedule (switch times, radii, temperature, half life) with the judge score as the objective, which needs it to accept a custom cost function (not verified). Each (b) evaluation takes 600 s, about 60 per 10 hours, so fix seed, use few parameters, and check that optima found on shorter runs transfer before relying on them.

## Idea: scaled down proxy runs for tuning (2026-12-02, to test right after the annealing sweep)

2048x2048 with an evenly spread quarter of the colors, shuffled; radii halved (256, 128, 64); attempted swaps and half life a quarter; temperature unchanged (assumed). Each run should take about 2.5 minutes. It is a good proxy only if it ranks the methods in the same order as full size: greedy, three step, and the annealing settings of the sweep. Stop by attempted swaps, not time. A 1024x1024 version is the next step if that works.

## Older queue (box score; revisit what still applies)

1. Done: nvcc warnings as errors (the code was already clean), compute-sanitizer memcheck and racecheck found nothing, ASan and UBSan step in CI.
2. Sort onward from the block layout (greedy and annealed, 120 s and 600 s, two seeds).
3. 8 byte records (average plus palette index), checked for byte identical output.
3b. Multithreaded C++ sorter; graph lines "CPU, 1 thread" and "CPU, all 24 threads"; then large to small and annealing in C++.
4. Speed ideas: block pairing 2, then totals every k steps, then warp matching.
5. Judge: several radii on saved outputs, grain measures.
6. Feedback controlled temperature.
7. Done 2026-12-04: alpha is dropped at input, see "Removing alpha support".

## Planned investigations (as of 2026-12-02)

None of these have results yet. Expected effects are guesses.

**Large to small radius (do first):** several seeds, shorter radius 512 stage, 512, 256, 128, with annealing, and on top of multiresolution.

**Multiresolution settings.** The current values are first guesses: shrink factor 4, one small level, 5e10 small-image swaps, small-image temperature 1.6e7 (carried over from a full-size sweep at radius 100), greedy refinement. Vary one at a time: factors 2, 4, 8, 16, then temperature and swap count, then more levels. Screen with short refinements over several seeds, confirm winners at full length.

**Why layout matters** (tests the explanation of the radius schedule result):
- Run multiresolution with several small-image seeds. Does the final score follow the small image's score?

**Compare against published methods (do early).** Run a blur-and-reassign sorter in the style of (Parallel) Linear Assignment Sorting, radius shrinking from large to small, on the same 4096x4096 image and score it with the judge. Until then it is unknown whether the swap sorter is good compared with published work.

**Keep the C++ sorter competitive**, so that the CUDA speedup claim is fair. It is single threaded: give it all cores (disjoint pairs and parallel box sums, as the CUDA sorter does) and the same winning strategies (large to small radius, annealing), then compare time to reach the same score on 4096x4096, reporting one core and all cores separately. It should be optimized down to the assembly: profile first (`perf`), then read the hot loops' assembly, and vectorize (SIMD) the swap evaluation and box sums.

**Redo the README graph** (`media/progress.svg`, still 1080x2340 at radius 100) on 4096x4096 at radius 128. Recompute both dashed lines: the unsorted score of that image, and a new target taken from a 10 minute run of the best method, with a margin that allows for seed spread (the old 107 must not be carried over). Also check why the CPU line is straight on log-log axes (about score proportional to t^-0.6): hypothesis, it is still in the coarsening stage that the CUDA sorter leaves before its first frame. Test by saving early CUDA frames and plotting both against attempted swaps.

**Savestates (to ponder, also called checkpoints).** Keep partially sorted images (committed or not) so experiments can skip the early phase. Main risk, raised by the repo owner: conclusions could differ a lot from runs that start from noise. The layout is mostly settled early and hard to change later, so a savestate fixes it, and methods get compared only on how they refine that one layout. If used: several savestates from different seeds, only for late-phase changes (kernel speed, final-radius settings), and confirm winners from noise. An exact savestate also needs the seed and attempt count that produced it, which are enough to regenerate it with the same binary.

**SIMD in the C++ sorter**, preferably by writing loops that autovectorize. The new vertical pass uses AVX-512 `vpaddq`/`vpsubq`. Next: 32-bit sums (twice the width and half the memory; with CIELAB values they fit up to a radius of about 220), and evaluating batches of disjoint pairs with stale sums so swap evaluation can vectorize (this changes behavior, so compare score per attempt too).

**Whole-color exchanges** (idea from the repo owner): swap all instances of one color with another in one move. The histogram stays only if the counts match, so otherwise exchange as many positions as the rarer color has. Groups of similar colors may work better than exact colors. A move changes averages over large areas, so it needs exact rescoring. First test: on a small finished sort, try a few thousand such exchanges and count how many lower the score. Possibly related (from memory, not checked): alpha-beta swap moves in graph cuts.

Research on this (2026-12-02, by a subagent; nothing found that matches it, which is not proof of novelty):
- [Boykov, Veksler, Zabih](https://www.csd.uwo.ca/~yboykov/Papers/pami01.pdf) (parts read): alpha-beta swap does not preserve label counts. [Lim, Jung, Kohli](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/11/ljk_pami2014.pdf) (abstract read) add count constraints through a Lagrangian dual. The subagent's analysis: the judge's binary move is not submodular, so graph cuts don't apply directly.
- [Geometric cluster algorithm](https://arxiv.org/abs/cond-mat/0412744) (mostly read): exchanges positions, so counts stay exact, but loses efficiency when clusters grow large, which is likely with dense long-range interactions.
- [Large neighborhood search for quadratic assignment](https://pubsonline.informs.org/doi/10.1287/ijoc.1060.0201) (snippet): multi-item exchanges beat pairs.

Proposed move to test (the subagent's derivation, not verified): take a group of similar colors and exactly the positions they occupy; compute `h = (I-K)^T (I-K) x`; sort positions by `-h.d` and colors by their projection on an axis `d`, and match by rank (damped, for example only a random fraction of the group); keep it only if the exact score drops. Test on a stalled greedy result at 1024x1024 first, with group sizes and fractions, against continued pair swaps.

**Formal proofs in Lean** (idea from the repo owner). Everything so far is empirical, but simpler cases may be provable. Candidates, smallest first, none attempted:
- Exchanging two pixels `p1, p2` with averages `a1, a2` held fixed changes the squared distance to the averages by `2 (p1 - p2).(a1 - a2)`, so the swap rule is exact for that surrogate. It is not exact for the judge, whose averages move; a small counterexample is worth stating too.
- A greedy sorter that only accepts strict decreases of the true score terminates (finitely many arrangements). This does not cover the current rule with stale or moving averages, where termination is open.
- The Feistel permutation with cycle walking is a bijection, so the pairs of one pass are disjoint and the histogram is kept without locks.
- The 32-bit neighbor totals cannot overflow within the accepted radii.
- Harder and more interesting: a lower bound on the score for a given histogram, which would say how far from optimal the best runs are. Start with two colors in one dimension.
- Very hard: proving how to tune temperature and radius schedules. Known theory (from memory, check before relying on it): Hajek, "Cooling schedules for optimal annealing" (1988), shows logarithmic cooling reaches a global optimum if its constant is at least the depth of the worst local minimum, which says nothing about the best schedule for a few minutes of run time. A reachable start would be optimal schedules for a tiny exact case, computed numerically from the Markov chain before attempting any proof.

**Is it NP-hard?** (suspicion of the repo owner, unproven). The objective is a quadratic function minimized over permutations, a special case of quadratic assignment. Quadratic assignment being NP-hard says nothing about this special case, which needs its own reduction with the box kernel on a grid and arbitrary colors as input. With only two colors an instance is just width, height, radius and a count, polynomially many per image size, so by Mahaney's theorem (from memory) that case cannot be NP-hard unless P = NP. Hardness would have to come from the variety of colors, so a reduction from a number partitioning problem is the first thing to try.

**Curve fitting instead of guessing values** (suggested by the repo owner). Schedule settings (stage lengths, temperature, half life) are guessed so far.
- Record score against attempted swaps for each stage and fit `floor + a * t^-b` (compare other forms by their residuals and by predicting held out later points).
- Choose when to shrink the radius from curves of the final-radius score: switch where staying lowers it more slowly than switching would. The score at the current radius is not the right signal.
- Fit score against one setting from a few runs (a parabola in log temperature gives the best temperature), then run the predicted best to check it. With seed spread, report the uncertainty of the optimum, not only its value.

**Judge and sorter objective.** The scoring function may be changed freely.
- Several radii scored together (try first).
- Kernel weights falling off with distance (Gaussian-like, by repeated box passes), round and diamond shapes.
- Color space: Oklab first. Neighbor averaging in linear light. Observed earlier by the repo owner: comparing colors directly in RGB gave ugly blobs in the sorted images, while CIELAB looks much more correct. Whether another space is perceptibly better than CIELAB is unknown.
- Color difference: unsquared distance, CIEDE2000.
- Sorter and judge need not use the same objective.

Scores from different metrics are not comparable: compare the images side by side, and score every output with each metric. The histogram check stays.

**Other:** time to reach within some margin of a target set by a long run of the best method (the margin must allow for about 9% seed spread), annealing schedules matched to the time budget, further kernel speedups.

## Annealing schedules carry over between image sizes (2026-12-03)

Design: six schedules (T0 : half life in attempts per pixel), radius side/32, 80,000 attempts per pixel, seeds 1 and 2, evenly thinned color sets. Runs are in `results/runs.jsonl`. Mean score:

| schedule | 256x256 | 512x512 | 1024x1024 |
| --- | --- | --- | --- |
| 5e5 : 4000 | 16.28 | 15.85 | 14.96 |
| 1e6 : 2000 | 14.88 | 14.20 | 13.28 |
| 1e6 : 4000 | **14.25** | **13.15** | 12.51 |
| 1e6 : 7000 | **14.30** | **13.05** | **12.50** |
| 2e6 : 2000 | **14.34** | **13.28** | **12.29** |
| 3e6 : 1000 | 15.08 | 13.80 | 12.52 |

The same three schedules lead at every size (3e6 : 1000 ties them at 1024) and the same one is last, so schedules can be screened with 10 s runs at 512. Differences among the leaders are within the seed spread. Not checked above 1024.

## Oklab looks smoother than CIELAB (2026-12-03)

The user's judgement of the three color space images in the README: the Oklab one looks by far the smoothest. The sorters and the judge use CIELAB. To try: sort and judge in Oklab at 512x512 and compare the images by eye, since scores in different color spaces are not comparable. Guess, not tested: CIELAB's known unevenness, notably in the blues, is why.

## The sorters and the judge now use Oklab (2026-12-03)

The user judged the Oklab sorted image better looking than the CIELAB one, and 10 s runs on the 512x512 colors (radius 16) agree: the CIELAB result has visible grain that the Oklab and RGB ones mostly lack. So `.npy` files now hold Oklab as `(value + 0.5) * 30000`, lossless for all 2^24 colors (20000 loses 9). The score is the mean squared Oklab difference with lightness running from 0 to 100.

**Every score and annealing temperature above this section is CIELAB** and cannot be compared with later ones. The last CIELAB commit is f918412. Records from before the switch were purged from `results/runs.jsonl`. The CIELAB size and schedule mappings are assumed to hold for Oklab, which is not checked.

## Oklab: annealing screen, convergence and cross scores (2026-12-03)

512x512, radius 16. Screen at 80,000 attempts per pixel (about 10 s), runs in `results/runs.jsonl`: greedy 3.49; best region T 2e6 to 3e6 with half life 2000 to 5000 attempts per pixel, 2.17 to 2.21.

Time to get within x% of the run's own final score, 60 s runs (CIELAB / Oklab), one run each:

| sorter | 10% | 5% | 1% |
| --- | --- | --- | --- |
| CPU | 42.7 / 41.7 s | 50.9 / 49.3 s | 58.0 / 57.5 s |
| CUDA greedy | 13.2 / 8.7 s | 24.8 / 16.4 s | 47.2 / 40.6 s |
| CUDA annealed | 25.8 / 23.3 s | 31.0 / 28.1 s | 45.8 / 43.2 s |

Greedy settles somewhat sooner in Oklab (why is not known). The annealed times follow the schedule, which differs between the two.

The same three images (10 s greedy, sorted in each space) scored with every ruler, mean squared difference from the radius 16 average:

| sorted in | RGB | CIELAB | Oklab x100 |
| --- | --- | --- | --- |
| RGB | 152 | 45.3 | 5.71 |
| CIELAB | 222 | 22.3 | 5.17 |
| Oklab | 221 | 33.9 | 3.54 |

Each wins under its own ruler, so scores cannot say which looks best; that is an aesthetic choice.

## Literature: perceptual scores and dithering (2026-12-03)

- **S-CIELAB** (Zhang and Wandell 1996) filters opponent color channels with sums of Gaussians before taking a CIELAB difference. Secondary source for the parameters: https://site.uottawa.ca/~edubois/mdsp/colsp/mdsp_web_colsp_sCIELAB_cont_dom.m (spreads in degrees of visual angle, `exp(-x^2/s^2)`; luminance weights 0.921, 0.105, -0.108 with spreads 0.0283, 0.133, 4.336; red-green 0.531, 0.330 with 0.0392, 0.494; blue-yellow 0.488, 0.371 with 0.0536, 0.386). It does not give the opponent matrix. Luminance keeps much finer detail than color, so color grain is hidden more readily than lightness grain.
- **Direct binary search** halftoning (Analoui and Allebach 1992; color: Agar and Allebach 2005) lowers the energy of an eye-filtered error by toggling and swapping pixels. There is GPU work (Koge, Ito, Nakano 2014).
- **FLIP** (NVIDIA 2020) is a newer filtered-opponent-space difference; its default viewing setup is a 0.7 m wide 4K screen seen from 0.7 m.
- These compare against a target image, and we have none.

**Our sorter is already an approximate direct binary search** (my derivation, not tested). The score is `sum |p * I|^2` with the filter `p = delta - box`. For any such filter, swapping pixels i and j with `d = I_j - I_i` changes it exactly by

    2 d . (c[i] - c[j]) + 2 |d|^2 (a(0) - a(i - j))

where `a` is the autocorrelation of p and `c = a * I`. The swap kernel's rule is this with `c` replaced by `I - average` and `a` by a delta. So another eye model only changes which convolution is recomputed each step.

**What a score chooses.** The color set is fixed, so total power over spatial frequencies is fixed (Parseval, per channel), and `sum |p * I|^2` weighs each frequency by `|P(f)|^2`. Sorting moves color variation into the cheap frequencies. Wanting dithering means making very low and very high frequencies cheap and the middle ones expensive.

## Slower cooling in longer runs hurts (2026-12-03)

Design: Oklab, 512x512, radius 16, T0 3e6. Attempts per pixel and half life per pixel, mean of seeds 1 and 2: 80k/4k 2.18, 160k/8k 2.26, 320k/16k 2.25, 480k/24k 2.32, and 480k/4k **2.01**. Records in `results/runs.jsonl`.

Longer runs help only if the half life stays short, so the extra time is a near greedy tail. The 60 s annealed line in the README (2.4) used a stretched schedule. Explained on 2026-12-05, see "Why slow cooling hurt: the starting temperature".

## Prototype: dithering and target pictures by swapping (2026-12-03)

Design: on a 512x512 torus, lower `sum_f price(f) |I(f) - T(f)|^2` in Oklab by greedy swaps, with the filtered image from cuFFT each step and the exact change formula from the literature section above. Colors from `pixel-convert --colors 512 512`, 30,000 steps (under 3 s). Code: commit 17612fc, `tools/spectral_prototype.cu`, run as `spectral in.raw out.raw 30000 w sigma_small sigma_large [target.raw]`, price `(1 - G_large)^2 (w + G_small^2)` (G a Gaussian low-pass, sigma_large 0 meaning no high-pass).

- No target, sigma_large 8: `1 0 8` (no dithering), `0.05 1.5 8` and `0.05 3 8` give very smooth gradients under fine grain, with larger structures the more dithering is allowed.
- Target `input/elephant.png`: pricing every frequency alike (`1 0 0`) gives a recognizable but very speckled picture; the eye price (`0.02 1.5 0`) gives a much cleaner one. Colors stay wrong in both, because every color is used exactly once, so the average color is fixed.

These are looks to choose between, not comparable scores.

## Chizhov et al. 2022, "Perceptual error optimization for Monte Carlo rendering" (read 2026-12-03)

https://arxiv.org/abs/2012.02344 (supplement section 3 is the useful part).

- Their error is `||g * (Q - I)||^2`; the "horizontal" variant permutes pixels, as we do. They only swap neighbors, because of a rendering assumption that does not apply to us.
- Their swap formula (supplement eq. 26 and 27, after Analoui and Allebach) matches the one derived above, which confirms it.
- `C = autocorrelation(g) * error` can be updated after each accepted swap by adding `delta * C_gg` around both pixels (eq. 33), with correction terms for several swaps at once (eq. 34 to 50). That costs by accepted swaps times kernel size, not image size, so late in a run, when few swaps are accepted, it could beat recomputing.
- A 3x3 binomial Gaussian performs on par with established halftoning eye models in their comparison. The Gaussian's width stands for viewing distance.
- Color: they weigh each channel's error separately.
- Edges: they discuss reflecting and wrapping boundaries.

## Shorter half lives do not help (2026-12-03)

Oklab, 512x512, 80,000 attempts per pixel, seeds 1 / 2. T0 3e6 with half life 500, 1000, 1500 attempts per pixel: 2.61/2.45, 2.34/2.27, 2.20/2.28. T0 1e7: 2.14/2.36, 2.36/2.62, 2.54/2.70. Nothing beats the 2.18 of T0 3e6 with half life 4000 beyond the seed spread: keep that as the 10 s setting.

## The user's preference between the prototype looks (2026-12-03)

`coarse_dither` (`0.05 3 8`) looks best, `dither` (`0.05 1.5 8`) okay, `flat` (`1 0 8`) worst. `elephant_eye` looks much better than `elephant_exact`. So the score to move to is a dithering one. 1024x1024 versions use `0.05 s 16` (composition scaled with the image, grain kept the same in pixels).

## Prototype runs had not converged, worst at narrow blurs (2026-12-03)

1024x1024, `0.05 s 16`. Fine grain (RMS after removing a sigma 4 blur, L channel) at 10k / 30k / 100k steps: s=1: 16.5 / 5.2 / 2.3; s=1.5: 3.8 / 2.5 / 1.8. So s=1 looked very noisy next to s=1.5 at 30k mainly because it was far from done. Not an integer effect: s = 0.99, 1, 1.01 at 30k give 5.45, 5.17, 4.76. Why narrow blurs converge slower is not known.

## Prototype with very wide blurs (2026-12-03)

1024x1024, `0.05 s 16`, 100,000 steps (not converged: blur 1 to 2.5 lose another 16 to 21% of grain by 200,000). Grain RMS (L) 5.5 at s=0.5, 2.3 at 1, 1.5 at 3, 1.2 at 16, 64 and 128. s=64 and 128 give many small color patches, like the flat score, and look nearly identical to each other; s=16 is in between. Expected: once the eye blur is as wide as the 16 px high-pass, little is left that counts as visible, and the flat charge w dominates.

## Speckled spots at blur 0.5, and convergence of the others (2026-12-03)

Same prototype settings. At s=0.5 the image had speckled patches between smooth areas at 100k steps; at 400k most are gone and grain RMS (L) fell from 5.5 to 2.2, so they were mainly unfinished sorting (faint patches remain). All of s=1 to 5 lost 12 to 21% of grain from 100k to 200k steps: none had converged at 100k, and 200k is unverified.

## Measuring patch size (2026-12-03)

Typical wave width = power / (power-weighted radial frequency) from the 2D FFT of the Oklab channels (mean removed), only waves wider than 16 px so grain is ignored. Prototype images, 1024x1024, 100k steps, one run each: s=0.5: 310 px (337 at 400k), 1: 396, 1.5: 449, 2: 543, 2.5: 542, 3: 596, 3.5: 569, 4: 632, 4.5: 605, 5: 575, 16: 430, 64: 225, 128: 229. Matches what the eye sees for 1 and 128; the peak is broad (2 to 5), not at 2 to 3, and differences inside it are probably noise (guess: only about two waves fit across the image, one seed). Cause unexplained.

## Which prototype blur is best for a time budget (2026-12-03)

512x512, `./spectral in out STEPS 0.05 BLUR 8`, STEPS 3000 / 10000 / 30000 / 100000 (about 0.4 / 0.9 / 2.7 / 8.7 s including start-up), two input shuffles. Wave width as above; grain = RMS of L after removing a sigma 4 blur. Means of the two:

| blur | width at 0.4 / 0.9 / 2.7 / 8.7 s | grain at 0.4 / 0.9 / 2.7 / 8.7 s |
| --- | --- | --- |
| 0.5 | 110 / 129 / 159 / 168 | 16.3 / 14.6 / 8.9 / 4.4 |
| 1 | 135 / 184 / 200 / 210 | 16.6 / 11.3 / 3.6 / 2.2 |
| 2 | 223 / 255 / 254 / 251 | 5.0 / 3.2 / 2.2 / 1.5 |
| 3 | 235 / 243 / 254 / 263 | 4.3 / 2.8 / 1.9 / 1.4 |
| 5 | 220 / 231 / 234 / 235 | 3.9 / 2.6 / 1.8 / 1.2 |
| 8 | 224 / 232 / 235 / 238 | 3.8 / 2.6 / 1.8 / 1.2 |
| 12 | 193 / 205 / 211 / 216 | 3.8 / 2.6 / 1.8 / 1.2 |
| 16 | 136 / 158 / 174 / 186 | 3.9 / 2.6 / 1.8 / 1.3 |

Blur 2 to 8 is at or near the best on both numbers at every budget: in this prototype the best blur did NOT depend on the time budget. Narrow blurs are far slower. Wave width is nearly final within 1 s for blur 2 to 8 while grain keeps falling, so width alone cannot tell a short run from a long one.

## Prior work on this approach (2026-12-03, a few searches, not exhaustive)

- Domain size as 2*pi over the first moment of the structure factor is standard in phase separation physics (for example arXiv 1808.07698, cond-mat/0006319). Our wave width is the same idea, so the measure itself is not new.
- Barthel et al. 2022/2023 (arXiv 2205.04255): Distance Preservation Quality, an eye-free quality measure for sorted grids validated with user studies; their sorters (LAS, FLAS) shrink a filter radius over the run. Read only partly (HTML, parts as a summary). Worth computing on our images.
- Anytime algorithm configuration studies tune parameters per time budget (for example arXiv 2106.06304, 2403.06568).
- Not found: using a patch size measure to pick the blur of a perceptual swap score for a time budget. Not finding it does not show it is new.

## Distance Preservation Quality on the prototype images (2026-12-03)

DPQ_p (Barthel et al., eq. 12, mean-in-tie variant, higher is better), estimated from random query pixels (200 at 512, 60 at 1024; sampling spread not measured), wrapped 2D distance, Oklab. Code: tools/dpq_prototype.py in commit 8bf6066.

| image | DPQ_2 | DPQ_16 |
| --- | --- | --- |
| shuffled | 0.000 | 0.005 |
| 512 blur 3, 0.4 s / 9 s | 0.343 / 0.433 | 0.701 / 0.875 |
| 1024 blur 0.5, 100k / 400k | 0.229 / 0.284 | 0.609 / 0.792 |
| 1024 blur 1 / 3 / 16 / 64 / 128 | 0.355 / 0.540 / 0.387 / 0.211 / 0.215 | 0.805 / 0.885 / 0.879 / 0.795 / 0.800 |

Both agree with every preference the user has stated about these images (9 s over 0.4 s, 400k over 100k, 3 over 64 and 128). DPQ_2 separates them more. The paper validated p=16; preferring p=2 here is chosen after seeing the numbers. Open check: both rank blur 16 above blur 1.

## DPQ fails the blur 1 against blur 16 check (2026-12-03)

The user prefers blur_1 over blur_16 (1024, 100k steps) because blur_16 has banding. DPQ_2 (0.355 vs 0.387), DPQ_16 (0.805 vs 0.879), wave width (396 vs 430 px) and grain RMS (2.3 vs 1.2) all say the opposite. None of them sees banding, so there is no single eye-free score yet.

## Where the search for a looks measure stands (2026-12-03, pick up here later)

What the user said about prototype images (the only ground truth):

- Dithered beats flat (box-like) scoring; blur 3 ("coarse_dither") beats blur 1.5.
- Elephant target: the eye-matched version beats the exact one.
- Large sections of a color are good, many small patches (blur 64, 128) are not.
- More finished runs are better: blur_0.5_400k over blur_0.5, blur 3 at 9 s over 0.4 s.
- blur_1 over blur_16, because blur_16 has banding.
- Blurs 1 to 5 are hard to tell apart.

Tried as a single eye-free score: wave width, grain RMS, DPQ_2 and DPQ_16 (sections above). Each matches some preferences; all four rank blur_16 over blur_1. None sees banding. Open ideas: a banding measure (unevenness of the color gradient in smooth areas); any candidate must get every pair above right, then predict new pairs the user has not seen.

Decision (user): optimize the blur 3 score for now and leave the looks measure for later.

## Plan: blur 3 score (2026-12-03)

Score of an image I, per Oklab channel: with G_s a Gaussian of sigma s and H = identity - G_16 (removes broad gradients), score = mean of 0.05 (H I)^2 + (G_3 H I)^2. Edges are mirrored (decision: no wrap-around, and the filters stay symmetric so the swap formula stays valid).

1. Add the score to `score.{h,cpp}` and `judge` (exact, separable, CPU), next to the box score.
2. CUDA sorter: done (FFTs, see "Blur sorter" sections below).
3. Tune: done for the swap fraction (constant 0.3); annealing doesn't help. Pairing not tried.
4. Speed: done for padding and the coarse grid (about 10x at 4096x4096 together with the fraction). Open: a cuFFT-free separable filter on the coarse grid, and reusing the sorter and its FFT plans between camera frames.
5. Next: --blur in the demo, README, then a CPU sorter. The box score stays selectable (it gives the cell style).

## Wanted second style: hard-edged cells (user, 2026-12-03, not started)

The user wants, as a selectable objective, the look of their desktop background: hard edges between sorted colors. Measured on that image (3440x1440, kept out of the repo): only 255 distinct colors, 89.2% of neighboring pixels identical, 9.2% differ by 10+ levels, under 2% in between. It reads as flat, rounded, elongated cells of one color each, in a smooth overall layout, with grainy transition bands a few to some tens of pixels wide at part of the boundaries.

Ideas, untested: (1) With 255 repeated colors flat cells follow from having thousands of copies of each color; our test images use every color once, so within a cell colors can only be near-identical (group them by a palette first, as a baseline to compare against). (2) A neighbor cost that stops growing, min(|difference|^2, t^2) over a small window, prefers one sharp step over a long ramp, unlike any quadratic filter score. (3) Which pixel repetition the style needs is a question for the user: should it work on all-distinct colors?

The user's background came from Cortex Command's 16x16 palette tiled over the screen, shuffled and sorted with the pre-cleanup code (same square neighborhood score, CIELAB). Reproduced with today's box sorter in Oklab on a quarter size sample of its pixels (860x360, greedy, 6e9 attempts): radius 50 gives the same look, radius 12 rings around many small spots. So the style = box score + a repeated palette; no new objective needed for such inputs. Making it from all-distinct colors is open. As a setting: keep the box score selectable when the blur score becomes the default (do not remove it, replacing the older plan step 5).

Full size regeneration (2026-12-03): that background is `3440x1440_..._frame199_kernel200_3h19m_34m-swaps.png`. input/palette.png (commit e535603) tiled 215x90 has exactly its pixels. Current box CUDA sorter, radius 200, greedy, seed 1, 100e9 attempts, 126 s (52.7M swaps) gives the same style; judge at radius 200 (Oklab): new 14.8, original 24.3 (the original was optimized in CIELAB, which favors the new one).

## Blur sorter: direct blurs against FFT (2026-12-03)

512x512, 1e8 attempts, judge --blur, seeds 1/2/3. Direct separable blurs: 2.09 / 2.36 / 1.97 in about 24 s. FFT over mirror-padded planes: 2.23 / 2.18 / 2.18 in 6.8 s. Means 2.14 and 2.20, inside the seed spread, so the FFT is kept (3.5x faster). The user preferred the new full size palette sort over their old background.

## Blur sorter: swap fraction (2026-12-03)

512x512, judge --blur, seeds 1/2, 22,700 steps (about 7 s) each, `--cuda-blur-fraction START --cuda-blur-fraction-end END` with --max-attempted-swaps chosen to give that step count.

| start | end | mean score |
| --- | --- | --- |
| 0.1 | 0.01 | 2.49 |
| 0.25 | 0.01 (old default) | 2.13 |
| 0.25 | 0.003 | 3.12 |
| 0.5 | 0.01 | 2.01 |
| 1 | 0.01 | 2.07 |
| 0.1 | 0.1 | 1.92 |
| 0.25 | 0.03 | 1.73 |
| 0.5 | 0.05 | 1.59 |
| 1 | 0.05 | 1.41 |
| 0.3 | 0.3 | 1.29 |
| 0.5 | 0.1 (new default) | 1.23 |
| 0.5 | 0.2 | 1.50 |
| 1 | 0.1 | 1.54 |
| 1 | 0.2 | 1.37 |
| 1 | 0.4 | 30.3 |
| 1 | 1 | 43.2 |

Trying 40% or more of the pairs at once until the end never converges. Guess: simultaneous swaps are judged against the same filtered image, so together they overshoot. The rows near the best differ by about the seed spread. The temperature and the pairing are not tuned yet, and the schedule is not yet checked on large images.

## Blur sorter: annealing (2026-12-03)

512x512, 598,576,998 attempts, fraction 0.5 to 0.1, seeds 1/2. Greedy: 1.30 / 1.17. Starting temperatures 0.1 to 100 with 10 halvings and 1 to 1000 with 20 halvings: all between 1.27 and 1.60, none better than greedy beyond the seed spread. Greedy stays the default.

## Blur sorter: FFT padding (2026-12-03)

Profile (ncu, 512x512): the FFTs of a step (R2C, C2R, the two passes of each) are about 70% of GPU time, multiply 13%, swap kernel 13%, load 5%. The mirrored padding was 145 pixels a side (the full reach of the kernel), so 810x810 transforms.

598,576,998 attempts, seeds 1/2, mean score and time by padding: 152: 1.39, 7.8 s. 128: 1.37, 5.9 s. 96: 1.41, 5.1 s. **64: 1.39, 4.0 s.** 32: 1.80, 3.7 s. 16: 2.46, 3.5 s. 0 (wraps around): 1.90, 2.3 s. The padding is now 64 (4 sigma of G_16), twice as fast for the same score.

## Blur sorter at 4096x4096 (2026-12-03)

All colors, seed 1, 5,700 steps (9.6e9 attempts at fraction 0.5 to 0.1; 1.6e9 at 0.25 to 0.01): score 1.43 against 3.60, so the new schedule transfers. 29 ms a step, 3x more per pixel than at 512x512. The FFT passes are DRAM bound (about 220 GB/s, 23 ms a step).

Tried and dropped: packing each pixel with its K I (as half floats) in a 16-byte record before the swap pass. The swap kernel at a high fraction went from 13.7 to 5.0 ms (it reads 2 random 32-byte sectors a pair instead of 8), but the pack pass costs 2.7 ms, and later steps have far fewer pairs: 164 s against 166 s. Beware of profiling only early steps.

Next: K I = 0.05 I + a smooth field (everything else in K is blurred by G_3 sqrt(2) or G_16), so compute that field on a 4x downsampled grid and interpolate it in the swap kernel.

## Blur sorter: coarse grid (2026-12-03)

K I = 0.05 I + a smooth field. The field is computed on a grid COARSE times smaller (block averages, FFT, response divided by the averaging and linear interpolation transfers), and the swap kernel interpolates it bilinearly. The 0.05 I part of c_i - c_j is -0.05 d, so it costs no memory reads.

Seed 1/2 means at 512x512, seed 1 at 4096x4096, schedule 0.5 to 0.1:

| COARSE | 512, 0.6e9 attempts | 512, 1.2e9 | 512, 2.4e9 | 4096, 9.6e9 |
| --- | --- | --- | --- | --- |
| 1 (before) | 1.37, 4.1 s | | | 1.43, 164 s |
| 2 | 1.48, 1.6 s | 1.32, 3.0 s | 1.35, 6.2 s | 1.44, 61 s |
| 3 | 1.44, 1.1 s | 1.33, 1.9 s | 1.23, 3.7 s | 1.45, 34 s |
| **4** | 1.63, 1.0 s | 1.34, 1.6 s | 1.36, 3.1 s | 1.47, 22 s |

At 4096x4096, COARSE 4 with 19.2e9 attempts: **0.97 in 44 s**. COARSE is 4. No grid artifacts visible in a 4x enlarged crop. A coarser grid than 4 would alias G_3 sqrt(2).

## Blur sorter: swap fraction with the coarse grid (2026-12-03)

512x512, seeds 1/2/3, means at 8,000 and 32,000 steps: 0.3 constant 1.44 / 1.21, 0.2 constant 1.72 / 1.41, 0.3 to 0.1 1.70 / 1.31, 0.5 to 0.2 1.85 / 1.29, 0.5 to 0.1 (previous default) 1.78 / 1.24, 1 to 0.1 1.94 / 1.31, 0.5 to 0.05 2.19 / 1.42, 0.5 to 0.02 2.78 / 1.54. 4096x4096 with 0.3 constant: 1.26 in 19 s and 0.80 in 36 s (previous default: 1.47 in 22 s, 0.97 in 44 s). The default is now 0.3 constant, so the result no longer depends on knowing the run length.

## Blur sorter: gentle start (2026-12-03)

With the coarse grid, 0.3 of the pairs a step stalls from a shuffled image (512x512 after 500 steps: 29.6, against 6.5 at 0.2), and 0.4 or more never converges. Guess: simultaneous swaps overshoot, like a Jacobi iteration with too long a step. 0.15 for the first 500 steps and then 0.3 is as good or better than every constant fraction at 2,000 steps and more at 320x180 and 512x512 (512 at 2,000 steps: 2.27 against 3.25). It is the default, and no longer depends on --max-attempted-swaps.

4096x4096 is different on long runs (seed 1; 0.15 then 0.3 against 0.3 constant): 500 steps 7.2 / 29.0, 1,500 steps 2.35 / 3.40, 3,500 steps 1.36 / 1.35, 19.2e9 attempts (seeds 1/2/3) 0.90 0.92 0.93 / **0.80 0.79 0.79**. Why the churning start ends lower is unexplained (guess: a better large-scale layout). `--cuda-blur-fraction 0.3` gives the constant schedule.

## Blur sorter: camera frames (2026-12-03)

320x180: creating a sorter costs 0.9 ms (cuFFT plans included) and a step about 20 us, so sorters needn't be reused between frames. get_blur_score on the CPU takes 5 to 9 ms, so the demo (`--blur`) refreshes it every 30th frame. Not tested with a camera. After about 10 ms of steps the blur result is still grainy (blur score 8 to 10), and the box sorter at radius 15 looks far smoother in the same time, although the blur score rates its broad blobs as badly as noise (32). Open: whether a blur score with narrower sigmas suits camera frames better; this needs the user's eye.

## Blur sorter: state after the speedups (2026-12-03)

1024x1024, 4.8e9 attempts: judge --blur 0.83, and the same look as the approved FFT prototype (which scored 0.91, partly because it wrapped around at the edges). No grid artifacts or banding seen.

A 4096x4096 step late in a run is about 3.4 ms (29 ms before the coarse grid): swap kernel 49% (about 56 bytes a pair, latency bound), downsampling load 25% (reads the image once, DRAM bound), coarse FFTs and the rest 26%.

Not done, with reasons:
- Keeping the coarse block sums up to date with atomics in the swap kernel, instead of the load pass: guess from the counts that it costs more (about 2 million scattered atomics a step) than the 0.66 ms it saves.
- A CPU blur sorter: it would need its own fast filter (FFT library or separable filters on the coarse grid, about 15 ms a recompute at 512x512 by operation count) and would be far behind the GPU. Waiting for a reason to want it.

## Blur widths for camera frames (2026-12-03)

320x180 shuffled colors, about 800 steps (roughly one 60 FPS frame), temporary overrides of the two sigmas with COARSE 2, judged by eye (scores aren't comparable across sigmas). Sheet kept outside the repo (agent-workspaces/pixel-sorter-bench/proto/camera_sigmas.png).

- Broad sigma 4 or 8 with eye sigma 2 or 3 looks clearly smoother than the default 16 / 3 and close to the box sorter at radius 15; narrower broad blur means smaller waves.
- Eye sigma 1 stays noise at broad 8 and 16 (cause unknown; guess: the swap fraction is unstable for that filter).
- The default blur settings after 800 steps: judge --blur 5.4, still visibly grainier than the box sorter.

Open: the user picks the look; then make the sigmas options (the judge has to take the same ones, and a broad sigma below 8 needs padding and COARSE checked again).

Why eye sigma 1 looked like noise (2000 steps, broad 16, eye-1 blur score from SciPy, starting at 69.9):

- Not the swap fraction: 0.02, 0.05 and 0.15 end at the same score.
- The coarse grid is part of it: COARSE 4 / 2 / 1 end at 55 / 40 / 28 (COARSE 1 without the interpolation correction, which is wrong there). So COARSE must shrink with the eye sigma: 4 is only right for sigma around 3.
- Even at COARSE 1 the image still looks like noise after 2000 steps, now a fine dither. Guess: with a 1 pixel eye blur, neighbors that cancel each other already lower the score a lot, and large-scale order comes far more slowly; the prototype also needed many more steps for blur 1 and stayed noisier.

## Why a constant 0.3 ends lower on long 4096x4096 runs (2026-12-03)

Seed 1, 19.2e9 attempts. The whole difference is in the (G_3 H I)^2 term (0.38 against 0.24; the 0.05 term is 0.52 and 0.56), spread evenly over the image. The constant schedule ends with longer waves: 71% of the color variance in wavelengths over 512 px against 55%. H passes very little of such long waves, so longer is cheaper. Why the churning start leads to longer waves is still a guess (the gentle start locks in short ones early, and they coarsen slowly).

## Gradient start (2026-12-03)

Since long waves are nearly free, start from a constructed arrangement instead of noise: columns by Oklab a, each column by b (script added in commit before its removal here: git show 0b5347e:tools/gradient_start.py). Scores with judge --blur, seed 1; the gradient alone scores 12.0 (512x512) and 10.0 (4096x4096).

| image, attempts | shuffled start | gradient start |
| --- | --- | --- |
| 512, 1.5e8 | about 2.0 | 1.88 |
| 512, 6e8 | about 1.3 | 1.52 |
| 4096, 9.6e9 | 1.25 (17 s) | **0.80** (17 s) |
| 4096, 19.2e9 | 0.80, constant 0.3; 0.90 default (35 s) | **0.52** (35 s) |

The judge's pixel check passes. It looks completely different: one gradient over the whole image with soft features, not many small waves (agent-workspaces/pixel-sorter-bench/proto/gradient_start.png). Not adopted: whether that look is wanted is the owner's call. It also shows that the blur score hardly constrains how large the structures are.

Seeds 2 and 3 of the gradient start at 4096x4096: 9.6e9 attempts 0.81 and 0.81, 19.2e9 attempts 0.52 and 0.52. The shuffled start with constant 0.3 had 0.80 0.79 0.79 at 19.2e9.

## Long runs, gradient against shuffled start (planned 2026-12-03)

Longer than the usual 10 s on purpose: the owner asks whether the gradient start also ends lower after about 10 minutes. 4096x4096 all colors, seed 1, both starts, 77e9 attempts (about 2 minutes) and 330e9 (about 10 minutes). Shuffled start with --cuda-blur-fraction 0.3 (its best), gradient start with the default.

## Gradient start on a photo (2026-12-03)

input/elephant.png (512x331, 29,413 distinct colors), blur sorter, judge --blur, 32,000 attempts per pixel, seeds 1 and 2. Same init.py as above; "shuffled" is a numpy shuffle with seed 1.

| start | start's own score | sorted, seed 1 | sorted, seed 2 |
| --- | --- | --- | --- |
| the photo itself | 65.0 | 3.33 | 3.33 |
| shuffled | 53.5 | 2.20 | 2.32 |
| gradient | 92.0 | 2.35 | 2.36 |

The gradient start does not help here: it is within or above the shuffled seeds. The photo as its own start is clearly worst and barely moves after 600 attempts per pixel (3.42 to 3.33), so its large structures are stuck. Whether the gradient fails to help because the image is small or because the colors repeat is not tested.

## One light area on the elephant (2026-12-03)

The owner saw two light areas in all three layouts and suggested one would score better. Confirmed. Same image, 32,000 attempts per pixel (23.6 s, with another GPU job running), seeds 1/2. Starts: all pixels sorted by lightness and laid out as columns (light band on the right), as rows (light band at the bottom), or by distance from the top left corner.

| start | start's own score | sorted | layout |
| --- | --- | --- | --- |
| lightness columns | 2.56 | **1.06 / 1.15** | one light area, border along the short side |
| lightness by corner distance | 3.83 | 1.19 / 1.20 | one light area |
| lightness rows | 4.78 | 2.04 / 2.04 | one light area, border along the long side |
| shuffled | 53.5 | 2.20 / 2.32 | two light areas |

So the layouts from the earlier starts are local minima about twice as bad as the best found. A shorter border between light and dark is cheaper. The judge and the sorter mirror the image at its edges (no wrap-around).

Next: a much longer run from the shuffled start to see whether the two areas ever merge, and the lightness start on 4096x4096.

## Do mirrored edges cause two light areas? (planned 2026-12-03)

The owner suspects patches at an edge merge with their own reflections instead of with each other. Test: a small exact version of the swap sorter in numpy (every blur term as dense 1D matrices), elephant shrunk to 256x166, blur sigmas halved (8 and 1.5), shuffled starts, 6 seeds, once with mirrored and once with clipped (renormalized) edges. Compare how many light areas each ends with and the scores.

Follow-up the owner raised: the numpy test is slow, and speeding it up is a research area of its own (GPU matrix products, convolutions that treat the borders separately instead of dense matrices, a downsampled wide blur).

## The 16x16 palette (2026-12-03)

input/palette.png (255 colors). The CUDA blur sorter needs 64x64, so an exact script tried single swaps on the blur score until no pair improves it (5 shuffled seeds): scores 31.125 to 31.127, 285 to 333 accepted swaps, within 1% after a few hundred to a thousand attempts, last improvement between attempt 145,000 and 341,000, about 1 s in Python. It looks like noise, as expected: G_16 over a 16 pixel image is about the mean, and the 3 pixel eye blur then rewards mixing.

Box score, CPU sorter, seed 1: radius 4 goes 257.6 (1e3 attempts), 74.0 (1e4), 49.9 (1e5), 48.9 (1e6) and looks like a clean gradient; radius 2 still improves between 1e5 (28.3) and 1e6 (23.6); radius 8 is flat by 1e5 (217). Each run takes under 40 ms including process start.

Result of the long runs (seed 1, judge --blur; wall times include other jobs on the machine):

| attempts | gradient start | shuffled start, fraction 0.3 |
| --- | --- | --- |
| 19.2e9 (35 s) | 0.52 | 0.80 |
| 77e9 (2.3 min) | 0.23 | 0.41 |
| 330e9 (10 to 12 min) | **0.108** | 0.273 |

The gradient start's advantage grows with time (1.5x, 1.8x, 2.5x), and neither curve has flattened. Branching worm-like detail appears on the gradient's color regions in the long run. The shuffled result keeps its many small patches.

## Color spaces better than Oklab (2026-12-03, web search and a fetched summary)

STRESS on the COMBVD color difference data, lower is better: Oklab 47.35, CIELAB 42.86, CAM16-UCS 33.47, CIEDE2000 29.2 (a formula, not a space with plain distances). Newer, both unreviewed preprints by single authors: Oklch+ 29.09 (arXiv 2606.05255: L' = L^0.73, C' = C^0.87 / (C^0.87 + 0.34^0.87), hue unchanged, Euclidean distance; its 2 parameter version L' = L^0.52, C' = C^0.72 reaches 29.99) and Helmlab 22.48 (arXiv 2602.23010, 72 parameters, trained on COMBVD). Oklab was fitted for hue, lightness and chroma predictions, not for difference sizes (bottosson.github.io/posts/oklab). The numbers were read through a model's summary of the pages.

These datasets are about two large patches side by side, not fine spatial patterns. My own reading, untested: for this score the bigger errors are likely that blurring happens in Oklab (light mixes in linear RGB) and that lightness and color get the same blur width, although the eye resolves color much more coarsely (S-CIELAB, ColorVideoVDP model that). Cheap first experiments: the Oklch+ remap before sorting (only the stored values change), then separate blur widths for L and for a, b.

Result (2,000 steps, light areas counted by eye, scores are the small test's own and not comparable with the judge's):

| seed | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | --- | --- | --- | --- | --- | --- |
| mirrored: areas, score | 1, 4.44 | 2, 5.88 | 2, 5.13 | 3, 6.47 | 3, 5.11 | 3, 5.97 |
| clipped: areas, score | 1, 5.93 | 2, 5.78 | 2, 6.42 | 3, 5.85 | 2, 6.95 | 2, 4.92 |

Each seed gives nearly the same layout under both edge rules, and clipped edges still often end with several light areas. So mirroring is not the main cause here; a small effect (2.3 against 2.0 areas on average) is within noise. The layout seems decided by the early formation of patches (a guess). Limits: renormalized clipping also treats edge pixels specially, and this is a shrunk image with halved sigmas.

## Lightness start on 4096x4096 (2026-12-03)

Columns by lightness, each column sorted by a. Seed 1, all colors: the start scores 4.50; sorted 0.517 at 19.2e9 attempts and 0.231 at 77e9, level with the a/b gradient start (0.524 and 0.226) although that one starts at 10.0. So the start's own score does not predict the result. By eye it is worse for the owner's taste: color bands repeat.

## Sorting in Oklch+ (2026-12-03)

Stored values remapped to Oklch+ before sorting, original colors put back afterwards (script: git show 285845b:tools/oklch_plus.py). Blur sorter, 8,000 attempts per pixel, seed 1. The Oklab judge naturally prefers its own space (512x512: 1.16 against 1.91; elephant: 2.21 against 3.11), so only the eye can compare. My impression from one seed: much the same kind of picture, with no clear improvement; the elephant still has two light areas.

## Cortex Command palette candidates (2026-12-03)

The project's origin: sorting input/palette.png better than the original. Box score, CPU sorter, 3e6 attempts, best of 20 seeds per radius (best and worst): radius 1: 15.2 and 20.3; radius 2: 23.6 and 33.5; radius 3: 33.0 and 45.1; radius 4: 47.8 and 55.9. The wide seed spread says single swaps get stuck often at this size, so many restarts are worth it (each takes well under a second).

Correction after the owner compared the 512x512 pair: the Oklab result is clearly better (fewer patches, dark colors gathered, less grain). One seed, one image. Stay with Oklab for now.

## Cortex palette: radius 8, then radius 1 (2026-12-03)

The owner disliked the two dark areas in the best radius 1 result. Refining the best radius 8 layout at radius 1 (3e6 attempts replaced by 100,000, best of 20 seeds) scores 14.27 at radius 1, better than the best of 20 shuffled radius 1 runs (15.18), and keeps one dark area. So radius 1 alone gets stuck here too, and a wide-radius layout is a good start. The magenta stays in the middle.

## Does the starting shuffle or the swap order decide the layout? (planned 2026-12-03)

The small exact sorter (256x166 elephant, mirrored edges, 2,000 steps), shuffles 1, 2, 3 crossed with swap orders 11, 12, 13. Compare final layouts by the correlation of their blurred lightness: same shuffle with other swaps, against same swaps with other shuffle.

Result: correlation of the final blurred lightness (sigma 8) between runs: same shuffle, different swap order 0.20 (-0.39 to 0.51, 9 pairs); same swap order, different shuffle -0.08 (-0.65 to 0.45, 9 pairs); both different -0.15 (18 pairs). So the starting shuffle has only a weak pull and the random swap choices change the layout a lot. The earlier explanation (patches grow where the shuffle happened to be lighter) is at most part of it. Only 3 shuffles and 3 orders, and the pairs share images, so this is rough.

## Research on starting layouts (2026-12-03, search summaries only, sources not read)

No study of starting arrangements for this problem was found. Neighbors that apply:
- t-SNE and UMAP: the global layout is largely set by the initialization (PCA or Laplacian eigenmaps), not the optimizer (Kobak and Linderman, "Initialization is critical for preserving global data structure"). Same shape as our result.
- Statistical physics: pair swaps with fixed color counts are conserved (Kawasaki) dynamics, whose domains grow slowly, about t^(1/3) (arXiv 2410.13447, Cugliandolo's coarsening notes); long-range interactions can arrest it into metastable patterns that depend on the random seed (arXiv cond-mat/0209570).
- Quadratic assignment: good starting solutions help local search; restarts and perturbation (breakout local search) are the usual escapes.

Ideas to try, each scored with judge --blur from equal attempts:
1. Starts from spectral methods or PCA of the colors (a 3D to 2D map, then assign to the grid), instead of picking two Oklab axes by hand.
2. Sort a small image of representative colors well, upscale, assign all colors to it (tools/multires.py did this for the box score).
3. Search over starts automatically: a few parameters (axes, rotation, one or several folds), short runs, keep the best.
4. Perturbation: move or merge whole patches, then let swaps repair.

## Cortex palette: radius schedules (2026-12-03)

The owner pointed out that "radius 8, then 1" was arbitrary. CPU box sorter on input/palette.png, each stage a fresh run on the previous output, last stage radius 1 with 1e5 attempts, 40 seeds, scored at radius 1 (best / median):

| schedule | earlier stages 1e3 | 1e4 | 1e5 attempts each |
| --- | --- | --- | --- |
| 1 only | 17.68 / 20.06 | | |
| 8,1 | 15.40 / 18.36 | 13.39 / 15.49 | 13.46 / 14.99 |
| 6,1 | 14.58 / 17.88 | 13.30 / 15.24 | 12.32 / 13.72 |
| 4,1 | 16.32 / 18.54 | 13.83 / 14.93 | 12.61 / 13.55 |
| 3,1 | 16.04 / 18.62 | 14.11 / 15.33 | 12.31 / 13.47 |
| 8,4,2,1 | 14.16 / 16.84 | 12.53 / 13.59 | 11.69 / 12.90 |
| 8,7,...,1 | 13.40 / 15.31 | 12.19 / 13.23 | 11.86 / 12.71 |
| 12,8,4,2,1 | 14.50 / 17.08 | 12.08 / 13.60 | **11.23 / 12.68** |

More stages and longer earlier stages both help; the curve has not flattened. Not tried: annealing, a continuous radius, larger images.

## Palette-like radius schedule on larger images (2026-12-03)

512x512 (pixel-convert --colors 512 512), box score at radius 16, CUDA sorter, 80,000 attempts per pixel in total, every stage before the last gets a tenth, seeds 1 / 2:

| run | score |
| --- | --- |
| radius 16 only | 3.50 / 3.75 |
| 128, 16 | 3.66 / 3.69 |
| 64, 32, 16 | 2.98 / 3.10 |
| 192, 128, 64, 32, 16 (the palette schedule scaled by 16) | 3.55 / 3.54 |
| radius 16 only, annealed (T 1e6, half life 4,000 per pixel) | **2.59 / 2.56** |

The scaled palette schedule does not carry over; a shorter one (64, 32, 16) helps by about 15%, and annealing helps more. These scores are far below the 2026-12-03 annealing screen's (22.4 without annealing), so that one must have used another input or units: not checked.

Next, longer than usual on purpose: 4096x4096 all colors, radius 128, 5,400 attempts per pixel (about 2 minutes), seeds 1 and 2: radius 128 only; 512, 256, 128; radius 128 annealed (half life 600 per pixel).

## Plan: starting layouts, sort small then enlarge (2026-12-03)

The owner approved starting-layout research. First idea: tools/multires.py (sort an evenly spread sample on a small image, enlarge it as a map, place the real pixels along a Hilbert curve through color space), measured again against the current best, annealing from unsorted at one radius, with equal total time. Screen at 512x512 radius 16 with factors 2, 4 and 8, two seeds, with and without annealing in the full size stage (annealing could destroy the layout it was given, so the temperature needs retuning). Then confirm at 4096x4096 radius 128, and judge by eye whether each color ends up in one place. Moving or merging whole patches comes after.

Recipe for the best Cortex palette so far (11.23, 2026-12-03): `build/pixel-sorter` with `--kernel-radius` 12, 8, 4, 2, 1 in turn, each with `--max-attempted-swaps 100000`, the first on input/palette.png converted to npy and each later one on the previous output, with `--seed` 2300, 2301, 2302, 2303, 2304.

4096x4096 result (box score at radius 128, 5,400 attempts per pixel, about 120 s, seeds 1 / 2): radius 128 only 5.82 / 5.84; 512, 256, 128 **4.58 / 4.59**; annealed 5.43 / 5.37. The 512x512 order does not hold: three radius steps beat annealing by 15% here, while at 512x512 annealing beat 64, 32, 16 by 15%. The annealing temperature and half life were carried over, not tuned for this length (guess: at least part of the reason), so this does not show that radius steps beat annealing at full size in general.

### Sort small then enlarge at 512x512 (2026-12-03)

`tools/multires.py --kernel-radius 16 --factor F --small-temperature 1e6 --refine-temperature T`, total attempts at most 80,000 per full size pixel (small stage gets 1/F² of it), box score at radius 16, seeds 1 / 2:

| factor | greedy refine | T 3e4 | T 3e5 | T 1e6 |
| --- | --- | --- | --- | --- |
| 2 | 2.38 / 2.23 | 2.38 / 2.23 | 2.38 / 2.24 | 2.41 / 2.29 |
| 4 | 2.29 / 2.33 | 2.28 / 2.33 | 2.26 / 2.32 | 2.26 / 2.37 |
| 8 | 2.25 / 2.33 | 2.25 / 2.32 | **2.19 / 2.30** | 2.19 / 2.31 |

Against annealing from unsorted 2.59 / 2.56 and greedy 3.50 / 3.75: about 12% better than the best before. The factor and the refine temperature are within the seed spread.

### Sort small then enlarge at 4096x4096 (2026-12-03)

Radius 128, factor 8, at most 5,400 attempts per pixel, about 140 s. Small radius 16 (the same fraction of the width): greedy refine 4.47 / 4.39, refine annealed from 3e5 4.49 / 4.40 (seeds 1 / 2), against 4.58 / 4.59 for radius 512, 256, 128. By eye it repeats each color family in many places. Hypothesis: the small stage's radius is too short to gather colors. Seed 1, `--small-radius` 32: **3.91**; 64: 4.25. Repeats drop as the small radius grows, so the hypothesis holds; 64 has the fewest but scores worse than 32. One seed each. Next: a shrinking radius on the small image (64, 32, 16).

The owner's ranking by eye (2026-12-03), matching mine: small radius 64 slightly ahead of 512, 256, 128, then small radius 32 clearly behind, and 16 the worst. Score order of the first three is 32, 64, steps: the box score at radius 128 does not capture split color families.

## Toward a score that matches the eye (2026-12-03)

The owner wants a number that replaces asking them or reading images. Ranking to match (4096x4096): small radius 64 > radius steps > small radius 32 > small radius 16.

| image | box128 | box256 | box512 | box1024 | color spread (64 bins) | pieces per color (64 bins) |
| --- | --- | --- | --- | --- | --- | --- |
| small radius 64 | 4.25 | 8.08 | 24.86 | 114.35 | 0.044 | 2.09 |
| radius steps | 4.58 | 8.38 | 21.72 | 77.80 | 0.028 | 1.69 |
| small radius 32 | 3.91 | 8.24 | 34.82 | 175.86 | 0.076 | 2.45 |
| small radius 16 | 4.47 | 18.06 | 115.64 | 353.64 | 0.108 | 4.97 |

Box at 512 or 1024, spread and pieces all put 32 and 16 last, but put the steps above 64. **Candidate: box128 + 0.07 × box512** (any weight from 0.035 to 0.105 gives the whole ranking). One free parameter fitted to four images, so it is not validated: test it by predicting the ranking of new images before looking.

First blind test of the candidate (prediction written before anyone looked at the new images; same settings, seed 1):

```
mrr_64 box128 4.246 box512 24.856 combined 5.986
mrs_64,32,16 box128 4.092 box512 24.464 combined 5.804
mrs_64,32 box128 4.137 box512 24.512 combined 5.853
```

The owner found those three too alike to rank (a tie, as the near equal scores predict, so weak evidence). Second blind test, written before anyone looked, same attempts, seed 1 (bt_grad is the gradient start sorted at radius 128, bt_f4 is multires factor 4 with small radius 64):

```
A bt_anneal box128 5.430 box512 155.213 combined 16.295
B bt_grad box128 4.281 box512 42.647 combined 7.267
C bt_single box128 5.820 box512 179.968 combined 18.417
D bt_f4 box128 3.859 box512 42.772 combined 6.853
```

Owner's answer (blind, 2026-12-03): D best by far; A and C nearly identical; B and D share a rough style. The score predicted D (6.85) < B (7.27) < A (16.30) < C (18.42): the best matches, and the two groups match (assuming B is second, which they did not say outright). Limits: the 6% gap between D and B was "by far" to the owner, and the 13% gap between A and C was invisible, so score differences are not proportional to what they see. A and C are annealed and plain single radius from the same seed, which share their layout. D is multires factor 4, small radius 64.

The owner then confirmed B is second, so the whole predicted order matched.

Next: tune multires against box128 + 0.07 × box512 at 4096x4096 (5,400 attempts per pixel, seed 1): factor 2, 4, 8 and small radius 32, 64, 128 where the small image is big enough; then a second seed on the best two.

### Why B looks blacker than D (2026-12-03, hypothesis)

The owner: B seems to have much more black, which distracts, and D disperses it better. Pixel counts are identical by construction. Lightness channel, Gaussian blurred (sigma 32 image pixels): the dark share (L < 0.3) is 2.3% in B and 2.4% in D. What differs is placement: B has 74% of its dark area in the central half of the image and D has 0% (all toward the edges), and the brightest spot within 512 px of a dark pixel averages L 0.70 in B against 0.48 in D. So B's black is central and next to white. Guess, not tested: that is why it stands out. Neither the box score nor the combined score has a term for where a color is or what it borders at that distance.

The owner (2026-12-03): where the black sits does not matter; D just makes it look like there is less black overall. So no position term. Unexplained; a remaining guess is contrast with the surroundings.

The owner suggested looking at lightness alone, which shows it: B has three deep dark spots cut by a bright diagonal, D one dark area and mostly mid gray. Squared error against the box mean (samples every 4th pixel, score units):

| | lightness r128 | color r128 | lightness r512 | color r512 |
| --- | --- | --- | --- | --- |
| B | 1.27 | 3.05 | **29.7** | 13.3 |
| D | 1.31 | 2.57 | **15.4** | 27.7 |

B has twice D's large scale light and dark contrast, D varies more in hue there. Candidate refinement: weight lightness above color in the radius 512 term. One pair; check against all earlier rankings first.

### Tuning the enlarging method (2026-12-03)

box128 + 0.07 × box512, 4096x4096, 5,400 attempts per pixel, grouped by the small stage's radius as a fraction of the small image's width:

| radius / width | factor 2 | factor 4 | factor 8 |
| --- | --- | --- | --- |
| 1/32 | 12.87 (r64) | 14.54 (r32) | |
| 1/16 | 6.81 (r128) | 6.85, seed 2: 7.41 (r64) | 6.35 (r32) |
| 1/8 | | 6.19 (r128) | 5.99 (r64) |
| 1/4 | | | 7.08 (r128) |

The fraction matters far more than the factor, with the optimum near 1/8. A shrinking small radius at factor 8 was slightly better still (64,32,16: 5.80; 64,32: 5.85). The one seed pair differs by 8%, so differences among the good settings are not resolved.

### S-CIELAB filter widths (2026-12-03, read from the authors' code, not the paper)

[wandell/SCIELAB-1996](https://github.com/wandell/SCIELAB-1996), `separableFilters.m` and `gauss.m`: each opponent channel is blurred by a sum of Gaussians; widths are full width at half maximum in degrees of visual angle, weights normalized per channel.

| channel | width (weight) |
| --- | --- |
| luminance | 0.05 (1.003), 0.225 (0.114), 7.0 (-0.118) |
| red-green | 0.0685 (0.617), 0.826 (0.383) |
| blue-yellow | 0.092 (0.568), 0.645 (0.432) |

So color is blurred much more widely than luminance, and luminance has a negative wide lobe that discounts very broad variation (the code truncates the filters to 1 degree). It computes the difference between two images; no statement about very low frequencies was found in the files read. Using it needs an assumed viewing distance (pixels per degree).

For the owner's screens, assume about 50 pixels per degree on the 3440x1440 ultrawide and 67 on the 2560x1600 laptop screen (from rough viewing distances, 2026-12-03). S-CIELAB's widths are then about 2 to 11 screen pixels for luminance and up to 41 for color on the ultrawide.

### Weighting lightness in the wide term (2026-12-03)

box128 + w × (k × lightness512 + color512), computed on every 4th pixel, against all rankings so far (the first four, the tied three's neighbors and the blind four). k = 0.5 fails; k from 1 to 6 each has a range of w that gives every ranking. The B to D ratio, which the owner saw as "by far", grows with k: 1.06 (k=1), 1.17 (k=2), 1.30 (k=6). Chosen: **k = 2, w = 0.05**, as `tools/looks_score.py`. The rankings do not pin k down, so this choice is a judgment.

Next: let the sorter weight lightness too, by stretching the stored lightness by sqrt(k) around its minimum before sorting and undoing it after (exact for k >= 1, no sorter change). multires factor 8, small radius 64,32,16, k = 1, 2, 4, seeds 1 and 2, judged by looks_score on the unstretched result.

Result (command as planned above): weighting lightness inside the sorter does what it should, but does not help on looks_score. k = 1 and 2 are within the seed spread, k = 4 is worse.

```
k=1 seed 1: L128 1.19 C128 3.03 L512 9.1 C512 15.3 looks 5.884
k=1 seed 2: L128 1.18 C128 2.94 L512 9.1 C512 14.9 looks 5.770
k=2 seed 1: L128 0.71 C128 3.68 L512 5.2 C512 19.1 looks 5.877
k=2 seed 2: L128 0.77 C128 3.85 L512 5.7 C512 19.7 looks 6.182
k=4 seed 1: L128 0.39 C128 5.00 L512 3.4 C512 21.8 looks 6.814
k=4 seed 2: L128 0.44 C128 4.73 L512 4.4 C512 23.0 looks 6.754
```

Blind test 3 (seed 1 images), mapping and prediction written before anyone looked: A is k=4, B is k=1, C is k=2. looks_score predicts B and C tied (5.884, 5.877) and A last (6.814).

Owner's answer (blind): B awful due to its many white patches; A leaning better than C. So k=4 > k=2 >> k=1, against the prediction (k=1 and 2 tied, k=4 last). **Weighting lightness in the sorter is a real improvement by eye**, and looks_score underweighted lightness, at radius 128 too. Refitted to every ranking so far: 6 × L128 + C128 + 0.07 × (4 × L512 + C512). Lightness at 128 needs a weight of at least about 4 to fit. It is fitted again, so unvalidated until a new blind test. Scores from before this change are not comparable.

(Claude's image viewer draws large montages with false color bands; the files are smooth.)

## Lightness weight in the sorter (2026-12-03)

`--cuda-lightness-weight W` (and `tools/multires.py --lightness-weight`) counts squared lightness differences W times. Default 1 is byte identical to before. 512x512 at radius 16, error against the box mean, lightness / color: W=4 1.07 / 4.00, W=16 0.65 / 6.00, W=64 0.40 / 9.90.

Next: 4096x4096, multires factor 8, small radius 64,32,16, W = 4, 8, 16, 32, seeds 1 and 2, then a blind test on seed 1 with the score's and Claude's rankings recorded first. Caveat: the annealing temperature is unchanged, so a higher W also anneals relatively colder.

Results (lightness / color errors against the box mean, and looks_score):

```
w=4 seed 1 L128 0.41 C128 4.75 L512 3.8 C512 22.3 looks 9.834
w=8 seed 1 L128 0.24 C128 5.81 L512 3.1 C512 24.5 looks 9.846
w=16 seed 1 L128 0.16 C128 6.94 L512 2.7 C512 26.9 looks 10.514
w=32 seed 1 L128 0.11 C128 8.35 L512 2.5 C512 30.0 looks 11.792
w=4 seed 2 L128 0.42 C128 5.26 L512 2.6 C512 26.5 looks 10.326
w=8 seed 2 L128 0.24 C128 6.82 L512 1.8 C512 31.5 looks 10.969
w=16 seed 2 L128 0.15 C128 7.83 L512 1.3 C512 35.6 looks 11.604
w=32 seed 2 L128 0.11 C128 9.57 L512 1.5 C512 38.6 looks 13.326
```

Blind test 4 (seed 1; letters shuffled so that Claude ranked without knowing them). Claude's order by eye, written before reading the mapping: D, B, C, A (low confidence, all four share one layout and are very alike; A looks most mottled).

```
A is W=4
B is W=32
C is W=8
D is W=16
```

looks_score order: W=4 (9.83), W=8 (9.85), W=16 (10.51), W=32 (11.79).

Owner (blind): all four look nearly identical, B (W=32) maybe slightly nicer, hard to say. So: a tie. looks_score put W=32 last by 20% over a barely visible difference, and Claude's order (16, 32, 8, 4) leaned the other way from the score. Weights 4 to 32 are about equal by eye, while 1 to 4 was a clear gain. **Use W=16 from here on in experiments**; the sorter's default stays 1 so old measurements stay comparable. looks_score overrates color smoothness against lightness smoothness at this end: do not use it to choose between lightness weights.

## All methods at lightness weight 16 (2026-12-03)

4096x4096, 5,400 attempts per pixel, seed 1:

```
enlarge L128 0.16 C128 6.94 L512 2.7 C512 26.9 looks 10.514
steps L128 0.14 C128 8.26 L512 1.2 C512 34.7 looks 11.873
grad L128 0.22 C128 6.97 L512 9.0 C512 33.5 looks 13.149
anneal L128 0.85 C128 8.14 L512 66.9 C512 85.3 looks 37.926
```

Blind test 5. Claude's order by eye before reading the mapping: D, B, A, C (not fully blind: D's layout was recognizable from test 4).

```
A is grad
B is steps
C is anneal
D is enlarge
```

looks_score order: enlarge, steps, grad, anneal.

Owner (blind): C worst (many dark blue patches); B better than A, which looks darker (large black spot in the middle, B's black is in the top right corner; maybe position matters after all, or B just blends it better, not sure); no strong preference between B and D.

## Does the position of the black matter? (2026-12-03)

After blind test 5 the owner wondered whether black in the middle looks darker than black in a corner. Test: start with pixels laid out by lightness, darkest nearest either the center or the top right corner, then sort both the same (4096x4096, r128, W=16, seed 1, 5,400 attempts per pixel). The rest of the layout differs too, so this is one sample, not an isolated change. looks_score: center 16.20, corner 17.64 (it predicts center). Claude's eye, recorded before the owner answers: A slightly better than B.

```
A is black starting in the corner
B is black starting in the centre
```

Owner (blind): A (corner) looks uniformly a bit darker as a whole; in B (center) only a central disc, almost touching the edges, looks darker. No preference stated yet. Mean lightness is identical (same pixels). Mean lightness by quarter-width blocks (0..100 scale) explains the look: with the corner start it ramps from 31 at the top right to 90 at the bottom left, so the darkening covers the whole image; with the center start it is 42 in the middle four blocks and 82 in the corners. The sort kept the starting layout's large-scale lightness, so this compares two global gradients, not just where a black spot sits.

## Does a patch count predict the owner's rankings? No (2026-12-03)

The owner found B of blind test 6 to have fewer patches and asked for a count. Method: downscale to 256x256 (box), class each pixel as black (HSV value < 0.25), pale (saturation < 0.4) or by hue (upper bounds in degrees: red 15, orange 45, yellow 70, green 165, cyan 200, blue 255, purple 290, magenta 345, then red again), count 4-connected areas of at least 0.25% (or 1%) of the image. Test 6: A 72, B 56 (29 and 28 at 1%), blue 9 against 4.

On earlier rankings (patches at 0.25% / 1%):

| test | owner's order (counts) |
| --- | --- |
| 2 | enlarge (35/25) > gradient start (17/15) >> annealed (62/26) = single (67/24) |
| 3 | lightness 4 (21/17) >= 2 (24/18) >> 1 (20/16) |
| 4 | all tied (23 to 25 / 19 to 22) |
| 5 | steps (25/19) = enlarge (25/22) >= gradient start (29/17) >> anneal (58/26) |

It separates the very fragmented images (about 60 patches, always ranked last), but the gradient start has half the patches of the enlarge result that beat it "by far", and the "awful" image of test 3 has the fewest. So it is not added to looks_score. Counts for pale patches did not explain test 3 either (3 each). Guess: what matters there is how strongly a patch contrasts with its surroundings, which a count ignores. Limits: the hue bounds are arbitrary, and one image per case.

## A standout measure, and blind test 7 (2026-12-03)

Idea: what bothers the owner is how strongly areas differ from their wider surroundings. Measure: average to 512x512, subtract a Gaussian of sigma 256 image pixels from one of sigma 64 (per Oklab channel, stored/300), then `sqrt(mean(4 L^2 + a^2 + b^2))`. Lower is better. Of 80 variants (two widths apart by 4x, sigma 32 to 256; powers 1, 2, 4, 8; lightness, light only, dark only, color, or both), six order all 11 ranked pairs of tests 2, 3, 5 and 6 correctly (all lightness plus color at sigma 32 or 64), with a 3 to 7% spread over the tied images of test 4, where looks_score spreads 20%. looks_score also gets those 11 pairs right. With 80 tries on 11 pairs this can be luck, hence test 7, on three images where the two disagree completely:

```
looks_score: mrs_64,32,16 13.88 < sched4096_three_1 14.79 < bst1 32.82
standout:    bst1 3.29 < sched4096_three_1 3.97 < mrs_64,32,16 4.37
A is sched4096_three_1
B is bst1
C is mrs_64,32,16
```

bst1 is a very calm one-gradient layout left from earlier today (box128 10.99, against 4.1 and 4.6; passes the judge's pixel check). Claude's order by eye, before the owner answers (not blind, bst1 was seen alone first): B, A, C.

Owner (blind, test 7): B (bst1) smoothest, A (sched4096_three_1) similar but not nearly as smooth, C (mrs_64,32,16) has an ugly, really noticeable dark patch. So B > A > C: the standout order exactly (and Claude's), looks_score exactly backwards. **looks_score now is standout + 0.05 x box128.** The box term is needed because a shuffled image has a standout of 0.15, better than any sorted one; with 0.05 it scores 27 against at most 14 for the sorted images, and all 14 ranked pairs (tests 2, 3, 5, 6, 7 and enlarge small radius 64 over 32) still come out right, test 4's tied four within 6%. Weights 0 to 0.1 all fit, so 0.05 is a judgment. bst1 won despite 2.7 times the box128 error of the others: broad smoothness matters more to the owner than the sorter's own objective. Older looks_score numbers are not comparable.

What bst1 is (from the script and file times, not rerun): the intermediate of the radius 512, 256, 128 run, seed 2, after the 512 and 256 stages (a tenth of 5,400 attempts per pixel each), W=1, never sorted at 128. The finished run of that script is its radius 128 refinement. So a wider final radius gave the look the owner preferred, with a fifth of the attempts. Next to test: final radius 256 or 512 on purpose, with W=16.

## Final radius 128, 256 or 512 (2026-12-03)

4096x4096, W=16, 5,400 attempts per pixel, the first tenth at radius 512 (128 is the radius steps run of test 5: 512, 256, then 128). looks_score: 128 4.10, 256 3.97, 512 3.78 (predicts 512, 256, 128). Blind test 8, Claude's order by eye before reading the mapping: C, A, B (C has the fewest features but a thin horizontal streak and visible grain).

```
A is final radius 256
B is final radius 128
C is final radius 512
```

Owner (blind): C (512) smoothest and maybe a bit less dark, likely because it alone lacks the magenta sliver from the top right corner to the center; A (256) and B (128) too close to tell. Matches looks_score (512 best, its 256 and 128 only 3% apart) and Claude. Next: final radius 1024.

## Final radius 1023 (2026-12-03)

Same setup as test 8. The CUDA row pass window is 2048 pixels and yields 2048 - 2 x radius totals, so 1024 is refused and 1023 gives 2 totals per 2048 pixels loaded: the run took about 15 minutes (not timed alone, not profiled). looks_score: 512 3.78, 1023 4.48 (predicts 512). Blind test 9, Claude's order by eye before reading the mapping: A, then B (B has more straight streaks and more grain).

```
A is final radius 512
B is final radius 1023
```

**Test 9 is void** (found the same day): the radius 1023 run never finished. The kernel OOM killer killed it at 14:51:24 when the laptop ran out of memory, and the exit status was hidden by a pipe. The compared image was an earlier periodic save with an unknown number of attempts, so nothing about radius 1023 follows from it, including its looks_score and the "about 15 minutes".

## Final radius 768 (2026-12-03)

Same input, seed and attempts as the 512 image of test 8. The sorter exited 0 after 127 s (645 million attempted swaps per second) and passes the judge's pixel check. looks_score: 512 3.78, 768 3.98 (predicts 512, by 5%). Blind test 10, Claude's order by eye before reading the mapping: B, then A (A has more straight streaks).

```
A is final radius 768
B is final radius 512
```

**Answer (2026-12-03):** A and B look nearly identical, but A looks weird because of a square outline centred on the image, reaching about 1/3 of the width from the middle. The owner added that B has the square too, less pronounced. So B (512) is preferred, as looks_score and Claude's order predicted.

| | first | second |
| --- | --- | --- |
| looks_score | 512 | 768 |
| Claude by eye | 512 | 768 |
| Owner | 512 (faintly) | 768 |

**The square is the border of the clipped windows.** An 8x8 block mean of Oklab lightness, contrast stretched 8 times, shows thin straight lines at distance r from all four edges: near 768 and 3328 in the 768 image, near 512 and 3584 in the 512 image. Closer to an edge than r the window is clipped and its size changes with position; farther in it is constant. The 768 square has half side 1280 (0.31 of the width), matching what the owner saw. That this kink in the window average is what makes the sorter draw a line is a guess: no run with another border rule has tested it. Next: compare against mirrored or wrapped borders, same seed and attempts.

## Window borders: clipped, mirrored, wrapped (2026-12-03)

Design: the radius 768 run of blind test 10 (both stages, same seeds and attempts), changing only how the CUDA sorter's windows treat the border. Code: commit 39f3310 (reverted right after), `BORDER` 1 mirrors and 2 wraps. The clipped build of it gives a byte-identical output to master on 512x512 at radius 96. Commands: `sorter big.npy fa.npy -k 512 --cuda-lightness-weight 16 --seed 100` for M = 540 x 4096^2 attempted swaps, then `-k 768 --seed 101` for 9M. All outputs pass the judge's pixel check. The mirrored and wrapped runs took 144 and 166 s.

**The square is gone with both.** Mean absolute second difference of lightness (8x8 block means) across a row or column, relative to the median row or column, near 768 and 3328: clipped 2.0 and 1.6 (rows), 1.2 and 1.9 (columns); mirrored 0.9 to 1.3; wrapped 0.5 to 1.2. By eye the straight lines are gone too. So the square came from clipping the windows. The explanation that the kink in the window size is the mechanism fits, since both borders that keep the size constant remove it.

looks_score (clipped box blur in all cases): mirrored 768 3.73, clipped 512 3.78, clipped 768 3.98, wrapped 768 4.78. Wrapping also forces opposite edges to match, which gives a busier layout.

### Blind test 11

Predictions before the owner answers. looks_score: mirrored 768, clipped 512 (1.5% apart, close to a tie), wrapped 768. Claude by eye (order given before reading the mapping): C, A, B.

```
A is f_512
B is f768_b2
C is f768_b1
```

**Owner (blind, test 11):** A (clipped 512) and C (mirrored 768) have really pronounced oval edges around the blue area. B (wrapped 768) has them too but blended better into the surroundings. The ovals are so pronounced that other differences are hard to judge.

| | order |
| --- | --- |
| looks_score | mirrored, clipped 512, wrapped |
| Claude by eye | mirrored, clipped 512, wrapped |
| Owner (judging the ovals) | wrapped, then clipped 512 and mirrored |

Both predictions put the owner's favourite last. looks_score measures how much areas stand out after a wide blur, and misses a thin sharp edge between two areas of similar average. The ovals are now the most visible flaw. Their cause is unknown.

## Do the oval edges move with more attempts? (2026-12-03)

Design: 512x512 (`pixel-convert --colors`), radius 64, W=16, clipped borders, greedy (no annealing), seeds 1 and 2, 1,350 / 5,400 / 21,600 / 86,400 attempted swaps per pixel (`pixel-sorter-cuda c512.npy out.npy -k 64 --cuda-lightness-weight 16 --seed S --max-attempted-swaps N x 262144`). The longest runs took 12 s. All pass the judge's pixel check.

- The curved edges appear at 512x512 too, already at 1,350 per pixel, so they can be studied with runs of seconds.
- By eye they stay where they are over 64 times more attempts and get sharper. This rejects the guess that they are boundaries that straighten and shrink like soap films, at least under greedy sorting. So their positions are set early, from the shuffled start (the two seeds place them differently). What shapes them is still unknown.
- Long runs add a second flaw: fine contour ripples (real in the file, checked in a full size crop) and a grid of faint straight streaks. Guess: the ripples are the steps between the 64 levels per channel of this 2^18 color set.

Not measured: no number for edge sharpness yet.

## Hot annealing removes the oval edges at 512x512 (2026-12-03)

Design: 512x512, radius 64, W=16, 5,400 attempted swaps per pixel (N total), clipped borders, seeds 1 and 2. Random or gradient start (pixels sorted by stored a into columns, each column by b), greedy or annealed (`--cuda-anneal-temperature T --cuda-anneal-half-life N/12`). Edge ratio: 99th percentile over median of the Oklab gradient magnitude at gaussian sigma 4 px (borders of 16 px dropped). At 4096x4096 (8x8 block means first) it orders the blind test 11 images as the owner did (2.10 wrapped, 2.47 clipped 512, 2.92 mirrored); one ranking, so only a screening aid. All pass the judge's pixel check.

| start, T | edge ratio, seeds 1 / 2 | box64, seeds 1 / 2 |
| --- | --- | --- |
| random, greedy | 2.59 / 2.37 | 36.7 / 34.3 |
| gradient, greedy | 2.25 / 2.26 | 32.7 / 32.7 |
| random, 1e5 | 2.59 / 2.41 | 36.8 / 35.8 |
| random, 1e6 | 2.56 / 2.45 | 37.0 / 33.8 |
| random, 1e7 | 1.90 / 1.91 | 29.9 / 32.1 |
| random, 3e7 | 1.85 / 2.99 | 30.6 / 32.3 |
| random, 1e8 | 1.80 / 1.82 | 31.2 / 31.3 |
| random, 3e8 | 1.81 / 1.82 | 32.3 / 32.2 |
| random, 1e9 | 1.79 / 1.82 | 34.4 / 34.4 |
| gradient, 1e7 | 2.08 / 2.07 | 32.7 / 32.8 |
| gradient, 3e7 | 1.87 / 1.86 | 30.5 / 30.5 |
| gradient, 1e8 | 1.84 / 1.83 | 31.3 / 31.3 |

By eye the sharp oval edges are gone from 1e8, and the two random seeds then give nearly the same layout (also the gradient start at 3e7): the start no longer decides the picture. From 1e7 down, seeds differ and edges remain. Hotter than needed costs score (less time left cold). Earlier notes found annealing unhelpful at much lower temperatures and with W=1.

## Hot annealing at 4096x4096 (2026-12-03)

All colors, radius 512, W=16, 5,400 attempted swaps per pixel (N), seed 1, `--cuda-anneal-temperature T --cuda-anneal-half-life N/12`, from the shuffled start. `h1e8m` uses the mirrored border build of the window border experiment. About 140 s each, all pass the judge's pixel check. Compared with f_512 (blind test 11's A: two greedy stages).

| image | looks_score | edge ratio (sigma 4) |
| --- | --- | --- |
| f_512 | 3.78 | 2.47 |
| h3e7 (clipped, 3e7) | 3.26 | 1.92 |
| h1e8 (clipped, 1e8) | 3.37 | 1.78 |
| h1e8m (mirrored, 1e8) | 3.31 | 1.65 |

By eye the sharp oval edges are gone from all three annealed images. The clipped ones keep the straight lines at distance 512 from the edges; the mirrored one has none. h1e8 and h1e8m have nearly the same layout.

### Blind test 12

Predictions before the owner answers. looks_score: h3e7, h1e8m, h1e8, f_512. Edge ratio: h1e8m, h1e8, h3e7, f_512. Claude by eye (not blind, seen with names): h1e8m, h1e8, h3e7, f_512.

```
A is h3e7
B is h1e8m
C is h1e8
D is f_512
```

**Owner (blind, test 12):** B (h1e8m) is the least distracting. A (h3e7) has a quite distracting magenta vertical line, C (h1e8) four blue squares in the bottom right corner, D (f_512) harsh lines.

| | order |
| --- | --- |
| looks_score | h3e7, h1e8m, h1e8, f_512 |
| edge ratio | h1e8m, h1e8, h3e7, f_512 |
| Claude by eye (not blind) | h1e8m, h1e8, h3e7, f_512 |
| Owner | h1e8m, then the other three (no order given) |

The edge ratio and Claude had the owner's pick first, looks_score did not. All flaws the owner named in C and D are straight line artifacts of clipped borders (guess for A's line: the same). So mirrored borders plus hot annealing is the current best look. Claude had not pointed out A's line or C's squares before the answer.

Mirrored borders are now the option `--cuda-mirror-borders` (off by default; the judge still clips). Without it the output is byte-identical to before, with it to the experiment build (512x512, radius 96). memcheck and racecheck are clean on 64x64.

## Second seed and shorter runs of the best look (2026-12-03)

The test 12 winner's configuration through the new option, with N attempted swaps per pixel and half life N/12. All pass the judge's pixel check.

| N per pixel | looks_score, seeds 1 / 2 | edge ratio | box512, seeds 1 / 2 |
| --- | --- | --- | --- |
| 340 | 4.48 / 4.34 | 1.86 / 1.78 | 58.2 / 56.0 |
| 1,350 | 3.30 / 3.29 | 1.71 / 1.72 | 34.4 / 34.3 |
| 5,400 | 3.31 / 3.31 | 1.65 / 1.66 | 30.28 / 30.28 |

At 5,400 the two seeds give essentially the same picture, and so do they at 1,350 (a different picture from 5,400). The shorter runs were not timed (about a quarter and a sixteenth of 140 s expected).

### Blind test 13 (seed 1 of each)

Predictions before the owner answers. looks_score: 1,350, 5,400 (a tie), 340. Edge ratio: 5,400, 1,350, 340. Claude by eye (not blind): 1,350, 5,400, 340.

```
A is q1350_1
B is q340_1
C is h1e8m
```

### Test 12 observations, checked one by one

Claude agrees with all three flaws the owner named: A's magenta vertical line, D's harsh edges and straight line, and the four teal squares at the bottom right of C. A's line and the cross that cuts C's patch into four lie about 3,584 pixels from the left or top, which is 4096 - 512: the clipped window lines. A and C used clipped borders, B mirrored ones.

Note for test 13: before showing it, Claude wrote that shorter runs "look promising", which hints at its own ranking, so that test is not fully blind.

Owner's answer to test 13: no preference, so a tie between 340, 1,350 and 5,400 attempted swaps per pixel. looks_score put 340 clearly last (4.48 against 3.3), so it was wrong here. They noted in all three that patches of one color could have been combined, for example C's bottom right cyan with the one in the middle (Claude agrees: the corner is a duller teal, RGB 68,177,132 against 55,204,211, and reads as a second cyan area).

## Why do areas of one color stay apart? (2026-12-03)

The owner suggested that merging patches is very hard once the image is nearly settled.

- 4096x4096, hot annealing, mirrored, seed 1: radius 1000 gave more repeated areas, not fewer. A gradient start ended with the same box512 score (30.28) and the same kind of layout.
- Brightness weight 1, 4, 16, 64: by eye weight 1 may repeat fewer hues (Claude's impression, not measured); 4 to 64 all repeat some.
- 512x512, radius 64, W 16, half life N/12, box64:

| N per pixel | seed 1 | seed 2 |
| --- | --- | --- |
| 2,000 | 36.34 | 35.33 |
| 8,000 | 30.21 | 30.22 |
| 32,000 | 28.94 | 28.94 |

- Same size, 8,000 per pixel, other inputs: rotated by 180 degrees 30.18, transposed 30.19, new shuffle 1 30.19, shuffle 2 34.54, shuffle 3 30.22.

Both seeds on one input gave nearly the same picture and orientation. Rotating or transposing the input changes the orientation, so the input's initial noise picks it: the start at T 1e8 does not erase the input.

Conclusion: trapping is real (shuffle 2 ended in a different layout that scores 14% worse). The 30.2 layout, reached from the other inputs, still has two red areas and keeps them under four times slower cooling, which suggests the score likes them apart. That is not proof: it could be a trap that is easy to fall into. At 32,000 per pixel there are also wavy ripples along the green edges, not yet investigated.

### Blind test 14: brightness weight 1 against 16

The owner said weight 1 in the labeled comparison was the prettiest, without knowing why. Two new shuffles, seed 2, each sorted with weights 1 and 16 (5,400 per pixel, T 1e8, mirrored, radius 512). A and B share an input, as do C and D. All pass the judge's pixel check.

```
A is w16_b
B is w1_b
C is w16_c
D is w1_c
```

Predictions before the owner answers. looks_score: D, A, C, B. Edge ratio: D, B, C, A. Claude by eye (not blind): D, A, C, B.

Owner's answer: A best, "the colors almost seem like they get conjured from the black void in the bottom-right corner, almost like a painting". B bad for its diagonal stripe from the top middle to the middle left. C has a small teal patch at the bottom left that is out of place in the green. D has small red and orange patches at the bottom, out of place with a large red area already at the top right. No order given among C and D. Claude agrees with all four; D's orange is the faintest.

A is weight 16 and B weight 1 on the same input, C weight 16 and D weight 1 on the other. So the labeled preference for weight 1 did not repeat blind, and keeping 16 is fine. Guess: the layout, which the input's noise picks, matters more to the owner than the weight. All three predictions put D first, so they missed; looks_score and Claude did put B last.

Follow-up: the owner asked for a second look at A against D, and noted that D has one large magenta at the top and only a tiny one at the bottom, while A has two massive ones (bottom, top right) that could have been merged. Claude agrees, and after the answer still leans slightly to D (calmer, magenta gathered, no second cyan), while granting A the stronger composition. D's flaws: the red patch and brown arc at the bottom, and a fairly straight edge on the left of the top right red.

The owner also finds a near 90 degree corner in A, at the bottom left where red meets magenta, and the constant width of D's blue band, each a little distracting. Claude agrees with both. A's corner sits roughly a radius (512) above the bottom edge; whether mirrored borders cause it is a guess, not tested.

## Is there still structure one radius in from mirrored edges? (2026-12-03)

Claude guessed that A's corner in blind test 14 came from the edges. Design: 512x512, W 16, hot annealing, 8,000 per pixel, 12 shuffles, radius 48, 64 and 96, with clipped, mirrored and wrapped windows (builds of the border experiment above). For each distance from an edge, the mean size of the second difference across that direction (Gaussian sigma 3), over all four edges. Script: commit d34e868 (deleted afterwards).

Value at distance r relative to the mean at r-14 and r+14:

| radius | clipped | mirrored | wrapped |
| --- | --- | --- | --- |
| 48 | 1.26 | 1.01 | 1.01 |
| 64 | 1.33 | 1.02 | 0.99 |
| 96 | 1.52 | 0.99 | 0.99 |

Clipped windows have a sharp peak exactly at r (the positive control). Mirrored ones have none, so the guess was wrong as far as lines go. The profiles do show that mirrored runs have broadly more curvature within about 1.5 r of an edge than in the middle (roughly 15%), and that wrapped runs are flat and about 20% lower throughout. The averaging would not show a single corner.

## A fan shaped start, and wrapped borders with hot annealing (2026-12-03)

4096x4096, radius 512, W 16, T 1e8, half life N/12, 5,400 per pixel, seed 2. All pass the judge's pixel check.

- Fan start on shuffle 2 (hue by angle around the bottom right corner, lightness by distance; script in commit 41c84f6, deleted afterwards), for all pixels and for a random 10% of them, mirrored: both gave the common mirrored layout (looks_score 3.308 both), with the black corner at the bottom right but two red areas. So a hint picks the orientation, but did not give the composition of blind test 14 A, which came from this shuffle without a hint.
- Wrapped borders (build of the border experiment), shuffles 2 and 3: clearly worse, with sharp circular arcs and many repeated areas (looks_score 4.34 and 4.24 against 3.2 to 3.4 mirrored). This contradicts the expectation from the 512x512 curvature profiles that wrapping would look calmer. Why the arcs survive the annealing here is not known.

Owner's reaction to the fan and wrap sheet: agrees that both wrapped results look far busier, so worse.

## Warm start between camera frames (2026-12-03)

Stand-in for a camera: input/elephant.png panned 4 pixels a frame at 320x180 with noise (sigma 3 of 255), 11 frames. Cold sorts each frame from the raw picture. Warm ranks the previous output and the new frame by the Morton code of their colors and puts each new color where the previous color of the same rank was. Box sorter radius 15, greedy. Means over frames 1 to 10, seeds 1 / 2. Script: commit b99cf9a (deleted afterwards).

| attempts per frame | score cold | score warm | change between frames, cold / warm |
| --- | --- | --- | --- |
| 2e6 | 37.7 / 37.9 | 18.8 / 18.6 | 2.10 / 1.03 |
| 1e7 | 16.3 / 16.1 | 13.9 / 13.9 | 1.64 / 0.71 |
| 5e7 | 8.7 / 8.8 | 12.9 / 12.9 | 1.41 / 0.51 |

(Change: mean absolute difference per channel between consecutive outputs, in score units.) Warm helps a lot with little time and halves or better the flicker, but with much time it ends worse. In the pictures the warm runs keep a layout with white on both sides of the blue, so two borders, where cold has one. Guess, not tested: the greedy sorter cannot leave the layout it inherits. The live demo's attempts per frame were not measured here.

Follow-up (owner: the gap is only about whether white ends up left of the blue). Per frame at 5e7 attempts, seeds 1 / 2 nearly identical. Cold has white in the whole left tenth on frames 0 to 5 and scores 11.4 to 12.4. From frame 6 that white shrinks (share 0.96 down to 0.39) and cold scores 4.7 to 7.6. A warm chain keeps the left white on all frames: it scores 11.0 to 11.9 on frames 1 to 6 (no worse than cold with the same layout), then rises to 18.3 at frame 10 while cold falls to about 6. So the owner is right: the gap is the inherited layout, not worse sorting. Not tested: a warm chain that starts one-sided (none of 8 seeds gave one on frame 0).

## Letting the warm start change its layout (2026-12-03)

Same panning frames, radius 15, seeds 1 / 2 agree to 0.3. Mean score over frames 1 to 10 (frame 10 in brackets). Script: commit ee8eb26 (it reads tools/warm_start.py's definitions from a copy; deleted afterwards). Annealing half life is attempts / 12.

| variant | 1e7 per frame | 5e7 per frame |
| --- | --- | --- |
| cold | 16.2 (14.8) | 8.7 (6.1) |
| warm | 13.9 (19.4) | 12.9 (18.3) |
| warm, 10% of pixels shuffled | 14.6 (20.0) | 12.8 (18.2) |
| warm, 50% shuffled | 14.8 (20.3) | 12.8 (18.2) |
| warm, annealing T0 1e5 | 13.9 (19.4) | 12.9 (18.3) |
| warm, annealing T0 1e6 | 14.0 (19.5) | 12.8 (18.3) |
| warm, annealing T0 1e7 | 14.8 (20.2) | 13.0 (18.5) |

None changes the layout; they only add flicker. Cold starts from the camera picture itself, not from a shuffle, so its layout follows the picture; warm keeps the layout of frame 0's picture (a reading of these results, not tested separately). Live rate at 320x180: about 830e6 attempts/s (from 1e7 and 2e9 attempt runs), so a 60 FPS frame has at most about 1.4e7. There warm wins on average and flickers half as much, but falls behind as the scene moves, so it would need resets. Not added to the demo.

## Warm start on the real camera (2026-12-03)

Temporary three panel demo (camera, from scratch, from previous), 320x180, radius 15, not committed. The first version was broken: it counted frame preparation against the sorting time, so the scratch panel got one step every frame and the warm panel occasionally did, which the owner saw as static. Fixed by giving each 8 ms of sorting (8.4e6 attempts each). Camera pointed at the ceiling, static scene, 600 frames: score scratch 3.09, warm 1.23; mean change between frames 1.75 and 1.76 (camera itself 0.34), so on this scene warm does not flicker less. No frames with low work or visible grain jumps after startup. The window ran at about 19 FPS with two sorters and two CPU scores per frame.

The plain demo: `--fps 60` reached 42.8 FPS with 233 steps (6.7e6 attempts) per frame; `--fps 30` 27.9 FPS with 566 steps. So 60 FPS is not reached; the cause was not profiled.

Owner's verdict after trying the fixed window: much prefers from scratch, "since it actually really reacts to the camera". Warm start is not added.

## Why the demo missed 60 FPS (2026-12-03)

`pixel-sorter-demo --frames 300 --scale 2`, 320x180, power saver. Before: 45 to 46 FPS at `--fps 60`, 28 at 30. Timing each part of a frame showed:

- The CUDA sorter waited for the GPU only every 2^23 attempts (292 steps, about 10 ms), and the demo's deadline only takes effect at a wait. Now 2^20 (about 1.2 ms). At 256x256, 20e6 to 2020e6 attempts, three runs each: 849 to 887 million attempts/s with 2^23, 832 to 868 with 2^20, no measurable difference; also none at 512x512 between 2^23, 2^21 and 2^20 (these timings include 2.2 and 2.0 billion/s outliers from the first run of each). Same seed, byte identical output.
- The single threaded color conversions took about 5 ms each way per frame (resize + encode 5.3, decode + compose 5.1); with cv::parallel_for_ 1.8 and 1.4.
- Copying the pixels back and freeing the sorter was not counted against the frame.

After: 58.5 to 58.7 FPS at 60 (252 to 264 steps per frame), 29.5 at 30 (731 steps, was 577). The rest of the gap to 60 was not examined.

Owner saw nearly unsorted frames flash by at `--fps 60 --scale 5`. 600 frame recordings at scale 3 and 5 had none after startup (at least 148 steps from the 1st percentile up), but the second frame got 1 step after the first took 160 to 170 ms to show: the demo subtracts the previous frame's display time from the sorting time. Guess: the same happens on any later display stall. Every frame now sorts for at least a quarter of the frame duration.

## One frame of delay in the demo (2026-12-03, the owner's idea)

The owner suggested a frame or two of latency so GPU work can queue up, guessing that waiting on GPU round trips costs much. Round trips within sorting cost little (the 2^23 against 2^20 measurement above), but the GPU sat idle while a frame was shown. Now each frame is sorted on another thread while the previous one is shown (one frame of delay). `--scale 5 --frames 400`, camera at the ceiling, runs alternating old / new, mean steps per frame:

| --fps | old | new | FPS old / new | score old / new |
| --- | --- | --- | --- | --- |
| 60 | 252, 196 | 366, 363 | 58.8, 57.5 / 58.5, 58.1 | 3.5, 3.9 / 3.1, 3.0 |
| 30 | 646, 654 | 844, 813 | 29.4, 29.3 / 29.5, 29.7 | 2.5, 2.5 / 2.5, 2.4 |

At 60 FPS 365 steps are about 10.5e6 attempts, roughly 12.7 ms of the 16.7 at 830e6 attempts/s; where the rest goes was not measured. A second frame of delay was not tried.

Owner, after trying it: "I don't feel that one frame of lag really".

Where a 60 FPS frame goes (median, from frame start; `--scale 5`, 400 frames): sorting thread starts at 1.45 ms, picture encoded and sorter created at 3.3, stepping ends at 15.85, pixels back at 16.35, sorter freed at 16.7. So 12.5 ms of sorting, 36 us a step. Margin 1 / 1.5 / 2 ms, two alternating runs: 57.2, 58.0 / 58.4, 58.5 / 58.3, 58.4 FPS and 339, 342 / 336, 331 / 324, 320 steps. Now 1.5 ms. Not tried: preparing the next picture during the previous sort, which could save up to about 3 ms for more delay.

## Preparing the next frame during the sort (2026-12-03)

The owner allowed more delay: "the video already has easily 100+ ms of delay anyways". The next camera frame is now downscaled and encoded while the current one is sorted. `--scale 5 --frames 400`, two alternating runs, steps per frame old / new: at 60 FPS 325, 324 / 390, 388; at 30 FPS 790, 779 / 845, 842. FPS unchanged (about 58 and 29.7).

The camera delivers 30 FPS at 640x480 (`v4l2-ctl --list-formats-ext`), so at `--fps 60` each camera picture is sorted about twice. Where the 100+ ms of delay the owner sees comes from was not measured.

## A third frame of delay (2026-12-03)

The sorting thread now only steps; the next frame's sorter is created, and the previous result copied back and freed, on the main thread meanwhile. `--scale 5 --frames 400`, two alternating runs, steps per frame before / after: at 60 FPS 388, 385 / 404, 403 (58.1 / 58.4 FPS); at 30 FPS 846, 841 / 861, 849. So about 4% at 60 and 1% at 30. A 0.5 ms margin instead of 1.5 gave 429, 422 at 60 but 57.6 FPS, so 1.5 stays. `--cpu` and `--blur` still run. Delay frames are used up as a way to more sorting: about 97% of the time left after the margin now goes to stepping (404 steps of 36 us is 14.7 of 15.2 ms).

## Where the time goes in the live camera demo (2026-12-03)

320x180, radius 15, `--scale 5`, power saver. Stage times come from temporary timers around each stage (400 frames, medians of two runs, not committed), the camera numbers from a small OpenCV program, and the GPU numbers from `nsys` and from throughput runs.

### Camera (640x480, reports 30 FPS)

| | measured |
|---|---|
| time between pictures, as configured (`exposure_dynamic_framerate=1`) | 51.7 ms (19 FPS) |
| the same with `exposure_dynamic_framerate=0` | 32.6 ms (30 FPS) |
| driver timestamp to `read()` returning (V4L2 backend) | 32.5 ms |
| picture waiting in the grabber until the demo picks it up | 25 ms on average, up to 52 ms |

In the room light of that day the camera lowered its own frame rate to 19 FPS to expose longer, so at `--fps 60` each picture was sorted about three times. The setting was restored after the test. The GStreamer backend that OpenCV picks by default has the same intervals as V4L2.

From exposure to the window at `--fps 60`: exposure time (not measured) + 32.5 ms until it arrives + 25 ms waiting + 33 ms in the demo (two frames) = about 90 ms plus exposure, plus the compositor and display (not measured). The delay seen when waving a hand is mostly the camera's. The assumption that the driver timestamp marks the start of the readout was not checked.

### CPU, per 16.7 ms frame at 60 FPS

| main thread, showing the previous frame | ms | main thread, preparing the next one | ms |
|---|---|---|---|
| get_pixels | 0.20 | grab latest picture | 0.18 |
| free sorter | 0.30 | resize 640x480 to 320x180 | 1.2 |
| score on the CPU | 1.1 | encode to Oklab | 0.67 |
| decode to BGR | 0.56 | create sorter | 1.2 |
| compose, upscale, text | 1.35 | | |
| imshow | 0.83 | wait for the sorting thread | 0.01 |
| waitKey (draws the window) | 7.1 | sleep | 1.0 |

The sorting thread starts in 0.14 ms and steps for 15.2 ms (31.8 ms at 30 FPS). The main thread is nearly full at 60 FPS: it adds up to about 15 ms of the 16.7, half of that `waitKey`. This does not cost sorting time, as both threads run at once, but there is little room for more work on the main thread. At `--scale 2` `waitKey` takes 2.9 ms and imshow 0.23 ms, and the main thread waits 6.5 ms for the sorter.

A first version of this table had `waitKey` at 2.7 ms. Those runs were most likely made while the screen was locked after 5 idle minutes, when there is no window to draw. Timings with a window now run under `gnome-session-inhibit --inhibit idle`.

### GPU, and a faster vertical pass

`ncu` showed the vertical pass taking most of each step on a camera sized image: 49 us against 11 us for the horizontal pass and 8 us for the swaps (profiled kernel durations, which are inflated). Its chunks were at least 64 rows long, so 180 rows made 3 chunks per column and only 960 threads in the whole pass. Each thread waits on memory most of the time, so so few of them leave the GPU idle. The minimum is now `max(16, radius / 4)`. A smaller chunk gives more threads, but every chunk first adds up 2 * radius + 1 rows, which is why large radii need longer chunks.

Millions of attempted swaps per second, outputs byte identical in every case:

| image, radius | 64 (before) | 32 | 16 | 8 | max(16, r/4) |
|---|---|---|---|---|---|
| 320x180, 15 | 800 | 1060 | 1290 | 1400 | 1310 |
| 320x180, 64 | 725 | 900 | 1010 | 1050 | 1020 |
| 512x512, 4 | 2140 | 2300 | 2390 | 2390 | 2395 |
| 512x512, 16 | 1990 | 2220 | 2260 | 2140 | 2260 |
| 512x512, 128 | 1660 | 1750 | 1535 | 1170 | 1735 |
| 1024x1024, 32 | 2390 | 2400 | 2350 | 2260 | 2260 |
| 64x64, 4 | 97 | 143 | 193 | 230 | 193 |

A minimum of 8 would be 7 to 20% faster still on the smallest cases but slower at 512x512 radius 16 and above, so 16 stayed. The 4096x4096 image is unaffected, as its chunks are 256 rows anyway. In the demo, steps per frame went from 399 to 631 at 60 FPS and from 850 to 1351 at 30 FPS (old and new builds alternated, screen awake). The throughput table was repeated the same way for 64 and max(16, r/4), with the same results within 5%.

After the change a traced step is 8.2 us vertical, 6.5 us horizontal and 4.1 us swaps. `nsys` also shows a 7 to 9 ms GPU idle gap in every frame, while the new sorting thread sits in `cuKernelGetName`. The demo does not call that, and the untraced demo does 632 steps, about 14 ms of GPU work in 15.2 ms of stepping, so the gap is taken to be the tracer's own cost per new thread (inferred, not proven). The 1.5 ms margin at the end of the frame is the other regular gap.

`compute-sanitizer --tool memcheck` is clean at radius 4, 15 and 128 on 320x180, and `racecheck` on 64x64 and 320x180 for short runs. A `racecheck` run of 200,000 attempted swaps on 64x64 ends with "process didn't terminate successfully" and no further message, with and without this change, while 80,000 passes. Its cause is not known (guess, from a later measurement: racecheck can need over 9 GB, so it was probably killed for lack of memory).

## Swap schedule of the greedy CUDA sort (2026-12-03)

The profile showed the swaps are only about a fifth of a camera sized step, the rest being the recompute of the neighbor totals. The old result that `--cuda-swap-passes 1` is best had been marked invalid (a bug fixed since). Re-measured with temporary code that read a schedule from an environment variable (not committed). Box score, greedy, 2 or 3 seeds.

1. **Constant pass counts, equal time.** 8 passes scored 20.3 against 27.0 for 1 pass on 320x180 at 15 ms, but 10.5 against 9.1 at 1 s. At equal attempts every extra pass is worse, by 14 to 21%.
2. **Many passes first, then fewer** was often worse than both constants. The cause: the first steps decide the result. 8 passes for only the first 10 attempts per pixel left the 512x512 score 12% worse after 16,000 attempts per pixel, and 8 passes for the first 100 as bad as 8 passes throughout. The score ratio stayed about the same at every later count, so the guess is that the large scale layout forms then and is not repaired afterwards.
3. **So the reverse.** 1 pass up to 100 attempts per pixel and then 8 scored the same as 1 pass throughout at equal attempts (25.56 against 25.57, 6.97 against 6.96), so late passes are free. Fewer than all pairs per step at the start lowered the final score further, by 4 to 10% at equal attempts.

The schedule chosen, by attempted swaps per opaque pixel: a sixteenth of the pairs per step below 1, a quarter below 3, all pairs with 1 pass below 30, then 16 passes. Going down to a 64th at the start was worse on short runs, and the other variants near this one were within a few percent. Step times for equal time comparisons were fitted per image as a + b * passes (320x180: 17.4 us + 6.0 us).

| image, radius, time | 1 pass (before) | 8 passes | schedule |
|---|---|---|---|
| 64x64, 4, 15 ms | 20.9 | 14.5 | 13.2 |
| 320x180, 15, 8 ms | 37.4 | 26.1 | 22.2 |
| 320x180, 15, 15 ms | 26.9 | 20.3 | 15.8 |
| 320x180, 15, 1 s | 9.14 | 10.48 | 8.27 |
| 512x512, 16, 0.1 s | 14.2 | 10.6 | 8.36 |
| 512x512, 16, 4 s | 3.91 | 4.05 | 3.38 |
| 1024x1024, 32, 3 s | 5.66 | 4.75 | 3.85 |

Further checks, all with the built default:

- 4096x4096 all colors, radius 128, one seed, equal attempts: 340 per pixel 22.43 to 21.33 in 8.6 to 5.9 s, 2,000 per pixel 8.75 to 8.17 in 46 to 29 s. By eye at 1200 px I see no new artifacts.
- The elephant at 320x180, radius 15, at equal estimated time: 8 ms 14.75 to 12.04, 15 ms 12.64 to 11.06, 32 ms 11.32 to 10.51. Same layout per seed, less grain by eye.
- input/palette.png, radius 2, 4 and 8, median of 10 seeds: within 4% either way.
- Annealing (the 340 per pixel recipe, judged at radius 512): the whole schedule 62.2 against 58.2 before, the fresh start alone 57.2, the late passes alone 59.3. The passes hurt and the fresh start is within the seed spread, so **annealed runs are unchanged**.

The schedule was first the default only when not annealing, with `--cuda-swap-passes 1` as the old behavior. It is now `--cuda-swap-schedule`, a function of the progress (see below), where `1` gives the old behavior byte identically. Not tried: the CPU sorter, which keeps its sums current anyway.

### Controls: a noise image and a photo

A noise image of the elephant's size (512x331, every color different) against the elephant, radius 16, equal attempts: the schedule was 0 to 3% better on noise but up to 6% worse on the elephant at 300 to 1,000 attempts per pixel, equal from 4,000. Split: the fresh start helps both or does nothing; the late passes are free on noise at 300 per pixel and cost up to 6% per attempt on the elephant. So "late passes cost nothing" holds for evenly spread colors, not for every image (guess: the many near equal colors of the flat white; not tested). They still win on time.

At equal estimated time, on the Kodak parrots photo (`kodim23.png` from r0k.us/graphics/kodak, 768x512), the elephant and the noise, 16 passes from 30 per pixel was compared with 4, 8 and 32 passes and switch points of 100 to 1,000, at 0.05 to 3 s. It was the best or within 0.5% of the best on the photos, and within 2.3% on the noise, so it stays the default. Against one pass throughout (both with the fresh start) it scored 8 to 27% lower on the photos at 0.05 to 0.2 s and 0.7 to 8% at 0.8 to 3 s.

## Swap schedule while annealing (2026-12-03)

512x512, radius 16, T0 3e6; half lives of 4,000, 1,000 and 250 per pixel with 80,000, 20,000 and 5,000 attempts per pixel, 4 seeds. The fresh start did nothing or hurt (4% at 20,000). 4 passes throughout were 3 to 8% worse. Switching to 4 or 16 passes after 6, 8, 10 or 12 half lives gave the same scores to three digits: by then swaps are rare, so the totals hardly change between passes. Time at 80k/4k: 10.8 s to 6.0 s (6 half lives), same score 2.11. The 4096 recipe (T0 1e8, half life N/12, 340 per pixel, radius 512): 58.19 in 10.3 s to 57.83 in 8.3 s; switching after 4 half lives 58.45 in 7.6 s, and an earlier trial at 100 per pixel (3.5 half lives, still hot) 59.3. Default for annealing: `0:1,30:1,6h:16`.

### Endings of an annealed run, from savestates (2026-12-04)

512x512, radius 16, T0 3e6, half life 4,000 per pixel, 80,000 per pixel, 4 seeds. A run was stopped at 4,000, 8,000, 12,000 or 20,000 per pixel and resumed from the saved image (`--cuda-swap-schedule 1`, same total attempts, unchanged branch restarted too) with another half life, a 4 times reheat, or greedy.

| Branch at (per pixel) | unchanged | 2x faster | 2x slower | 4x slower | reheat 4x | greedy |
|---|---|---|---|---|---|---|
| 4,000 | 2.207 | 2.196 | 2.294 | 2.963 | 2.599 | 2.220 |
| 8,000 | 2.207 | 2.214 | 2.247 | 2.609 | 2.376 | 2.229 |
| 12,000 | 2.208 | 2.210 | 2.233 | 2.428 | 2.270 | 2.219 |
| 20,000 | 2.212 | 2.211 | 2.220 | 2.270 | 2.223 | 2.211 |

The unbroken run scored 2.211, so restarting costs nothing. No ending was better by more than 0.5%. Slower cooling and reheating are worse because the budget ends before they have cooled. Quenching after one half life loses only 0.6%, so what annealing gains over greedy (about 3.4) is mostly decided early. The greedy tail still has to be long: from the 4,000 state, 30,000 greedy attempts per pixel give 2.465 and 76,000 give 2.22.

Since greedy tails run well on 16 passes, the annealing schedule was also tried switching earlier than 6 half lives (80,000 per pixel, half life 4,000): after 3, 2 and 1 half lives scored the same 2.21, in 4.8, 4.5 and 4.3 s against 5.6 s; the same at a quarter of the length (1.2 s against 1.7 s, 2.89). The default stays at 6 half lives, because the 4096x4096 recipe (hotter, T0 1e8) already lost a little when switching after 4. The right threshold is probably a temperature rather than a count of half lives (not tested). For this 512x512 configuration, pass `--cuda-swap-schedule 0:1,30:1,1h:16`.

## The foggy gradient start image against today's best (2026-12-04)

The owner asked to compare the first image they called foggy (gradient start, blur sorter, 330e9 attempts, kept as agent-workspaces/pixel-sorter-bench/proto/long_gradient_full.png) with the best of today. Longer than usual on purpose: the same 330e9 attempts for `tools/multires.py --factor 4 --small-radius 64 --small-attempts 92000000000 --refine-attempts 238000000000` (260 s) and for the box sorter at radius 128 from shuffled (266 s), seed 1 each, 4096x4096 all colors. All pass the judge's pixel check. Lower is better.

| image | box128 | box512 | blur | looks_score |
| --- | --- | --- | --- | --- |
| foggy (gradient start, blur sorter) | 5.05 | 51.3 | **0.108** | 8.73 |
| multires, box sorter | **3.56** | **23.2** | 0.149 | **4.15** |
| radius 128 only, box sorter | 3.87 | 157 | 0.119 | 12.7 |

The best box128 of any saved 2 minute run was 3.86. By eye (Claude, not blind) the multires image is calmer than the foggy one, with less black and fewer worm shaped details, but has a row of repeated scallops along the top and grayish patches inside several areas. The radius 128 only image comes close to the foggy one on the blur score while repeating colors all over, so the blur score says little about large scale arrangement (as noted under "Gradient start"). Not tried: the gradient start with today's box sorter.

## Starting layouts for the box sorter (2026-12-04)

512x512 all different colors, radius 16, from each start, 3 seeds. Starts: "x then y" is columns by x, each column by y (Oklab L, a, b, hue); color wheel is hue by angle and lightness by distance from the middle; hilbert is a 3D Hilbert order of color along a 2D Hilbert curve of the image. box64 is a wider radius that catches repeated areas.

| start | box16, 5,000/px | box16, 80,000/px | box64, 80,000/px |
| --- | --- | --- | --- |
| shuffled | 5.75 | 3.17 | 130 |
| a then b | 4.58 | **2.72** | 45 |
| a then L | 4.70 | 2.89 | 39 |
| L then a | 5.08 | 3.25 | 41 |
| L then hue | 5.25 | 3.47 | **31** |
| hue then L | 5.04 | 3.21 | 46 |
| color wheel | **4.57** | 2.82 | 42 |
| hilbert | 5.38 | 3.12 | 77 |

At 4096x4096, radius 128, 330e9 attempts (264 s), the a then b start with the box sorter scored box128 **3.00**, box512 42, against 3.56 / 23 for sort small then enlarge and 3.87 / 157 from shuffled: the lowest box128 so far. At 5,400 per pixel it had been worse than sort small then enlarge (4.28 against 3.86, 2026-12-03), so the order depends on the length. By eye (Claude): hardly any small tendrils or repeats, but long ridges remain (dark and pale diagonals) and black pools are strong.

### Full size scores (4096x4096, 330e9 attempts, seed 1)

| image | box128 | box512 | blur | looks_score |
| --- | --- | --- | --- | --- |
| a then b start | 3.00 | 42.2 | 0.116 | 7.79 |
| sort small from a then b, enlarge (multires with `--small-temperature 0`) | 3.09 | 33.9 | 0.130 | 6.58 |
| color wheel start | 3.09 | 40.6 | 0.113 | 5.22 |
| sort small then enlarge (shuffled) | 3.56 | 23.2 | 0.149 | 4.15 |
| shuffled start | 3.87 | 157 | 0.119 | 12.7 |
| foggy (a then b, blur sorter) | 5.05 | 51.3 | 0.108 | 8.73 |

The owner finds the a then b start with the box sorter the best looking so far (before seeing the color wheel and the gradient small stage).

**Owner (not blind):** the color wheel looks awful because of its pronounced wheel shape. They cannot choose between the a then b start and the gradient small stage: very similar, both with three distracting black patches in about the same places, the latter perhaps a tiny bit smoother for lacking the pinkish diagonal from the center to the top right. The color wheel had the best looks_score of the three, so looks_score was wrong again.

### Can the black be dithered instead of pooled? (2026-12-04, the owner's idea)

1024x1024, radius 32, a then b start, 19,700 attempts per pixel, seed 1. Imitates a lightness weight below 1 without code: the sorter gets a copy with L compressed toward its mean by s, then the real colors are put in the same places. Box32 / box128 of the real colors: s=1 3.04 / 43; s=0.5 4.55 / 69; s=0.25 11.6 / 120; s=0.1 49.9 / 169.

By eye it does not dither: the less lightness counts, the more dark and light separate into alternating stripes, so the black spreads as many dark bands instead of a few pools (preview `proto/dark_dither_preview.png`). Guess at why: colors are then arranged almost by a and b alone, and the free lightness still has to be locally smooth, which stripes satisfy. A different start alone should not keep the black scattered either, since a dark pixel among light ones raises the box error and the sorter gathers them (not tested).

## Do small runs rank layouts like 4096 does, and can the dark colors be placed? (2026-12-04)

Box sorter, 19,700 attempts per pixel (as 330e9 at 4096), 2 seeds, 512x512 radius 16 and 1024x1024 radius 32, judged at the sorter's radius ("box") and 4x it ("wide"). "dark W N%" puts the darkest N% in order of lightness along the left edge, a corner, the frame or the center, and the rest by a then b. Script: a one off in the session scratchpad.

```
512 shuffled                     box 3.923 [3.997, 3.85] wide 141.1
512 a then b                     box 3.167 [3.159, 3.174] wide 45.41
512 color wheel                  box 3.267 [3.264, 3.27] wide 41.92
512 multires                     box 3.782 [3.884, 3.68] wide 22.83
512 multires gradsmall           box 3.241 [3.222, 3.261] wide 34.1
512 dark edge 5%                 box 3.815 [3.808, 3.821] wide 98.57
512 dark edge 15%                box 3.815 [3.774, 3.855] wide 70.01
512 dark corner 5%               box 3.278 [3.284, 3.272] wide 56.72
512 dark corner 15%              box 3.436 [3.493, 3.378] wide 53.29
512 dark frame 5%                box 3.127 [3.176, 3.077] wide 47.1
512 dark frame 15%               box 3.98 [3.969, 3.991] wide 100.8
512 dark center 5%               box 3.343 [3.317, 3.369] wide 53.69
512 dark center 15%              box 3.551 [3.558, 3.544] wide 56.88
512 dark left light right 10%    box 3.976 [3.988, 3.963] wide 116.2
1024 shuffled                     box 3.67 [3.706, 3.634] wide 133.6
1024 a then b                     box 3.05 [3.039, 3.06] wide 43.58
1024 color wheel                  box 3.192 [3.167, 3.217] wide 41.29
1024 multires                     box 3.718 [3.881, 3.554] wide 21.58
1024 multires gradsmall           box 3.153 [3.147, 3.159] wide 34.21
1024 dark edge 5%                 box 3.691 [3.719, 3.663] wide 94.32
1024 dark edge 15%                box 3.794 [3.76, 3.828] wide 68.15
1024 dark corner 5%               box 3.168 [3.173, 3.163] wide 54.56
1024 dark corner 15%              box 3.343 [3.339, 3.347] wide 51.87
1024 dark frame 5%                box 3.086 [3.087, 3.085] wide 45.1
1024 dark frame 15%               box 3.946 [3.945, 3.946] wide 100.1
1024 dark center 5%               box 3.269 [3.287, 3.251] wide 51.9
1024 dark center 15%              box 3.467 [3.461, 3.473] wide 57.98
1024 dark left light right 10%    box 3.877 [3.864, 3.89] wide 116.1
```

- **Small runs are a good proxy.** At 4096 the box order was a then b 3.00, color wheel 3.09 and gradsmall 3.09, multires 3.56, shuffled 3.87; wide: multires 23, gradsmall 34, wheel 41, a then b 42, shuffled 157. Both small sizes give the same order, except that multires and shuffled (3.56 against 3.87, with a large seed spread) can swap. 512x512 takes a few seconds, so screen there.
- **Placing the dark colors did not help.** No dark start beats plain a then b. By eye (`proto/dark_starts_1024.png`) the placed black stays where it was put, as a region mixed with dark blue and red, and further black pools still form elsewhere. So my guess that scattered dark colors cause the pools was wrong or at least incomplete. New guess, untested: black is where many hues meet smoothly, so the sorter makes such meeting points whatever the start.

### Hiding the darkest colors among the others (2026-12-04, what the owner meant)

1024x1024, radius 32, 19,700 attempts per pixel, seed 1. Evenly spread positions (R2 sequence) are made transparent, the lighter colors are sorted around them from a then b, then each hole gets the darkest color whose a and b best match its surroundings. Scattering the darkest 0 / 5 / 10 / 20%: box32 3.07 / 84 / 136 / 211, box128 43 / 117 / 164 / 232. All pass the judge's pixel check. Images `proto/scatter_dark*.png`.

By eye (Claude): from 5% on the black pools are gone, leaving only muted dim seams, and the layout gets a calmer center. At full size the dark pixels are clearly visible as a regular dot screen, denser with the percentage. The box score hates it by construction (a dark dot differs hugely from its neighborhood), so this needs the eye to judge, not the score. Owner: not asked yet.

### Blue noise instead of a lattice (2026-12-04)

Owner: the 5, 10 and 20% lattice images all look awful because of the uniformity; research blue noise.

The reading is collected in "Blue noise" below.

Experiment: as the lattice runs, with positions from void-and-cluster (periodic, sigma 1.5, from random, to convergence). Box32 / box128 within 0.3% of the lattice runs. Images `proto/bluenoise_dark*.png`, zoom `proto/lattice_vs_bluenoise_zoom.png` (lattice 5%, blue noise 5%, lattice 20%, blue noise 20%).

By eye (Claude): at 20% the grain is clearly irregular instead of a screen; at 5% the difference is slight, with short rows still visible (guess: sigma 1.5 is small for dots 4.5 px apart). The dots themselves stay conspicuous: near black on light areas. Next idea, untested: let positions come from the objective (an eye filtered score in linear light) so that dots go where the surroundings hide them.

### Hiding black only among other dark colors (2026-12-04)

Owner: the blue noise versions look better than the lattice but still far worse than the normal sort; hiding black uniformly among all colors is a bad idea, hiding it among other dark colors could still work.

Rearranging only dark pixels of the normal 1024x1024 sort (radius 32, seed 1), matching by a and b so hues stay put; all pass the judge's pixel check. Box32 / box128, normal 3.07 / 43.3.

- Uniform mixing inside a region (darkest 5% by blue noise within the darkest 15%: 11.2 / 51; within 30%: 25.8 / 66; 15% within 30%: 26.2 / 67): sharp outlines around the region, clearly bad (`proto/dark_within_dark.png`).
- Mixing that fades out (each pixel's lightness rank gets blue-ish noise of amplitude strength x max(0, R - rank)): R 15% strength 1: 7.1 / 47; 30% strength 1: 15.4 / 54; 30% strength 2: 29.2 / 67. No outlines; the pools turn into dim grainy areas (`proto/dark_fade.png`).

Claude's order before the owner answered: 15% strength 1, normal, 30% strength 1, 30% strength 2 (the first two close). Owner: none beats the normal sort, all still look quite awful; better not to distribute the black at all. Claude's first pick was wrong.

## Blue noise

Collected 2026-12-04. Unless marked "read", this comes from search results and summaries, not the papers: check a source before building on a number from it.

### What it is

- Noise with little low frequency power. The eye is less sensitive to high frequencies, so error pushed there is hard to see. The name and the analysis come from Ulichney, "Dithering with blue noise", 1988.
- Ulichney judges a pattern by its radially averaged power spectrum: almost nothing at low frequencies, a peak at the principal frequency (one over the mean spacing of the minority dots, so it depends on the density), flat above.

### Ways to make it

- **Void-and-cluster** (Ulichney 1993): move the dot in the tightest cluster to the largest void, density by a Gaussian of sigma 1.5, until stable. https://blog.demofox.org/2019/06/25/generating-blue-noise-textures-with-void-and-cluster/
- **Blue noise masks** (Mitsa and Parker): a precomputed threshold array, any gray level gives a blue noise pattern. https://www.hajim.rochester.edu/ece/sites/parker/assets/pdf/44%20-%20Digital%20halftoning%20technique%20using%20a%20blue-noise%20mask.pdf
- **Direct binary search** (Analoui and Allebach 1992): toggle and swap pixels to lower the eye filtered error against a target. Costly per trial when done naively.
- **Swapping in a mask** (Georgiev and Fajardo 2016): simulated annealing by random pixel swaps under a Gaussian weighted energy (sigma 2.1 as cited by follow up work).
- **Electrostatic halftoning** (Schmaltz et al. 2010): dots as charges that repel each other and are attracted by the image. https://www.mia.uni-saarland.de/Research/Electrostatic_Halftoning/index.shtml
- **Chizhov et al. 2022** (read, 2026-12-03, see the section above): swaps under `||g * (Q - I)||^2`, with incremental updates after accepted swaps. https://arxiv.org/abs/2012.02344

### Color and brightness

- With several dot colors, each set and their union should be blue noise (Wei 2010, multi-class blue noise sampling). https://www.microsoft.com/en-us/research/wp-content/uploads/2009/01/paper.pdf
- Dithering done on gamma encoded values changes the average brightness; do it in linear light. https://www.nayuki.io/page/gamma-aware-image-dithering
- The eye resolves color much more coarsely than lightness (S-CIELAB, see the 2026-12-03 literature section).

### Where it may apply here (ideas, untested unless said)

1. **Hiding dark colors.** Tested: spread over the whole image looks far worse than the normal sort (owner), also with void-and-cluster. Among dark colors only, also with fading, also looks worse to the owner. Closed.
2. **The blur sorter.** It already swaps under a filtered energy, as direct binary search does. Possible changes: blur in linear light, a narrower kernel for lightness than for color, and an eye kernel chosen from the halftoning literature.
3. **Judging grain.** The radially averaged power spectrum of a smooth area minus its gradient could measure how visible the grain is, which the box score cannot.
4. **Swap speed.** Incremental updates around accepted swaps (Chizhov) cost by accepted swaps instead of image size, which could win late in a run.
5. **Camera frames.** Time varying blue noise masks exist (spatiotemporal blue noise, https://cseweb.ucsd.edu/~ravir/stbn.pdf, not read) and might reduce flicker between independently sorted frames.
6. **Starting layouts.** Blue noise placement for any minority set of colors, instead of random or lattice positions.

Not yet looked at: error diffusion, the full Ulichney and Georgiev and Fajardo texts, spatiotemporal blue noise.

### Self-organizing map starts (2026-12-04)

512x512, radius 16, 19,700 attempts per pixel, seed 1. A 32x32 batch SOM learns the colors (60 rounds, neighborhood sigma 12 to 1 from random nodes, or 6 to 1 from an a/b gradient), is enlarged, and the real colors are placed on it by recursive halving. Six SOM seeds each. Box16 / box64: random 3.61 to 3.76 / 21 to 26; a/b init 3.77 to 3.81 / about 23; for comparison a then b 3.17 / 45, color wheel 3.27 / 42. So worse small blemishes, about half the large scale error.

By eye (`proto/som_starts_512.png`): the black gathers in one place at an edge or corner instead of three patches (random 5 and the a/b inits most clearly). Many small greyish blobs remain, and the a/b init maps barely differ between seeds.

### Self-organizing map start at full size (2026-12-04)

4096x4096, all colors, radius 128, 330e9 attempts, sorter seed 1, SOM seed 5 (32x32, random nodes): box128 3.50, box512 22.7, blur 0.155, looks_score 4.17. Against a then b (3.00, 42.2, 0.116, 7.79) and sort small then enlarge (3.56, 23.2, 0.149, 4.15). Image `proto/box_som_330e9.png`.

By eye (Claude): the best yet for the owner's goal. Black appears exactly once, at the top edge, with no black patches anywhere. Flaws: grid like textures in a few places (upper left blue, middle cyan, top right), a white ridge along the bottom, red in two places, soft greyish blobs. Guess: the grids are left from the blocky recursive halving placement.

### Do the tips of the color cloud go to edges by themselves? (2026-12-04, the owner's question)

40 random SOM seeds, no sorting; share of seeds where the node nearest a color is within 1 node of an edge (a random node would be 23% at 32x32). Black 100, green 100, yellow 98, blue 92, magenta 60, white 42, red 38, cyan 22, mid gray 0. At 48x48 (random node: 16%) much the same: black 100, green 100, yellow 92, blue 85, magenta 62, white 30, red 35, cyan 12, gray 2. With 200 rounds instead of 60: black 100, green 100, blue 100, yellow 100, magenta 92, red 42, white 25, cyan 18, gray 0.

So black's place on the edge is not hardcoded and not chance. Most corners of the sRGB cube prefer the edge, the middle gray never does. Why white, red and cyan do less so is open; guess: how sharp each corner is in Oklab.

### A ridge map (2026-12-04)

Oklab image shrunk to 512, Gaussian sigma 5; per pixel the length of the second derivative vector in the sharpest direction minus that in the flattest. The map (`proto/ridge_maps.png`) clearly draws the dark red line from the center to the top right that the owner named, and the pale diagonal of the a then b result. Its mean and 99th percentile do not separate the images (0.014 to 0.018 and 0.049 to 0.055): every sort is full of weak bends. Use it to find lines, not to rank images. A ranking would need to weigh length and straightness; not built.

### Map size and placement jitter (2026-12-04)

512x512, radius 16, 19,700 attempts per pixel, 8 SOM seeds, 60 rounds. "Jitter" adds Gaussian noise of 0.1 color standard deviations to each position's target before the colors are placed. "Dark / light areas": connected regions of the blurred image near the darkest / lightest few percent.

| start | box16 | box64 | dark areas | light areas |
| --- | --- | --- | --- | --- |
| SOM 16x16 | 4.06 | 25.5 | 1.4 | 1.8 |
| SOM 16x16, jitter | 3.75 | 23.9 | 1.2 | 1.8 |
| SOM 32x32 | 3.72 | 23.9 | 1.2 | 1.5 |
| SOM 32x32, jitter | 3.59 | 23.0 | 1.2 | 1.5 |
| SOM 48x48 | 3.45 | 24.1 | 1.1 | 1.4 |
| SOM 48x48, jitter | 3.37 | 23.4 | 1.1 | 1.4 |
| a then b | 3.16 | 45.5 | 2 | 2 |
| color wheel | 3.26 | 42.1 | 1 | 4 |
| shuffled | 4.00 | 149 | 1 | 5 |

Larger maps and jitter both help box16 (the jitter gain is seen in every one of the 8 seeds for 16 and 32).

### A small first neighborhood and more rounds (2026-12-04)

512x512 screen (as above, jitter 0.1, 6 seeds, 64x64 map): the first neighborhood width matters most. Width 3 / 5 / 8 / 14 / 24 (default) / 48 gives box16 2.71 / 2.81 / 2.98 / 3.15 / 3.26 / 3.34, but box64 33.4 / 27.6 / 24.7 / 23.3 / 23.5 / 25.0. By eye the lowest widths fold the map into many repeated patches: box16 rewards that, box64 and the eye do not. Also: 200 rounds helps a little, a final width below 1 helps box16, larger final widths hurt, scaling lightness in the map's distance did not help (0.5 to 2).

4096x4096, radius 128, 330e9 attempts, 200 rounds, final width 1, jitter 0.1, seed 1:

| start | box128 | box512 | blur | looks_score |
| --- | --- | --- | --- | --- |
| SOM 96x96, first width 12 | **2.77** | 23.5 | 0.115 | 4.19 |
| SOM 64x64, first width 8 | **2.89** | 22.4 | 0.126 | 4.23 |
| a then b (previous best box128) | 3.00 | 42.2 | 0.116 | 7.79 |
| SOM 32x32, default | 3.50 | 22.7 | 0.155 | 4.17 |

Both beat the previous best on box128 while keeping repeats (box512) low. Images `proto/box_som64_330e9.png`, `box_som96_330e9.png`. By eye (Claude) the best results so far: black once at the top edge, no black patches, no grid textures. Remaining flaws: soft greyish blobs, and thin ridges running out of the black corner (clearest dark red and dark green in the 96 map). Guess for the blobs: a flat sheet through a solid color cloud has to fold into the grey interior somewhere.

### Blur, reassign, shrink (after FLAS) (2026-12-04)

Barthel et al., "Improved evaluation and generation of grid layouts using distance preservation quality and linear assignment sorting" (arXiv 2205.04255): blur the layout, assign items to positions matching the blurred targets, shrink the blur. Tried with the recursive halving placement as the assignment, from shuffled, 40 to 100 steps, then the 512 screen: box16 3.23 to 3.48, box64 32 to 35 (3 seeds). Worse than the SOM starts on both, so not pursued (the halving assignment is much cruder than theirs, so this does not judge their method).

### Seeds and radius schedules for map starts (2026-12-04)

512x512 screen. Radius schedules after a map start (64x64, first width 8; 4 seeds), total attempts fixed: radius 16 only 2.95/24.0 (box16/box64); 32 then 16: 3.20/23.4; 64 then 16: 3.56/21.7; 24 then 16: 3.09/23.7; 8 then 16: 3.00/24.2; 16 then 12: 2.96/24.1. A wider radius first trades box16 for box64, so keep one radius.

Sixteen seeds each: 64x64 gives box16 2.76 to 3.12, 96x96 gives 2.49 to 2.98. 96 seed 11 (2.49/23.2) and seed 2 (2.62/21.2) are the best; seed 11 has hardly any grey blobs, with colors fanning out from a few points. The seed is worth searching: the spread is far above the sorter's own.

4096x4096 (radius 128, 330e9 attempts) of the two best seeds:

| start | box128 | box512 | blur | looks_score |
| --- | --- | --- | --- | --- |
| SOM 96x96 seed 11 | **2.40** | 22.4 | 0.104 | 4.27 |
| SOM 96x96 seed 2 | **2.54** | 20.6 | 0.114 | 4.05 |

The 512 ranking carried over. Seed 11 (`proto/box_som96s11_330e9.png`) is by eye (Claude) clearly the best image so far: rays of color from a few points, almost no grey blobs, black once in a corner. Seed 2 is calmer in the corners but has a mottled middle.

Larger maps and more rounds, four seeds each (box16/box64 means): 96x96 first width 12 200 rounds 2.71/23.1, 500 rounds 2.65/23.8, 128x128 first width 12 2.59/25.2, 128x128 first width 16 2.77/25.1. All within the seed spread, so 96x96 stays.

A map seed only reproduces a layout with the same code: finding the nearest node with a k-d tree instead of a float32 matrix product (which differs only in about 20 near ties of 20,000) gives seed 11 a different layout (box16 2.85 instead of 2.49), because training amplifies any difference. Seed 11's original map is saved in `~/agent-workspaces/pixel-sorter-bench/maps/`, as are the maps of later good seeds. The k-d tree version is eight times faster.

### Searching map seeds and hill climbing on maps (2026-12-04)

200 seeds (96x96, first width 12, 200 rounds, k-d tree version), 512 screen: box16 median 2.82, 5th percentile 2.63, best 2.55 (seed 2); box64 does not correlate with it (-0.07). The old seed 11 (2.49) beats all 200, so further seed search gains little.

Hill climbing: retrain a good map for 60 rounds with a new random stream, keep the child if box16 (mean of two placement and sorter seeds) drops by 0.01 and box64 stays under 24.5. 120 children per parent. First widths of 6 to 24: not one accepted (such retraining rearranges the map; distance 0.5 to 2 thousand units). First widths 1 to 5: seed 11 went 2.49 to 2.35, seed 2 went 2.55 to 2.35, almost all gains from widths 1 to 2. box64 rose by 1 to 2 towards the limit, so part of the gain is that trade.

Full size results of the climbed maps (4096x4096, radius 128, 330e9 attempts, placement seed 1):

| start | box128 | box512 | blur | looks_score |
| --- | --- | --- | --- | --- |
| climbed seed 11 | **2.26** | 23.7 | 0.099 | 4.31 |
| climbed seed 2 | **2.28** | 23.5 | 0.100 | 4.36 |
| a then b (gradient start) | 3.00 | 42.2 | 0.116 | 7.79 |

### Blind test 15 (set up 2026-12-04, answered below)

`~/agent-workspaces/pixel-sorter-bench/blind15/`. A = SOM 64x64 (`box_som64_330e9`), B = climbed seed 11, C = gradient start (`box_gradstart_330e9`, the owner's current favorite), D = climbed seed 2.

Predicted by looks_score (best first): A, B, D, C. Predicted by Claude by eye: B, D, A, C.

## Annealing the Cortex palette on several radii at once (2026-12-04)

256 pixels allow far more search than any large image. A small C++ simulated annealer (random start, swaps of opaque pixels, geometric temperature 3 to 0.0003, 2e8 moves, about 100 s a run) minimizes a weighted sum of the judge's box scores at several radii, each weighted by one over the reference recipe's score there. Code: commit 4196ae1 (tools/anneal_palette.{cpp,py}). 8 seeds per objective, medians:

| | r1 | r2 | r4 | r8 | r12 |
| --- | --- | --- | --- | --- | --- |
| reference recipe | 11.23 | 20.73 | 51.44 | 224.4 | 506.1 |
| radii 1, 2, 4 | 9.90 | 18.70 | 50.66 | 238.9 | 518.6 |
| radii 1 to 8 | 10.58 | 19.29 | 51.49 | 231.8 | 512.2 |
| radii 1 to 12 | 10.26 | 19.10 | 51.84 | 232.9 | 512.1 |

At radius 1 alone, 3e6 annealing moves already give 13.85, against a median of 20 for greedy runs from shuffled. By eye (Claude) all are very clean: one dark corner, magenta in a corner, even ramps. The best layouts of the 1 to 8 and 1 to 12 objectives (different seeds) are almost the same arrangement, a hint that it is near the optimum (guess).

### Blind test 16 (set up 2026-12-04, answered below)

`~/agent-workspaces/pixel-sorter-bench/blind16/`. A = radii 1 to 8 seed 2, B = reference recipe, C = radii 1, 2, 4 seed 3, D = radii 1 to 12 seed 7. Predicted by the sum of normalized scores at radii 1 to 12 (best first): A, C, D, B. Predicted by Claude by eye: D, A, B, C.

## Sorting two radii at once (2026-12-04, prototype)

For fixed pixel positions, a swap's change of a weighted sum of box errors depends only on the same weighted mix of the two box means (the squared terms cancel). So the CUDA sorter can optimize several scales by running the box passes once per radius and mixing the means before the swap kernel. Prototype: `MULTISCALE=r,w` mixes radius r with weight w into the kernel radius (code: commit cf74e04, then reverted). 512x512, 19,700 attempts per pixel, one pass per step, mean of 2 seeds:

| start | objective | box4 | box16 | box64 |
| --- | --- | --- | --- | --- |
| shuffled | 16 | 1.72 | 4.34 | 154 |
| shuffled | 0.9 of 16, 0.1 of 64 | 1.87 | 3.63 | 85 |
| shuffled | 0.7 of 16, 0.3 of 64 | 2.00 | **3.14** | 44 |
| shuffled | 0.5 of 16, 0.5 of 64 | 2.48 | 3.42 | 33 |
| shuffled | 64 | 4.70 | 6.79 | 24 |
| climbed map | 16 | 1.67 | 2.34 | 24.4 |
| climbed map | 0.7 of 16, 0.3 of 64 | 1.83 | 2.46 | 23.7 |
| climbed map | 0.3 of 4, 0.7 of 16 | 1.52 | 2.36 | 24.6 |
| climbed map | 0.6 of 4, 0.4 of 16 | **1.41** | 2.44 | 24.7 |

From shuffled, adding the wider radius improves even the narrower radius's own score by 28%: it steers the swaps toward a better large scale layout, which a single radius cannot see. With a good starting layout there is little left for it to fix.

Full size (4096x4096, 330e9 attempts, one pass per step, about 770 s each against about 270 s for one radius, since there are twice the box passes and one pass per step):

| start | objective | box32 | box128 | box512 |
| --- | --- | --- | --- | --- |
| shuffled | 0.3 of 512, 0.7 of 128 | 1.95 | **2.79** | 34.2 |
| climbed map | 0.3 of 512, 0.7 of 128 | 1.79 | 2.37 | 23.0 |
| climbed map | 0.5 of 128, 0.5 of 32 | 1.44 | 2.30 | 23.9 |
| climbed map | 128 only (default schedule) | 1.64 | 2.26 | 23.7 |

From shuffled it beats the gradient start (3.00) and plain shuffled (3.87), with no engineered layout at all. From the climbed map it gains nothing at 128. By eye (Claude), adding radius 32 gives crisper creases and fine lines, which looks less calm. Not controlled: the one pass per step differs from the single radius run's default schedule.

Which second radius, from shuffled at 512 (box16 / box64, 2 seeds): with 16 at weight 0.7, 32 gives 3.45 / 97, 64 gives **3.14** / 44, 128 gives 3.60 / 49. Other pairs: 0.9 of 16 with 128 4.10 / 84; 0.8 of 16 with 64 3.28 / 60; 0.6 of 16 with 64 3.31 / 37; half 8 half 32 3.54 / 94. So radius 4 times the main one, at 30%, is the best of those tried. From the climbed map no mix beats radius 16 alone (2.34).

Control: annealing (512x512 from shuffled, one pass per step, half life N/12, 3 seeds, box16 / box64). Radius 16 only: greedy 4.34 / 157, T 3e5 4.15 / 150, 1e6 3.55 / 120, 3e6 **2.89** / 64, 1e7 3.37 / 26. With 0.3 of radius 64: greedy 3.14 / 46, T 1e6 3.09 / 40, 3e6 3.45 / 27. So a tuned temperature beats the second radius on box16, and the two do not add up. The second radius needs no temperature and costs twice the box passes.

The same control at full size (4096x4096 from shuffled, radius 128, 330e9 attempts, half life N/12, default swap schedule, seed 1; box128 / box512): T 3e6 2.70 / 52, 1e7 2.99 / 28, 3e7 4.07 / 23; two radii greedy 2.79 / 34. They lie on much the same trade between the two scores, so two radii is no clear gain over annealing at either size.

Annealing from the climbed map (512x512, 3 seeds): T 1e5 and 3e5 change nothing measurable, 1e6 and 3e6 trade box16 up (2.35 to 2.51, 2.94) for box64 down (24.4 to 23.5, 21.4). No gain over greedy from a good start.

Longer sorting (climbed map 11 at 4096, another 990e9 attempts on its 330e9 result, sorter seed 2): box32 1.64 to 1.25, box128 2.26 to **1.92**, box512 unchanged at 23.5. 330e9 attempts are far from converged, and extra time refines without changing the layout. Image `proto/box_climb11_1320e9.png`.

A second round of 120 children from the climbed seed 11 map (box16 2.345, box64 24.43) kept none. Guess: it sits just under the box64 limit of 24.5, which then rejects most improvements; the log does not record rejected children, so this is not checked.

### Blind test 15 and 16: the owner's answers (2026-12-04)

Test 15 letters: A = SOM 64x64, B = climbed seed 11, C = gradient start, D = climbed seed 2.

- B: favorite, "my favorite you have ever produced yet". A very subtle, symmetric large X (more than 4 blobby lines from the center) that hardly distracts.
- D: almost as good as B, but a somewhat distracting tendril from the black patch at the bottom to the center.
- A: distracting curved shapes, above all a sharp rounded edge a little left of the middle (magenta against pink).
- C: three dark spots, "extremely distracting and ugly", especially with the whitish color between them.

So B, then D, then A and C (their order between those two was not stated). box128 order: B 2.26, D 2.28, A 2.89, C 3.00, which agrees. Claude's prediction B, D, A, C agrees. looks_score's A, B, D, C does not: it put A first. An overnight message had named the unclimbed seed 11 image, which resembles B, but the owner said they had not opened it, so the test was blind. The gradient start had been their favorite until now.

Test 16 (palette): all four "look pretty good", differences hard to see at that scale. A tie.

### Lid closed against open (2026-12-04, AC, power saver)

Same sort three times (4096x4096, radius 128, 60e9 attempts). Closed (02:57): 47.9, 47.9, 47.9 s at 66 C, 1562 to 1587 MHz, 42 W. Open (10:18): 47.4, 48.0, 47.9 s at 63 to 67 C, 1568 to 2032 MHz, about 42 W (49 W in the first run). No noticeable difference: the GPU sits at its power cap either way. The one faster run had a higher clock and power for unknown reasons, and the open runs shared the machine with some short CPU processes (load about 1).

The owner confirmed that red circled copies of test 15 (`pixel-sorter-bench/blind15/marked.png`) show exactly what they meant, including both the blue-violet tendril in D and the dark green one just left of it, and that B's shape is more a sunburst than an X. These are labelled examples for testing flaw measures.

First crease map (image at 512 px, CIE Lab, Gaussian blur sigma 3, norm of the second derivatives with 5x5 Sobel, 8 px border dropped): by eye it draws A's sharp rounded edge and D's two tendrils (a V at the bottom). It also marks many lines the owner did not mention, and does not single out C's dark spots. Mean value: A 4.2, B 3.2, C 5.0, D 3.2, which fits the owner's order (B, D, then A, C), but four images are far too few to trust it. Image `pixel-sorter-bench/blind15/crease.png`.

### Wallpaper from the climbed seed 11 map (2026-12-04)

2560x1600, every 4th or so color of all 16.7 million (evenly spaced in `multires.color_order`, no repeats), map `maps/climb11.npy` stretched to 16:10, jitter 0.1, radius 80, 4 x 19,700 attempts per pixel, seed 1. The layout of blind test 15 B carried over. Box80 / box320: clipped borders 2.626 / 52.6, `--cuda-mirror-borders` 2.626 / 52.6. Clipped borders left faint vertical streaks near the left and right edges (`proto/wallpaper_streaks.png`, top clipped, bottom mirrored); mirrored borders removed them, leaving very faint ripples at the top right. The mirrored one is set as the owner's background.

### Flaw measures against all blind rankings (2026-12-04)

The owner suggested that research on edge detection could find a measure that orders the images as they did. Read from search results, not the papers: the visibility of Mach edges follows the ratio of second to first derivative (Wallis and Georgeson 2012), banding metrics treat it as contrast detection (CAMBI, arXiv 2102.00079), and structural saliency favors long smooth contours (Shashua and Ullman).

Design: 33 strictly ranked pairs from blind tests 2, 3, 5, 6, 7, 8, 10, 11, 12, 14, 15 (panels cut from the saved montages), each test weighted equally. 112 measures at 512 px in CIE Lab (gradient, crease, anisotropic ridge, Mach ratio at four scales, difference of Gaussians standout and dark or light spots, box error; lightness weight 1 or 2) and all weighted pairs of them (31,192 candidates). Scripts `pixel-sorter-bench/eval.py` and `flaws.py`. Held out: choose on all tests but one, score that one.

| | fit on all pairs | held out |
| --- | --- | --- |
| best single (box error, radius 32 at 512 px, p4 norm) | 0.85 | 0.80 |
| best weighted pair | 0.88 | 0.56 |

Single measures: ridge or crease at sigma 4 0.77, box error radius 8 0.60. So no edge measure beat a plain wide box error, and pairs overfit badly. The box radius 32 at 512 px is radius 256 at full size. It gets all of tests 2, 11, 12, 15 right and none of test 14. Not tried: length and curvature of connected contours, which is what the saliency literature points to.

Lightness alone (owner's suggestion for the dark spots): the CIE L image of test 15 shows C's three spots plainly (`pixel-sorter-bench/blind15/lightness.png`). A dark spot measure (positive part of surround minus center, Gaussians of sigma 8 and 24 at 512 px, p4 norm) gives A 1.50, B 1.39, C 3.51, D 1.69 (lower is better). Over all 33 ranked pairs it gets 0.74 right.

Crease map on the dark red ridge image (`proto/crease_red_ridge.png`, from `box_best_330e9.png`): it draws the line from the center to the top right corner, but no darker than many lines the owner did not mention. Mean 5.5, above all of test 15 (3.2 to 5.0).

### Scoring lines by length (2026-12-04)

Two tracers at 512 px (`pixel-sorter-bench/lines.py`, `lines2.py`, `ev2.py`). Valleys of lightness (Steger style) do not find the dark red ridge at all: it is lighter than the purple on one side. Tracing maxima of the second derivative of all of Lab, with hysteresis, then scoring each line as length x strength x straightness x darkness, traces long lines well (A's rounded edge is among the top lines at scales 4 and 8 px), but the dark red ridge was still not among the top three lines of its image at scales 4 or 8. Sum over all lines, pairs right: scale 3 0.61, 4 0.74, 6 0.77, 8 0.63; the single worst line 0.51 to 0.55. These scales and thresholds were picked while looking at the answers, so even 0.77 is optimistic, and it is below the plain wide box error (0.80 held out).

Guess, not tested: the ridge is not a crease. It reads as a band of one dark hue between two different regions, so a detector for narrow bands whose color differs from both sides (in a and b as well as L), at a width matched to the band, may find it. No measure here is good enough to choose map seeds with.

### Band detectors for the dark red ridge (2026-12-04)

Band response: at 12 directions and several half widths, sqrt(max(0, (c - side1)·(c - side2))), averaged over a 48 px run along the band, then traced as lines (scripts `pixel-sorter-bench/band.py`, `chroma.py`; hand traced ridge from (300,292) to (488,112) at 512 px). A step or ramp scores zero by construction.

- On all of Lab it covered at most 48% of the ridge with one line (third of 88).
- Profiles across the ridge (`prof.py`) show why: lightness is nearly equal on both sides (35, 35, 35, 34 halfway), so the earlier guess of a darker band is wrong. Chroma peaks along it (69 against 44 and 53), slightly to the orange side.
- On chroma alone (center above both sides), one line covers 88% of the ridge. It ranks third of 66; first is a line along the bottom with a spurious vertical piece at the image border margin.
- As a ranking measure over the 33 pairs: worst line 0.48, top three 0.48, all lines 0.67, and it puts C of test 15 best. So it finds this kind of line but does not judge images.

Settings (chroma, widths, thresholds) were chosen against this one ridge, so it is not validated on any other.

### The owner's painted flaws are mostly gamut edges (2026-12-04)

The owner painted the flaws of the box sorter ridge image (`painted_2026-12-04.png`, in `pixel-sorter-bench`): long lines and loops, all in black for convenience. **By far the most noticeable is the Y junction** in the middle.

- The Y meets at pure red, and its arms follow the three RGB cube edges from the red corner (to black, yellow and magenta). Two more long lines (the diagonal on the white and pink side, the lower right curve) follow cube edges too (`edges.py`, `proto/painted_vs_cube_edges.png`).
- Of painted line pixels, 51% are within 6 px (at 512) of colors with two channels within 16 of 0 or 255, against 10% of pixels away from any line. The top right strokes and the curve above the center are matched poorly or not at all.
- Guess at why they show: two faces of the color solid meet there, so the color gradient turns sharply across the line, which the eye sees as a ridge.
- 8 of 9 loops are less saturated than their surroundings (chroma 9 lower on average): greyish patches inside saturated areas.
- The earlier band detectors do not generalize: over all painted lines (AUC, 0.5 is chance) chroma band 0.61, Lab band 0.68, best general measure crease at sigma 4 0.71 (`score_paint.py`). Patches: box error radius 32, 0.69.
- Not tested: whether starting maps that put the cube edges along the image borders remove the lines.

### Other color models on the painted lines (2026-12-04)

The owner suggested a better model than Oklab might show these distances. Crease strength (second derivative norm, sigma 4 at 512 px) per color space, AUC against the painted pixels (`pixel-sorter-bench/models.py`, colour-science 0.4.7 in `colourenv`):

| Space | Y junction | All lines |
|---|---|---|
| ICtCp | 0.83 | 0.71 |
| CIELab | 0.79 | 0.71 |
| Hellwig2022 without / with Helmholtz-Kohlrausch lightness | 0.76 / 0.75 | 0.76 / 0.75 |
| Jzazbz | 0.75 | 0.71 |
| CAM16-UCS | 0.68 | 0.71 |
| Oklab | 0.68 | 0.77 |

- ICtCp sees the Y best, Oklab among the worst, though Oklab is best over all lines. One painting, so small differences mean little.
- A ridge in brightness alone is at chance (0.51 to 0.58), including lightness with the Helmholtz-Kohlrausch effect, so the lines are not a brightness effect.
- Every space also marks strong creases that the owner did not paint.
- Not tested: whether continuing the sort in ICtCp coordinates removes the Y.

### Second painting: the measures against new strokes (2026-12-04)

The owner painted the sunburst image (`box_climb11_1320e9`), which has no flaw as loud as the Y (`pixel-sorter-bench/paint/round2_painted.png`, all black). Measures fixed on the first painting, unchanged (`score_round2.py`, AUC):

| Measure | Lines | Patches | (first painting, all lines) |
|---|---|---|---|
| Oklab crease s4 | 0.91 | 0.83 | 0.77 |
| CAM16-UCS crease s4 | 0.90 | 0.84 | 0.71 |
| Jzazbz crease s4 | 0.90 | 0.83 | 0.71 |
| CIELab crease s4 | 0.89 | 0.82 | 0.71 |
| ICtCp crease s4 | 0.88 | 0.80 | 0.71 |
| box error r32 | 0.86 | 0.77 | |
| closeness to a cube edge | 0.55 | 0.30 | |

- Crease strength predicts these strokes well, in every color space about equally. ICtCp's lead on the Y does not carry over.
- Cube edges do not explain them: 18% of painted line pixels are near an edge color against 12% elsewhere (first painting 51% and 10%). The cube edge running diagonally through the middle of this image was not painted at all.
- So the cube edge finding holds for the loud lines of one image, not as a general account of what the owner notices.
- The owner: the large starburst rays from the center outwards were by far the most obvious.

By eye (Claude, each stroke of the second painting against the clean image, in quarters):

- Clear: the dark green band and the teal ridge to the top right corner, the orange ridges running from the center down and right, the white to yellow ridge to the left, the purple grey petals at top left and bottom right, the grey blue patch at the right edge.
- Faint but there: the short strokes and loops, mostly soft greyish blobs and weak rays. A few short strokes at the top right I can barely or not make out.
- The straight vertical strokes at the left and right edges are thin streaks, a different flaw from the rest. Guess: the image was sorted without `--cuda-mirror-borders`, and such streaks went away on the wallpaper with it.
- Unpainted though visible to me: the bright green line to the top right of the center and the red line near the right edge.
- The owner on a second look no longer sees stroke 10 (a short one at the top right) either: ignore it.
- Asked about the two unpainted lines: of the bright green one they see only the top right part, and the red one not at all (for now). So strong creases in bright green and red can go unnoticed. Their guess: the eye tells greens apart poorly.

### Edge colors held to the border, and blind test 17 (2026-12-04)

The owner agreed to steering edge colors to the image border. Self-organizing map (96x96, width 12, 200 rounds) in which colors with two sRGB channels within 16 of 0 or 255 may only pick nodes in a border ring of 0 (no rule), 2 or 6 nodes (`pixel-sorter-bench/border/border.py`, `full.py`).

512x512, 6 seeds: edge colored pixels more than 48 px from the border 36% / 11% / 10%, box16 2.80 / 2.77 / 2.76, box64 23.7 / 27.0 / 28.4. At most two of the three cube edges at a corner can follow one border line, so not all can be kept there.

4096x4096, radius 128, 330e9:

| Run | box32 | box128 | box512 | edge colors inside | crease mean at 512 |
|---|---|---|---|---|---|
| no rule, seed 2 | 1.85 | 2.47 | 21.4 | 0.23 | 1.71e-4 |
| ring 2, seed 2 | 1.81 | 2.62 | 23.1 | 0.07 | 2.07e-4 |
| ring 6, seed 3 | 1.75 | 2.61 | 27.5 | 0.06 | 2.11e-4 |

Blind test 17 (`blind17/grid.png`): A = climbed seed 11 (330e9, the owner has seen and painted this layout, so not blind for them), B = ring 2, C = no rule seed 2, D = ring 6. Predictions before the owner answered, best first: box128 A C D B; crease mean A C B D; Claude by eye A C B D.

### The owner's laptop screen (checked 2026-12-04)

Used for the paintings and judgements of 2026-12-04. ASUS TUF A14 FA401WV, panel BOE NE140QDM-NX7 (14 inch IPS, 2560x1600), driven by amdgpu. EDID primaries (0.640, 0.330), (0.300, 0.600), (0.150, 0.060) and white (0.313, 0.329), practically sRGB (the panel's claim, not a measurement). GNOME: night light off, color mode default, saturation 1.0, profile generated from the EDID. amdgpu `panel_power_savings` 0, no light sensor, preferred backlight 30 of 100 (six Fn+F8 presses above the lowest; a reading of 25 earlier that day was before the owner had set it). Gamma: EDID and the ICC profile both say a pure 2.2 power curve (claimed, not measured), no `vcgt` table in the profile.

### ICtCp sorting, blind test 18 (2026-12-04, predictions before the owner's answer)

box_best_330e9 continued for 660e9 attempts at radius 128, seed 2, once in raw ICtCp coordinates and once in Oklab (control). Script `~/agent-workspaces/pixel-sorter-bench/ictcp/run.py`. Oklab box32 / box128 / box512: start 2.46 / 3.56 / 23.17, Oklab 1.81 / 3.08 / 22.97, ICtCp 2.76 / 4.25 / 24.37.

A is the ICtCp run, B the Oklab run. Crease mean (A, B): in Oklab 3.05e-4, 2.73e-4; in ICtCp 2.37e-4, 2.79e-4, so each run has fewer creases in its own space. Claude by eye: B better (A has more dark outlined ovals and thin creases). Box128 and Oklab crease: B. ICtCp crease: A.

### Tools for building color models (searched 2026-12-04, from search results unless noted)

- Standards describe average observers: CIE 170-1 cone fundamentals take age and field size (Python: PySilSub). Color difference formulas are scored with the STRESS index. Asano et al.'s individual observer model (PLOS ONE 2016, 10.1371/journal.pone.0145671) adds eight physiological parameters for color matching, not discrimination thresholds. No standard for fitting a personal difference metric was found.
- WPPM (Hong et al., eLife 108943; code github.com/BrainardLab/wppmpy_public and github.com/fh862/ellipsoids_public): smooth field of discrimination thresholds fitted per person with adaptive AEPsych trials (AEPsych is CC-BY-NC 4.0). Read in the paper (reviewed preprint v2, 10.7554/eLife.108943.2, downloaded by the owner): 3AFC oddity task on rendered blobby objects, 2D isoluminant plane through gray, eight people with normal color vision (Ishihara), calibrated display with 12 bit effective precision. Each fit uses about 6,000 adaptive trials; with 6,000 more for validation most did 12 sessions of 1.5 h. Individual differences were smallest near gray and grew away from it, so saturated colors (ours) vary most between people. Data osf.io/k27js, code github.com/fh862/ellipsoids_eLife2025.
- ColorVideoVDP (github.com/gfxdisp/ColorVideoVDP, pip `cvvdp`): predicts visible differences between images using spatial, chromatic contrast sensitivity and masking. Untried here; a candidate measure for painted lines.

## The Sander color model

A color difference model fitted to what the owner sees, on their laptop screen at their brightness. The name is theirs. Data in `results/vision/`, test page from `tools/vision_test.py`.

### First short test (2026-12-04)

Thresholds are 3 to 6 (Oklab x1000), except green saturation 8.3 and grey blue-yellow 7.7. Each estimate is uncertain by about a factor of 1.45, and one of 11 standing out can be chance.

- Unpainted line 1 is mostly a saturation change in green (profile across it, 16 px half width at 1024: saturation 7 and lightness 3 in the unseen part, 10 and 4 in the part they see; about double at 32 px). That is near the green saturation threshold, which fits them not seeing it (suggestive only: line widths and viewing differ from the test). Line 2 (lightness 4 to 11, saturation 9 to 18, hue 7 to 16) is above its thresholds and is not explained.
- Color blindness: Machado simulation of a full deuteranomaly keeps only 0.09 of the grey red-green difference and 0.16 of the orange hue one; the measured thresholds there are ordinary (5.9, 5.5). No sign of a strong red-green deficiency; a mild one is not ruled out (no normal-vision reference). Simulation keeps about 0.57 of both green and red saturation, yet red saturation is normal (3.4), so a deficiency does not explain the green value.

### Line 2 on a plain background (2026-12-04, the owner's idea)

Line 2's color deviation, shape and angle (median cross profile, 32 px half width at 1024; background color from beyond its sides), drawn 5 times at random places on a plain field at 2x the 1024 px scale. They found 5 of 5 in 6 s with no wrong clicks, and called it easy (`results/vision/2026-12-04_line2_plain.txt`; script `~/agent-workspaces/pixel-sorter-bench/vision/line2.py`, `line2.js`, `build2.py`). So the line's own color change is easily visible to them; what hides it in the image is its context (guess: surrounding color variation, or lying at the image's edge). A color difference model alone cannot predict which lines they notice.

### Click the lines test (2026-12-04)

`tools/vision_test.py` now draws 2 to 6 lines per round on a plain field (unknown count, strengths 0.6 to 2.4 times the current estimate), and replaces the four square version (commit 601d55f). Conditions: the three image lines scaled by a multiple of their real change (`tools/vision_lines.json`, extracted from box_climb11_1320e9 at 1024), and five straight test lines. Simulated viewer: thresholds recovered with bias x0.93, spread x1.30. Thresholds from the two test designs are not comparable. If line 1's unseen part gets a threshold well below 1, the claim that it sits near their green saturation limit is wrong.

First session (`results/vision/2026-12-04_lines.txt`, 24 rounds, 6.5 min, 22 wrong clicks). Thresholds as a multiple of the real line (peak Oklab difference at 1x in brackets): line 1 unseen part 0.63 (17.8), seen part 0.11 (27.1), line 2 0.10 (25.7). So in Oklab x1000 about 11, 3 and 3. Straight lines: green saturation 6.0, green hue 3.6, green lightness 6.0, red saturation 4.7, orange saturation 1.7. Nothing was clipped by the screen's gamut. The unseen part is only about 1.6 times its threshold even on a plain field, against about 10 times for the other two, which supports it being near their limit, with surroundings finishing the job; line 2 must be hidden by its surroundings. Why the bright green (L 0.72) needs about 4 times the Oklab difference of the darker green (L 0.46) is not known. 11 lines per image condition, so these are rough. Most wrong clicks fell in image line rounds (15 of 22); cause unknown, positions are logged from now on.

Hit area (45 px around each line, 1200x700 field): one line 2.6% of the field, all lines of a round 11% on average (4.9 to 17%). If all 22 wrong clicks were random guesses, about 2 of the 76 hits were luck (the four square test had 25% luck, the line 2 page 14% for any of five lines). Refitting with 3% luck instead of the assumed 1% changes little.

The owner (2026-12-04): all their clicks on lines registered; the wrong clicks were lines they thought they saw. So the thresholds stand.

### Blind tests 17 and 18, the owner's answers (2026-12-04)

18: "A has way stronger creases than B, so B looks better and more sorted." B is the Oklab run, as box128, Oklab crease and Claude's eye predicted; the ICtCp crease measure (A) was wrong. Sorting in ICtCp made it worse.

17: "B, C and D have extremely distracting creases and lines, which A has the least of, so A looks best and most sorted." A (climbed seed 11 map, no border rule) matches box128, crease mean and Claude's eye, all of which put it first. B, C and D were not ranked among themselves, so the border rule (B, D) against no rule (C) is undecided. A was a layout they had seen and painted before.

### Lines in their real surroundings (2026-12-04)

`python tools/vision_test.py page.html --context box_climb11_1320e9.png`: six tiles per round (190 px of the 1024 px image at 2x, randomly mirrored and turned), 2 to 5 with the ridge, the rest with the whole ridge interpolated away across 32 px each side. Strength 1 is the image as it is. A first design removed only the segment, which left an obvious gap in a continuing ridge (seen in a preview). Before the first session: the traced course ran along one edge of the green bands, so hits are now judged along the strongest part of the removed color, within 40 px, and each click's distance is logged.

### ColorVideoVDP on the three lines (2026-12-04, first try)

cvvdp 0.5.7 (CPU torch, `~/agent-workspaces/pixel-sorter-bench/cvvdp/lines_jod.py`), loss in JOD (10 minus score) between a 380 px tile with and without the line. Assumed 55 cm viewing distance, 120 cd/m2.

| line | plain, at their threshold | plain, 1x | in context, 1x | seen in the image |
|---|---|---|---|---|
| 1 unseen part | 0.013 | 0.036 | 0.034 | no |
| 1 seen part | 0.000 | 0.106 | 0.197 | yes |
| 2 | 0.017 | 1.141 | 0.593 | no |

It ranks line 1's unseen part weakest, as they did, but rates line 2 the most visible in context, which they did not notice. At their thresholds the losses are near zero and unequal. Plain and context columns are not comparable (short segment against a full ridge). One window each; not calibrated to them.

Changed before any session, with the owner: the squares have other edges of their own, so clicking could not say which one was meant. Now four squares per round (1 to 3 with the ridge), and the owner traces every line or edge they see. A square's ridge counts as found when one stroke has at least half its length, and at least 80 px, within 40 px of it. Removed-ridge squares are scored the same way as a control for chance and for other features at that place.

First session (`results/vision/2026-12-04_draw.txt`, 15 rounds, backlight 30, all traced in the same manner). Leaving a square pinned the stroke to its edge (fixed afterwards; 318 of 10499 points dropped, no found flag changed).

- The page's own thresholds (5.7x, 0.73x, 5.1x the real ridge) are wrong. The owner traces the edges on either side of a band, often more than 40 px from its middle.
- Rescored after the fact by whether a stroke runs in a band beside the course (canvas px, bands chosen after seeing the data, so optimistic): line 1 unseen part, -60..-20: 7 of 9 squares with the ridge, 1 of 11 without, including 0.89x. Line 2, +20..+60: 10 of 10 against 2 of 10, including 0.57x. Line 1 seen part, -60..-20: 5 of 14 against 0 of 6, less clear.
- So the real ridges change what the owner traces when asked to look; they are not below threshold. No threshold can be given: the page chose strengths from the wrong scores.
- Strokes repeat closely across random turns and mirrorings. The straight vertical streaks near line 2 and a hooked round edge right of line 1 (seen part) are traced often, with and without the ridge: real flaws.
- Next test: score by comparing strokes with and without a ridge, not against one course.

### Which edge measure predicts the traced strokes

Code in commit ccc0856 (`tools/stroke_edges.py`, removed after). Per traced square: the shown tile is rebuilt, an edge map computed, and its AUC for pixels within 6 crop px of a stroke, averaged per region (60 squares, 3 regions). His other squares of the same region predict them at 0.826 (roughly the ceiling).

| Measure (Gaussian sigma 3 to 10) | AUC |
| --- | --- |
| slope of sRGB, G and B weighted 2 | 0.784 |
| slope of ICtCp | 0.777 |
| slope of log cone responses | 0.769 |
| slope of CIELAB, lightness weighted down | 0.746 (0.775 without lightness) |
| curvature, best space | 0.727 |
| slope of Oklab, equal weights | about 0.62 (0.751 with lightness 0, a/b 0.5/2) |

- Slope (a color difference across a place) beats curvature, matching "a color difference on the sides".
- Lightness slope alone is near or below chance in every space tried. Oklab's maps are dominated by broad, steady lightness gradients that the owner does not mark (the maps show it; why ICtCp suffers less is not checked).
- Subtracting the surrounding slope made every space worse (best 0.73).
- Only three regions, and many variants tried, so the order among the top measures is not established. This is about where he sees edges in these squares, not about thresholds or ranking whole images.

### Which of two squares is harsher (designed, answered below)

The owner's thresholds for "line or gradient" drift, and phantom lines happen, so the next test only asks which of two squares has the harsher edge. `tools/compare_test.py`, 68 pairs of 190 px squares from 13 box results at 1024 shown at 2x: 24 pairs where slope in ICtCp and Oklab disagree most, 8 ICtCp against sRGB, 8 against Oklab without lightness, 20 random, 8 repeats with sides swapped (his consistency). A square's score is the 97th percentile of its slope. Every measure's prediction is in `results/vision/compare_pairs.json`, committed before the answers; ICtCp disagrees with Oklab on 60% of the non-repeat pairs, sRGB 52%, Oklab chroma 32%, CIELAB 15%. No eye prediction by the agent. Judge measures on all non-repeat pairs, and on the random ones for an unbiased rate.

### Do mirrored borders remove the vertical streaks the owner traced?

The streaks near the right edge in the traced squares lie 27 to 62 px (at 1024) from the edge, about one radius at 4096. `box_climb11_1320e9` continued for 330e9 attempts, radius 128, seed 3, with and without `--cuda-mirror-borders` (one seed). Box128 / box512: clipped 1.890 / 23.44, mirrored 1.891 / 23.44.

Column streak measure (high pass across, averaged down 101 rows, CIELAB, 1024 px), before / clipped / mirrored: traced window's streak columns 0.71 / 0.77 / 0.56; left edge strip 0.40 / 0.43 / 0.34; middle 0.265 / 0.267 / 0.267. By eye (Claude) the streaks are fainter with mirroring, not gone. Continuing a finished sort only partly undoes them; sorting with mirrored borders from the start removed such streaks on the wallpaper (above).

Then sorted with mirrored borders from the start (`maps/climb11` placement, 330e9 attempts seed 1, then 990e9 seed 2, as for the original; `proto/box_climb11_mirrored_1320e9.png`): box128 / box512 1.914 / 23.48 against the original's 1.916 / 23.46. Streak measure: traced window 0.31 (original 0.71), right strip 0.25 (0.42), left strip 0.26 (0.40), middle unchanged at 0.27. By eye (Claude) the streaks at both edges are gone and the layout is the same. The owner confirmed it: the streaks are fixed, as are other lines such as purple horizontal ones in the top right corner (about one radius below the top edge; Claude also sees a faint vertical one that far from the right edge, gone too).

Answered (`results/vision/2026-12-04_compare.txt`, 68 pairs in 4.6 min, median 3.5 s, 10 "about the same"). Of 8 repeats he answered 5 the same way, 1 the opposite way, 2 changed to or from "same". Agreement with the predictions recorded beforehand, on the 51 decided non-repeat pairs:

| measure (slope, 97th percentile) | all | random | where it and ICtCp were set against each other |
| --- | --- | --- | --- |
| ICtCp | 39 | 15 of 18 | |
| Oklab without lightness | 36 | 14 of 18 | ICtCp 3 of 8 on those pairs |
| CIELAB, no lightness | 34 | 13 of 18 | |
| Oklab | 31 | 14 of 18 | ICtCp 11 of 17, so Oklab 6 |
| sRGB | 24 | 10 of 18 | ICtCp 8 of 8, so sRGB 0 |

- ICtCp slope is the best of the recorded ones (76%, 83% on random pairs). sRGB, narrowly best on the traced strokes, fails: its lead there was an artifact of three regions.
- After the fact, 360 variants reach at most 0.784 (also ICtCp), and one chosen on half the pairs scores 0.69 on the other half: with 51 pairs tuning gains nothing yet.
- His own repeat consistency (5 of 8, few) suggests there is not much room above this (guess).

Second version (`--draw`, 42 new pairs, predictions in `results/vision/draw_pairs.json`), at the owner's suggestions: he traces the most obnoxious edge of the two squares (that square counts as harsher), "Next" only when neither has a crease, and no "about the same" button.

Rebuilt before any answers with `box_climb11_mirrored_1320e9` in place of the clipped original (new predictions in the same file).
Squares also stay 80 px (of 1024) away from the borders, since most sources were sorted with clipped borders.

Answered (`results/vision/2026-12-04_obnoxious.txt`, 42 pairs, 3.7 min, one "Next"). All 4 repeats picked the same square.

| measure | this test | both comparison tests |
| --- | --- | --- |
| ICtCp | 31 of 37 | 70 of 88 (80%) |
| sRGB | 23 | 47 |
| Oklab | 21 | 52 |
| CIELAB, no lightness | 17 | 51 |
| Oklab without lightness | 14 | 50 |

- ICtCp slope is clearly the best predictor of which square bothers him more. Along his traced lines it sits at the 81st percentile of the square's slope (sRGB 80th, others 73rd to 76th).
- He chose the darker square in 28 of 37 (30 of 51 in the first test). ICtCp stretches dark differences, which may be part of why it wins; it still beats darkness alone in both tests (76% darkness here, 59% before).
- Seen in the traces (Claude): long straight or gently curved creases mostly; circles around isolated dark spots; and rows of pale blotches in a regular rhythm, traced as one line. Those are in `blind18/B` or `box_gradstart` (pair 6) and `box_som` (pair 22), sorted with clipped borders but far from them. Cause unknown, not yet investigated. A slope measure does not capture rhythm.

### Blind test 19: blind test 18 again (2026-12-04, predictions before the owner's answer)

The owner asked to redo ICtCp against Oklab sorting, now that they know better what they mind. Same two images, letters redrawn at random (key in `~/agent-workspaces/pixel-sorter-bench/blind19/key.txt`), shown one at a time with tracing: `tools/pair_test.py`.

Predictions, by sorting space. The ICtCp slope judge on the whole image (1024 px, 174 px windows, mean of the 97th percentiles: ICtCp run 18.9, Oklab run 24.1; top tenth 32 and 40) prefers the ICtCp run. Claude by eye prefers the Oklab run (fewer dark outlined ovals). In blind test 18 the owner chose Oklab, so this also tests the judge on whole images.

Answered (`results/vision/2026-12-04_retest.txt`): **A, the Oklab run**, again, for its much less prominent creases in the large Y junction. Claude's eye was right and the ICtCp slope judge was wrong. Traces: 43 strokes of 9,300 px on A (Oklab), 50 of 12,300 px on B (ICtCp).

- The ICtCp slope judge is not usable on whole images as it stands, although it won on small squares. Guess: a judge in the space an image was sorted in favors that image.
- On A the owner traced many rows of short parallel ripples (left edge, top, upper right, the pink column below the junction, bottom). They are in this pre mirrored-border pair. The pink column ripples are absent in the start image `box_best_330e9` and present after its Oklab continuation (660e9, radius 128, seed 2), far from any border, so the continuation creates them. The left edge stripes are faint in the start and stronger after. None seen by Claude in the same two crops of the mirrored background, which does not show it is free of them elsewhere. Cause not yet known.

### What makes the ripples (2026-12-04)

Continuations of `box_best_330e9` in Oklab, radius 128 unless noted, 330e9 attempts, seed 2, in `~/agent-workspaces/pixel-sorter-bench/ripple/`. Ripples measured as the strongest period down the pink column crop (x 2240 to 2720, y 2800 to 3840).

- Stale totals are not the cause: `--cuda-swap-schedule 1` gives the same ripples (box32 1.96788 against 1.96788, box128 3.18514 against 3.18512, crops indistinguishable), 423 s against 258 s.
- Their period is 103 px. The cost sorted for is sum |X(f)|^2 (1 - H(f)), and the box kernel's H has its first positive side lobe (+0.128) at a period of width / 2.46 = 104 px for width 257. Stripes of that period are cheaper than neighboring periods, and the lobe lies along the axes, which fits their being exactly horizontal or vertical.
- At radius 64 the 104 px ripples are gone (power at 90 to 120 px falls from 490 to 43), but no rows at 52 px appear (the whole image rearranges into small blobs instead). So the side lobe explanation is likely, not proven.
- The ICtCp run from the mirrored background's start (`streaks/climb11_mirrored_itp.png`, 330e9 + 990e9, mirrored borders) has strong ripples, so mirroring does not prevent them.
- Next (not tried): a kernel without negative or secondary lobes, for example a box applied twice.

### Blind test 20: the mirrored background, Oklab against ICtCp (predictions before the owner's answer)

`vision/compare_backgrounds.html`, key in `blind20/key.txt`. ICtCp slope judge (mean 18.1 Oklab run, 16.1 ICtCp run): ICtCp run. Oklab slope (17.2, 20.4): Oklab run. Claude by eye: Oklab run (far fewer ripples).

Answered (`results/vision/2026-12-04_backgrounds.txt`): **A, the Oklab run**: "isn't nearly as creasy and doesn't have the horizontal and vertical stripes". Traced 24 strokes on A, 52 on B. Oklab slope and Claude's eye were right, the ICtCp slope judge was wrong again, both times favoring the image sorted in its space.

#### A tent shaped neighborhood removes the ripples

Averaging the box averages once more (two box passes, radius 90 to match the variance of one of radius 128; its transfer function sinc squared is never negative) in the same continuation: no rows of ripples visible, power at 90 to 120 px in the pink column 33 against 490 with the box. This supports the box kernel's side lobes as their cause. Radius and kernel changed together (a box of radius 90 was not run); code in commit 38f5e21 (`TENT=1`, `-k 90`).

### Gaussian like neighborhood (2026-12-04)

Repeated box averages, code in commit f3484be (`PASSES=N`), radius chosen so the variance matches one box of radius 128: 1 pass r128, 2 r90, 4 r64. Against a true Gaussian, the share of misplaced weight is 8.3% for 2 passes, 3.8% for 3, 2.7% for 4. The exact Gaussian is timed in `~/agent-workspaces/pixel-sorter-bench/gauss/exact.cu` (4096x4096, 3 channels, floats, outside the sorter; the FFT wraps around, mirrored borders would need padding on top).

| neighborhood | one refresh | 330e9 attempts from `start_map`, mirrored |
| --- | --- | --- |
| box | 4.4 ms | about 261 s |
| 2 passes | 10.7 ms | about 283 s |
| 4 passes | 22.6 ms | about 323 s |
| exact, FFT | 14.3 ms | not run |
| exact, direct separable | 61.8 ms | not run |

Full run times are from file times, good to a few seconds (the script lacked `bc`). The owner will not use the 2 pass kernel: the Gaussian has the rigorous background.

#### Blind test 21: box against 4 passes (predictions before the owner's answer)

Both Oklab, `start_map`, mirrored, 330e9 + 990e9. `vision/compare_gauss.html`, key in `blind21/key.txt`. Whole image slope judge: square, ictcp slope 18.14, oklab slope 17.22; Gaussian, ictcp slope 18.37, oklab slope 17.42; Claude by eye: nearly the same image; the Gaussian one very slightly smoother.

Answered (`results/vision/2026-12-04_gauss.txt`): **B, the box**, "maybe looks a tiny bit better since it is slightly lighter in some areas"; two circled (1024 px: around 256,958 and 789,69). By "lighter" the owner meant smoother. The slope judge was right, Claude's eye wrong. Inside the circles the two images measure nearly the same (mean L 53.2 and 53.2, 22.7 and 22.8; 90th percentile Oklab-like CIELAB slope 0.71 against 0.69 and 0.88 against 0.84, Gaussian first). Claude sees the box one slightly smoother there. Neither image has visible stripes, so this pair did not test what the Gaussian is for.

### Blind test 22: Gaussian like neighborhood, Oklab against ICtCp (predictions before the owner's answer)

Both 4 box passes (code as for blind test 21), `start_map`, mirrored, 330e9 + 990e9. `vision/compare_gauss_itp.html`, key in `blind22/key.txt`. The strong ripples of the box ICtCp run are not visible to Claude in the Gaussian ICtCp one. ICtCp slope judge (Oklab run 18.37, ICtCp run 16.08): ICtCp run. Oklab slope (17.42, 20.46): Oklab run. Claude by eye: Oklab run (fewer mottled bands on the right side).

Answered (`results/vision/2026-12-04_gauss_itp.txt`): **A, the Oklab run**, "much better", and neither has horizontal or vertical lines. Oklab slope and Claude's eye right, ICtCp slope wrong. So with the Gaussian like neighborhood the ICtCp run lost its ripples and still lost.

The owner traced 12 creases on A, all about equally bad. Checked one by one in crops (`vision/gauss_strokes.png`: clean, traced, box version): Claude sees a feature at every stroke. Ten are long bands or wedges radiating from the center, two (5, 6) grayish patches at the right edge. All twelve features are also in the box sorted image of the same start, so neither the kernel nor stripes make them. Guess: they come from the starting layout. Next: other starting layouts.

## How small an image still shows the creases (2026-12-04, the owner's idea)

`start_map` shrunk to 32..2048 px with that many evenly spread colors, Oklab, mirrored, 4096's swaps per pixel (19,670 seed 1, then 59,010 seed 2), Gaussian like sigma scaled with the width as (box passes, radius): 32 (1,1), 64 (2,1), 128 (8,1), 256 (3,4), 512 (4,8), 1024 (4,16), 2048 (4,32). The binary is the PASSES experiment of commit f3484be; scripts in the bench directory, `sizes/{run,cmp,smooth}.py`. 32's sigma is about 1.4 times too wide.

Correlation of the Oklab slope maps with the 4096 result (both at 1024 px), as sorted: 32 0.60, 64 0.66, 128 0.81, 256 0.90, 512 0.96, 1024 0.98, 2048 0.99. The loss is mostly grain: with equal smoothing all reach 0.955 or more, but the smoothing also erases fine detail. By eye (Claude) 32 loses the spokes and 64 the narrow ones. The owner: 512 and 4096 look nearly identical in a montage cell, 128 still shows tendrils but not fine blobs, 256 is "honestly probably still fine".

Tracing 256 alone (`vision/trace_256.html`, `results/vision/2026-12-04_trace_256.txt`), without remembering the 4096 lines: 26 strokes against 12. The owner found it easier than 4096, since steep color changes turn grainy. All 12 of the 4096 strokes have a 256 counterpart by eye (`sizes/trace_compare.png`); 83% of their length lies within 30 px of a 256 stroke (chance 42%). Ten of the extra strokes were checked in crops (`sizes/trace_extra.png`): Claude sees each feature, some faintly, in the 4096 image too, so 256 did not invent them. Not yet checked: whether 256 ranks layouts as 4096 does.

### Grain as a crease measure (2026-12-04)

The owner: the grain at 256 "is the edge signal for me". Tried local roughness of the raw 256 image (Oklab high pass energy, `sizes/rough.py`) against the owner's strokes, as the chance that a spot within 8 px of a stroke scores above a spot over 40 px from all strokes. On the 256 strokes: roughness 0.65 to 0.71, Oklab slope of the same 256 image 0.75, of the 4096 image 0.77. On the 4096 strokes: roughness 0.43 to 0.48 (useless), slope 0.57 and 0.66. So roughness carries some signal but less than the slope. By eye it fills whole areas of mixed, grayish color rather than marking lines, and is lowest on saturated ridges. Not tried: the two combined, or roughness corrected for how spread the colors of an area are.

### Layout ranking at small sizes (2026-12-04): 256 passes

`climb11`, `seed104`, `seed138`, `seed2`, first stage only (19,670 swaps per pixel, seed 1) at every size, 4-pass Gaussian like at 4096 (`sizes/{layouts,layouts2,rank}.py`, previews `sizes/rank_both.png`). Oklab slope judge on the 1024 px view, lower is better:

| size | climb11 | seed104 | seed138 | seed2 |
|---|---|---|---|---|
| 4096 | 17.18 | 20.77 | 21.21 | 20.12 |
| 512 raw | 20.85 | 22.64 | 22.91 | 22.01 |
| 256 raw | 25.52 | 28.70 | 28.48 | 28.27 |
| 256, Gaussian 4 px | 19.38 | 20.85 | 21.13 | 20.19 |
| 128 raw | 31.59 | 34.81 | 34.83 | 34.50 |
| 64 raw | 32.36 | 33.15 | 34.28 | 33.52 |

4096's order (climb11, seed2, seed104, seed138) holds at 512 (raw and smoothed), 256 smoothed and 128 raw. 256 raw swaps seed104 and seed138, the closest pair. 64 gets it wrong. Only four layouts, three of them close, one seed each: near ties are not to be trusted at any small size. A 256 run takes about 3 s of sorting, a 4096 run over 20 minutes (both stages, plus 6 minutes placing colors in Python).

Since then the passes are the sorter option `--cuda-passes N` (default 1, the box). Its output is byte identical to the experiment binary (256 px with 3 passes, 1024 px with 4), and the default to the sorter before it.

Memory checks of `--cuda-passes` (2026-12-04): memcheck clean (64 px, 4 passes, mirrored). Racecheck: 0 hazards on 32 px with 2 passes and swap schedule 1; at 64 px the checker grew past 8.6 GB and `earlyoom` stopped it.
With `--kernel-name regex=NAME --launch-count 6`, each of swap, average, horizontal, vertical and score kernels passed racecheck on 64 px with 4 passes, 0 hazards, peak under 600 MB.

## Hiding one color dimension in the grain (2026-12-04)

Idea: three color dimensions on a two dimensional image force folds, which show as creases, if all three vary smoothly. Instead map two by rank (rows by equal counts of one channel, columns by rank of a second within the row) and leave the third as pixel scale grain. All 16.7 million colors, 4096x4096, Oklab codes, no sorter run, a few seconds of CPU (`~/agent-workspaces/pixel-sorter-bench/fiber/make.py`, `fiber.png`). Claude by eye: hiding a or b gives, downscaled, large smooth fields with no star, bands or blobs; edges remain where the gamut's shape bends the mapping, and hiding b adds stripes near the bottom left. At 100% a fine speckle shows. Hiding L is much grainier. The colors look more muted. Not yet judged by the owner or measured.

Sorted like the screening (256, `--cuda-passes 3 -k 4`, mirrored, two stages; `fiber/sorted.py`), the grain does not survive: both hidden layouts turn into many blobs and winding bands, slope score 31.9 (hidden a) and 25.7 (hidden b) against 18.9 for climb11, lower is better. Claude by eye agrees, clearly worse. Likely cause (a guess): the objective penalizes grain at the scale of its neighborhood, so the sorter gathers the hidden dimension into patches. One seed each. Keeping the grain would need an objective that tolerates it, not just this start.

Correction: the owner sees curves and edges in both hidden a and hidden b, and looking again so does Claude (`fiber/lines_a.png`, `lines_b.png` draw them). Hidden a: a long edge across the middle, and one along each side and the bottom. Hidden b: a blue to teal boundary, the lower edge of the blue area, a red ridge, a rounded magenta area and stripes at the bottom left. The earlier "no bands or blobs" overlooked them.

### Blind test 23: grain against our best (set up 2026-12-04, answered below)

The owner wanted an A/B before judging the trade. Hide a (unsorted, 4096) against the best sorted image (4096 Gaussian Oklab, blind test 22's A), `~/agent-workspaces/pixel-sorter-bench/blind23/grain_ab.html`, `tools/pair_test.py --size 1437` so that the page's 1437 px are the screen's. Even so the 4096 images are shrunk 2.85 times, which softens the grain.

Predictions (best first): looks_score: best (4.31), grain (7.53). Slope on the 1024 view: grain (16.2, smoothed 13.0), best (17.4, 17.1). Claude by eye: best, for the straight edges and muted color of the grain image.

Answer: **B, the best sorted image, "much better naturally"** (`results/vision/2026-12-04_blind23.txt`; A was the grain image). looks_score and Claude were right, the slope judge was wrong: it favored the grain image, so do not trust it across images of different kinds. The owner traced four lines on the grain image and none on the other: the long edge across the middle, one down each side and one along the bottom, the same four Claude had drawn in `fiber/lines_a.png`. In enlarged crops the speckle fades out beyond the side and bottom lines, so those are borders between grainy and clean areas. The grain direction is dropped.

## Screening random map seeds at 256 (2026-12-04)

320 maps from one recipe (96x96 batch map, widths 12 to 1, 200 rounds, only the seed differs; `screen/screen.py`), scored by the Oklab slope judge after sorting: best 19.082, 5th percentile 19.565, median 20.462, worst 24.173. climb11 scores 18.898, better than all of them. The recipe was not tuned for the Gaussian neighborhood or this score (the owner suspected the layouts were not carefully chosen, correctly).

## Tuning the map recipe for the Gaussian neighborhood (2026-12-04)

One change at a time, seeds 2000 to 2005 for every variant, 256, slope score of the sorted result, lower is better (`recipe/sweep.py`). Base (96x96, widths 12 to 1, random start) averages 20.91.

| variant | mean | against base, same seeds |
| --- | --- | --- |
| planned start (rows by lightness, columns by a), first width 4 | 20.22 | -0.68 |
| 48x48 grid (widths 6 to 0.5) | 20.46 | -0.44 |
| first width 24 / planned start / 160x160 grid | 20.5 to 20.6 | -0.3 |
| mirrored map edges, last width 0.5 | 20.75 to 20.82 | -0.1 |
| first width 48 / 6, last width 2 | 21.1 to 21.4 | +0.2 to +0.5 |
| lightness weight 2 / 0.5 | 21.9 / 22.4 | +1.0 / +1.5 |
| last width 4 | 23.91 | +3.0 |

Gains from tuning are small, about 3% at best, near the seed spread. A stiffer map (wider last width) is clearly worse, against Claude's expectation, and weighting lightness 1 is best. All still stay about 1 above climb11 (18.90), which by eye is also clearly the cleanest: the hill climb matters far more than the recipe.

## A second hill climb, on the Gaussian sort's slope score (2026-12-04)

From climb11, mutating one region of the map (smooth, warp, swirl, or retrain, radius 6 to 40 of 96 nodes), one sort per try at 256, about 80 tries per 5 minutes (`climb2/climb.py`). Sorter seeds barely move the score (18.900 on seeds 1 and 11, 18.907 on 101 and 201), so one seed per try is enough. After about three 5 minute rounds (the first ran only a little before it was stopped): 18.755, and 18.769 on the unseen seeds against 18.907 for climb11, so the gain is real but only 0.8%. By Claude's eye the two look nearly identical, spokes included. Of the logged round, every kind of change had a positive median (made things worse); swirls and warps of radius 24 and more did the most harm, and the kept ones were a smoothing of radius 24 and a retraining of radius 24. Guess: small local changes cannot remove a spoke, and the score averages over the whole image, so climb11 is near a local optimum for these moves.

## Neighborhood width on climb11 at 256 (2026-12-04)

Same start and swaps, `--cuda-passes 3`, radius 2, 4, 6, 8, 12, 16: slope score 20.40, 18.90, 18.36, 18.10, 18.07, 18.05 (`climb2/radius.py`, 15 s). Radius 8 gains 4.2% over 4, more than the hill climb's 0.8%. Claude by eye: wider is calmer with fewer thin spokes, and from 12 on grain shows. One seed. Note that the slope score smooths away grain, so it cannot be trusted about that cost.

### Blind test 24 (set up 2026-12-04, answered below)

Radius 4 against radius 8, the 256 results upscaled to 1437, `~/agent-workspaces/pixel-sorter-bench/blind24/radius_ab.html`. Predictions: slope score: radius 8. Claude by eye: radius 8.

Answer: **B (radius 8), slightly better** (`results/vision/2026-12-04_blind24.txt`), since it removes or shrinks blobs; both predictions were right. Most prominent to the owner in A: the grayish blob in the magenta region near the bottom left, which in B almost vanishes, leaving a hint of gray specks. They traced seven blobs, all on A. Claude, comparing crops: in B each of the seven is gone or weaker (the blobs at the right and left edges and the bottom left one nearly gone), at the cost of more speckle.

## Shrinking neighborhood on climb11 at 256 (2026-12-04)

Same total swaps, `--cuda-passes 3`, stages by radius (`climb2/shrink.py`), slope score: 8,8 18.10; **16,8 17.70**; 16,4 18.26; 16,8,4 18.01; 16,8,2 19.58; 8,4 18.39. The last stage's radius matters most (smaller brings back thin blobs), and a wider first stage helps a little. Claude by eye: 16,8 is the calmest, with a bit more speckle at the left and top.

### Blind test 25 (set up 2026-12-04, answered below)

8,8 against 16,8, upscaled to 1437, `~/agent-workspaces/pixel-sorter-bench/blind25/shrink_ab.html`. Predictions: slope score: 16,8. Claude by eye: 16,8.

## Is the wide neighborhood's speckle from the short sort or the small size? (2026-12-04)

The owner asked. climb11, `--cuda-passes 3`; grain is the RMS difference of a pixel from its Gaussian (sigma 1.5) surroundings in sRGB levels (`speckle/run.py`, `speckle.png`).

| size, radius | swaps | grain |
| --- | --- | --- |
| 256, 4 | as screening | 7.32 |
| 256, 8 | as screening / 4x / 16x | 8.20 / 8.14 / 8.14 |
| 512, 16 (same relative width) | as screening | 7.74 |
| 1024, 32 | as screening | 7.71 |
| 512, 8 | as screening | 6.79 |

Not the short sort: 16 times the swaps changes nothing. The size hardly lowers its strength per pixel (6%), but the grain stays pixel sized while the picture grows, so it gets finer relative to the picture: in equal crops enlarged to the same size it is plain at 256 and a fine dust at 1024 (Claude by eye). The wider neighborhood does add about 12% at 256. At 4096, shown on a screen, it should be finer still (not tested).

Answer to blind test 25: no real preference (`results/vision/2026-12-04_blind25.txt`): the owner found both too noisy to choose and clicked B (16,8) arbitrarily, to save traces. They pointed out that the difference is very large, which Claude had called small after judging from a small montage and the score: in the upper left, 8,8 has a large solid purple to gray blob that 16,8 mostly breaks up into speckle. They also see the speckle of `speckle.png` as plain at 256 and a fine dust at 1024, as Claude did.

### Blind test 26 (set up 2026-12-04, answered below)

Test 25 again at 1024 with radii scaled by 4 (32,32 against 64,32), `~/agent-workspaces/pixel-sorter-bench/blind26/bigger_ab.html` (`make.py`, 50 s). Predictions: slope score: 16,8 (16.15 against 17.10). Claude by eye: 16,8.

Answer to blind test 26: A, which is 16,8 scaled (64 then 32), as the slope score and Claude predicted (`results/vision/2026-12-04_blind26.txt`). The owner flipped back and forth and traced in B the most prominent things that A lacks. Claude, comparing crops: (1) the teardrop blob of purple through tan inside the blue at the upper left, clearly gone in A, as at 256; (2) the left edge beside the white, a pale cyan lobe with a tan patch, weaker in A (the faintest difference of the first three); (3) a slate and purple blob inside the dark green and red at the right edge, nearly gone in A, a faint gray haze stays; (4) a round mauve patch in the pink near the bottom, very faint to Claude. All four are lone patches of a color that the wider first stage dissolved.

## Even wider neighborhoods (2026-12-04)

At 256 (first radius, second radius; slope score): 8,8 18.10; 16,8 17.70; 32,8 17.93; 64,8 20.35 (the layout breaks up); 32,16 18.40; 16,16 18.05 (`wider/run.py`). By eye 32,16 had the fewest blobs there but much speckle, so the wider ones were rendered at 1024 (`blind27/run.py`): 64,32 16.15; 128,32 16.10; 128,64 15.31. By Claude's eye 128,64 is clearly the calmest: the lone patches are nearly all gone.

### Blind test 27 (set up 2026-12-04, answered below)

64,32 against 128,64 at 1024, `blind27/wider_ab.html`. Predictions: slope score: 128,64. Claude by eye: 128,64.

Answer to blind test 27: A, which is 128,64, "significantly smoother, with even more of the blobs removed", as both predictions said (`results/vision/2026-12-04_blind27.txt`). They traced six things in B (64,32). Claude agrees on the teardrop in the blue (1), the gray-mauve streaks below the center (3) and the slate patch in the dark green (5); partly on the streak right of the teardrop (2, much softer in A but its dark teal edge stays), the white lobe at the left (4, outline gone but grainier there) and the blue tongue at the bottom (6, weaker, still faintly there). Costs Claude sees in A: more grain, and faint ripple arcs in the blue at the upper left (also faint in B).

The owner also traced the ripple arcs of 128,64 as 13 parallel curves (`results/vision/2026-12-04_blind27_arcs.txt`), in the area and direction Claude saw them: structure that faint is visible to them.

### 4096 check and blind test 28 (set up 2026-12-04, answered below)

All 16.7M colors, climb11 placed by `lib.place`, `--cuda-passes 3`, mirrored borders, 2,250 then 6,750 swaps per pixel (a ninth of the usual; about 2.5 minutes an image), radius 256 then 128 against 512 then 256 (`blind28/run.py`). Slope score at 1024: 16.53 against 14.84. By Claude's eye 512,256 is much smoother and the grain no longer shows at screen size; the ripple spot of test 27 shows no arcs in either. A new flaw: a ridged, rock-like texture in the cyan at full size, strong in 256,128 and faint in 512,256. It is already in the unsorted start (the placement's blocks and bands), so the short sort has not yet removed it (that longer runs would is a guess). Predictions: slope score: 512,256. Claude by eye: 512,256.

Answer to blind test 28, said in chat: B, which is 512,256, "significantly better than A due to having less tendrils and blobs", as both predictions said. The wider neighborhood holds at 4096. The owner also doubts that tracing is still worth their time.

The creases in 512,256: the owner saw none in the plain image. Claude located five patches with a boosted detail view (cyan left of center, dark teal and olive at the upper right, orange at the right, yellow left of center; `blind28/ridge1.png` to `ridge5.png`). Continuing that image for 13,500 more swaps per pixel at radius 256 (206 s, `long29/run.py`) faded them: detail RMS (Gaussian 3 minus 24, grain included) 2.44 to 1.77 in the strongest patch, 17 to 22% lower in the other four. So they are the start's structure that a short sort leaves, and more swaps remove it, though not all of it yet.

### Blind test 29: the new neighborhoods against the current wallpaper (set up 2026-12-04, answered below)

2560x1600, the same 4,096,000 colors (checked: identical sets), climbed seed 11 map and jitter as the current background (climbed map wallpaper above: radius 80, 78,800 swaps per pixel, mirrored borders, ordinary box). New: radius 256 then 128, `--cuda-passes 3`, mirrored, 19,670 then 59,010 swaps per pixel, 256 s (`blind29/run.py`). `blind29/wallpaper_ab.html`; `tools/pair_test.py` now takes non square images. Predictions: slope score: new (20.98 against 23.53). Claude by eye: new, which is far calmer but has one distinct teal ellipse at the upper right.

The owner's reading of the isolated creases (`blind28/ridge1.png` to `ridge5.png`, clean half): ridge4 (orange) visible; ridge1, 2 and 3 not; ridge5 only steep gradients without discernible lines. Claude had rated ridge1 surest and ridge4 faint, so Claude's confidence does not predict what they see here. The creases are therefore a real, small flaw of short runs.

Answered (in chat, 2026-12-04): **B, the new one**, "significantly smoother due to having less tendrils and blobs". The slope score and Claude's eye were both right. It is now the owner's background: `~/Backgrounds/pixel_sorted_wider_neighborhood_2560x1600.png` (made by `blind29/run.py`). The previous one stays in `~/Backgrounds/pixel_sorted_som_map_mirror_2560x1600.png`.

#### The teal ellipse at the upper right of that wallpaper

Quarter size screens (640x400, radii 64 then 32, same swaps per pixel, 4 s each, `ellipse/run.py`, `run2.py`) reproduce it. The blurred start has no such shape. It stays with another sort seed, another jitter seed and 4 times the swaps. It is absent after the first stage (a speckled mix of the dark and teal colors there) and forms in the second, narrower one, where they separate. Second radius 48 or 40 in place of 32: a soft blue haze with no clear edge, a little more speckle. One 64 stage only: no ellipse, more speckle. First stage 128 or 96: a quite different layout. Lightness weight 4: more islands. So it is the sharpening of a mixed region by a narrow second stage (cause of why this region mixes: not established).

### Blind test 30: second stage radius 192 against 128 (set up 2026-12-04, answered below)

Full size, same start, colors (checked identical) and swaps as blind test 29; `blind30/run.py`, 267 s. `blind30/ellipse_ab.html`. The ellipse's edge is gone with 192; grain is a little stronger. Predictions: slope score: second stage 192 (20.60 for 192, 20.98 for 128). Claude by eye: 192.

#### Grain: the cost of the wider neighborhood

After answering blind test 29 the owner circled the lower right of the new background (the purple and mauve area, `results/vision/2026-12-04_blind29.txt`): B has significantly fewer tendrils but way more noise. Grain (RMS of CIELAB minus its Gaussian of sigma 4): inside the circle 5.88 against 3.82 for the old wallpaper, whole image 6.64 against 3.98. Blind test 30's second stage of 192 has still more: 7.82 and 7.69.

A final narrow pass does not fix it (quarter size, `ellipse/run3.py`, after 64 and 32: radius 16 or 8, 2,000 or 19,670 swaps per pixel). Grain falls from 6.73 to between 6.32 and 4.51, and the more it falls the more blobs, rings and worm like tendrils appear, already faintly in the shortest pass. The narrow neighborhood gathers the mixed colors into shapes.

Blind test 30 answered (in chat, 2026-12-04): **A, second stage 128** (the current background), "because B has really heavy red grain on blue in the top-right corner"; the pink and magenta at the bottom moved a bit without clearly looking better in either. The slope score and Claude's eye were both wrong: they weighed the ellipse's edge over the grain. The slope score smooths with a Gaussian of sigma 4 first, so it hardly sees grain. So at this level they will not pay this much grain to lose the ellipse.

#### Other starting maps under the current recipe (2026-12-04)

Quarter size, radius 64 then 32, the 18 `maps/seed*.npy`, climb2 and climb11 (`layouts/run.py`, about 2 minutes; grid `layouts/grid.png`). Grain (as above): climb11 6.73, the lowest; next seed60 6.9, seed146 6.95; the rest 7.0 to 8.52. Slope score: climb11 21.18; lower are seed58 18.08 (but grain 8.39), seed146 20.4, seed117 20.54, seed60 20.52, seed188 20.5. By Claude's eye climb11 is the calmest of the 20: the others have more separate patches and sharp seams. So no existing map improves on it, and swapping maps is not the way past the ellipse.

#### Longer runs and grain

Quarter size, radius 64 then 32 against 64 then 48, 1, 4 and 16 times the swaps (`ellipse/run4.py`, 5 to 76 s). Grain: 6.73, 6.59, 6.51 and 7.79, 7.76, 7.78. The grain is set by the radii, not by stopping early.

### Grid 31: grain against shapes, to set the weight of grain (set up 2026-12-04, answered below)

Quarter size images at their own pixels (`grid31/grid.png`): base (64 then 32), then48, only64, polish16 (all from `ellipse/`). Grain and slope: polish16 5.52 and 22.30; only64 9.25 and 20.72; base 6.73 and 21.18; then48 7.79 and 21.02. Questions: which has the worst grain, which looks best. Predictions: grain measure, from most to least grain: only64, then48, base, polish16. Slope + 0.6 grain, best first: base, polish16, then48, only64. Slope alone: only64, then48, base, polish16. Claude by eye, best: base; worst grain: only64.

#### A gradually shrinking radius (2026-12-04)

The owner suggested shrinking the radius over time. Quarter size, geometric steps as separate runs, same total swaps (`ellipse/run5.py`, `grid5.png`): 64 to 32 in 12 steps, grain 6.95; 64 to 16 in 16 steps, 5.66; 64 to 8 in 24 steps, 4.66; 64 to 16 with 4 times the swaps, 5.40. The two step 64, 32 run has 6.73, and 64, 32 then a sudden 16 has 5.52. By Claude's eye a gradual shrink makes the same rings and tendrils as a sudden narrow pass at a similar grain. So what matters is how narrow the radius ends, not how it gets there (one layout, quarter size). Guess, not tested: the grain is colors that do not fit anywhere on a flat smooth arrangement, and a narrow neighborhood finds it cheaper to gather them into shapes.

Grid 31 answered (2026-12-04): worst grain **B (only64)**, "the noise in the bottom-left and top-right": the grain measure was right. Best: not B for grain, not A (polish16) for its blobs and tendrils; C (base) and D (then48) "look very similar", the main difference being a red tendril from the center to the top right corner in C that D lacks. So no clear winner; at this size then48's extra grain did not count against it, unlike the full size blind test 30. One weight does not obviously fit both.

### Climb 3: from climb11 on slope + 0.4 grain (started 2026-12-04, 1 hour, approved by the owner)

Quarter size, radius 64 then 32, the map moves of the second hill climb, kept if the score drops by 0.02 (`climb3/climb.py`). 0.4 is near the lower end of what blind test 30 allows. Expectation low: the second hill climb gained 0.8%.

Follow up on grid 31: the owner, "following the general rule that tendrils are bad I'd say the one with the red tendril was worse", so then48 (D) over base (C), mildly. With grain 7.79 against 6.73 and slope 21.02 against 21.18 that needs a grain weight under 0.15 at quarter size, while full size blind test 30 needs over 0.36. Slope plus grain has no term for tendrils, which is the likely gap (guess). Climb 3 logs slope and grain of every child, so it can be reread with another weight.

#### A pass that rearranges only the grain (2026-12-04)

Idea: the colors that do not fit stay as speckle, but evenly spaced speckle (blue noise) is far less visible than random, and a pass that cannot move low frequencies cannot make tendrils. The target is the input smoothed by a Gaussian of sigma 4, frozen; nearby pixels (up to 3 apart) swap when that lowers |G(image - target)|^2 in CIELAB, G of sigma 1.2 (as direct binary search does in halftoning). CPU prototype `dither/dither.py`: 4 s at 640x400, 65 s at 2560x1600, same colors. Grain RMS at quarter size, unsmoothed / blurred sigma 1 / sigma 2: base 6.73, 1.71, 0.76 before and 7.09, 0.70, 0.41 after; then48 7.79, 1.96, 0.82 and 8.09, 0.74, 0.39. So the unsmoothed grain measure used above ranks it backwards; grain should be measured after a blur like the eye's. By Claude's eye the speckle becomes a fine even texture, with shapes unchanged.

### Blind test 31: the current background against 256, 192 plus the grain pass (set up and answered 2026-12-04)

`blind31/grain_ab.html`. Predictions: Claude by eye: the new one (no ellipse edge, far less speckle).

Answer: **B (192 plus the grain pass)**, as predicted (`results/vision/2026-12-04_blind31.txt`; only partly blind, the owner had been told what the new one should look like). It lacks the red tendril at the upper right that they circled on A, and unlike blind test 30 removing it did not bring red specks into the blue. Claude, comparing crops: a reddish brown band runs along the circle on A and is gone on B. So the grain pass removes what made the wider second radius lose before.

#### Frequency bands against the owner's choices (2026-12-04, their suggestion)

11 choices (blind tests 24, 26, 27, 28, 29, 30 and five pairs from grid 31), images as shown on screen at 67 pixels per degree, FFT of CIELAB with mirrored borders (`~/agent-workspaces/pixel-sorter-bench/dither/bands.py`). How often the chosen image has less energy in a band, L and a, b alike: 0 to 0.5 cycles per degree 6 and 5, 0.5 to 1: 8, 1 to 2: **9**, 2 to 4: 6 and 5, above 4: 3 or 4. The two choices the 1 to 2 band misses are both against the grainiest image. Mid band (0.5 to 2) plus 0.32 times the fine band (4 to 34) gets 10 of 11, but only at that one weight, so treat it as fitted noise; 9 of 11 is reached over wide ranges. Exploratory: 14 bands tried on 11 pairs that are not independent. The grain pass lowers the 1 to 2 band (0.371 to 0.338 on the current background) and hardly changes total fine energy (it moves it to the finest scales), so a grain measure has to weight frequencies as the eye does.

The owner made B their background.

#### Blur width of the grain pass, and demofox's blue noise posts (2026-12-04, the owner's pointer)

From blog.demofox.org (Alan Wolfe; read by a subagent, not verified by hand): void and cluster uses an energy Gaussian of sigma 1.5 (the paper) or 1.9 (the author's preference), truncating it too tightly hurts, measure vector valued (color) noise jointly and not per channel, and running an optimizer to convergence can leave regular structure ([void and cluster](https://blog.demofox.org/2019/06/25/generating-blue-noise-textures-with-void-and-cluster/), [not all blue noise, part 2](https://blog.demofox.org/2021/12/27/not-all-blue-noise-is-created-equal-part-2/), [sliced optimal transport](https://blog.demofox.org/2023/12/24/making-blue-noise-point-sets-with-sliced-optimal-transport/)).

Grain pass on `then48` with sigma 0.8, 1.2, 1.5, 1.9, 2.5 (`dither/sig.py`), RMS CIELAB error against the target after a further blur of 0.7 / 1 / 1.5 / 2 / 3 pixels:

| sigma | 0.7 | 1 | 1.5 | 2 | 3 |
|---|---|---|---|---|---|
| 0.8 | 1.38 | 0.47 | 0.30 | 0.27 | 0.25 |
| 1.2 | 1.88 | 0.65 | 0.25 | 0.21 | 0.19 |
| 1.5 | 2.19 | 0.88 | 0.27 | 0.19 | 0.17 |
| 1.9 | 2.48 | 1.17 | 0.37 | 0.18 | 0.14 |
| 2.5 | 2.78 | 1.50 | 0.59 | 0.25 | 0.13 |

Each sigma wins about its own scale, so no number here picks one: it depends on the blur of the owner's eye. In enlarged crops smaller sigma gives visibly finer grain (Claude). Open: weight by a contrast sensitivity function, color blurred more than lightness.

#### FAST noise (2026-12-04, the owner: "Follow it")

[Filter-adapted spatio-temporal sampling](https://arxiv.org/abs/2310.15364) (Donnelly, Wolfe, Bütepage, Valdés; code [electronicarts/fastnoise](https://github.com/electronicarts/fastnoise), BSD-3-Clause by GitHub's label). Read by a subagent, partly as summaries, shaders not read. It minimizes the error left after a chosen filter by swapping values, which keeps the histogram, accepting only improving swaps (annealing gained nothing significant by their account). For a fixed target our grain pass is the same quadratic form, so it is not a new method for us. What it adds: without a known filter their [design notes](https://github.com/electronicarts/fastnoise/blob/main/FastNoiseDesign.md) suggest optimizing for perception with a Gaussian of sigma 1.0 or a 3x3 binomial (about sigma 0.7), the latter sometimes looking better ("More investigation is needed"). Both are below our 1.2.

### Grid 32: blur width of the grain pass (set up and answered 2026-12-04)

`then48` at 640x400 after the grain pass with sigma 0.7, 1.0, 1.2, 1.9, `grid32/grid.png`, shown at native pixels. Predictions, finest looking grain: Claude by eye: 0.7, then 1.0; 1.9 coarsest. The residual table says only that each wins at its own scale.

Answered in chat. A = 1.9, B = 1.2, C = 1.0, D = 0.7. In all four the grain is most noticeable in the upper right red and green blob. **A (1.9) is slightly worse there, with visible bluish gaps between the red and green pixels**; B, C and D are hard to tell apart. So the prediction of 1.9 as coarsest was right, and anything from 0.7 to 1.2 will do at this viewing distance: 1.2 stays.

#### The whole FAST paper (2026-12-04, the owner: "Do read the entire paper")

All 18 pages of arXiv 2310.15364v1, text and figures. The text near the references contains a line asking AI chat bots to review the paper favorably; ignored. Beyond the summary above:

- The loss is the error spectrum weighted by the squared transform of the filter (eq. 54), so the filter's transform is the price of each frequency. The doubled filter must never be truncated, or negative prices make the optimizer add spikes; truncate the filter, then convolve in full. `dither_prototype.py` already does that.
- Accepting only improving swaps was as good as the annealing schedules they tried (section 4). Void and cluster is only suggested as future work.
- Section 7: noise optimized for a 3x3 binomial looks higher frequency and less jarring to them than Gaussian sigma 1.0, because its exact zero at Nyquist pushes noise into a rounded square. They say a user study would be needed. Not tried here; grid 32 suggests the owner could not tell it from 0.7 to 1.2.
- Their random Heaviside integrand and sample space kernels (section 3.4) are for rendering noise and do not apply to a fixed target image. Everything temporal does not apply to a still background.

Correction, same evening: up close the owner does tell them apart. B (1.2) has a texture "like what biological cells under a microscope look like, packed tightly together like curved beans stacked on top of each other" (first called swirls), C (1.0) hardly, D (0.7) least. Claude, enlarged crops: at 1.2 short curved worm-like clusters, smaller at 1.0, mostly a fine checkerboard at 0.7. So narrower is better and "1.2 stays" was wrong; `dither_prototype.py` now defaults to 0.7. This agrees with the FAST authors' preference for a very narrow filter.

### Blind test 32: grain pass sigma 1.2 against 0.7 at full size (set up and answered 2026-12-04)

`blind32/sigma_ab.html`, both radius 256 then 192. Prediction, Claude by eye and from grid 32: 0.7, a small difference that needs looking closely.

Answer: **no preference** (`results/vision/2026-12-04_blind32.txt`; A = 1.2 was clicked). No difference from normal distance. Up close a hatching pattern shows in the circled area of the dark upper right, in both, and it is slightly visible from normal distance too; ideally neither would have it. So the prediction (0.7) did not show. The circled area (Claude): lightness is nearly uniform (CIELAB std 2.1) while a and b vary widely (std 11.6 and 10, a from -10 to 30), so it is a fine alternation of dark reds and dark teals, which an ordered arrangement turns into hatching.

### Blind test 33: grain pass 0.7 against a 3x3 binomial filter (set up and answered 2026-12-04)

The FAST paper's idea, tried at the owner's wish: `dither_prototype.py` with `kernel=[.25,.5,.25]`, `blind33/binomial_ab.html`. Prediction (Claude, crops of the circled area): the binomial has more regular rows and checks, since it prices the checkerboard at zero, so 0.7 or no preference.

Answer: **no preference**, neither from normal distance nor up close; the hatching in the red and green area looks about the same in both. So narrowing the filter further is not the way to remove it.

### The owner's most prominent lines on the current background (2026-12-04)

11 strokes on `blind32` A (grain pass sigma 1.2), `results/vision/2026-12-04_lines_background.txt`, drawn on `blind32/lines.png`. Claude, whole image and full size crops: clear to Claude at 1 (arc around the dark upper right), 2 (bright pure green streak and the cyan edge, center to top and left), 3 (yellow and orange against the white pink corner, down into an orange spike), 4 (the long warm band from the bottom spike to the red at the right), 7 (magenta to pink streak), 11 (dark red patch's edge); weaker at 5 and 6; hardly at all at 8, 9 (lower center) and 10 (upper left). Untraced places are not counted as clean.

What they follow, from CIELAB blurred by sigma 12, comparing each stroke's neighborhood with 90 px to both sides (rough, no random line control): 2 is a chroma ridge along 75% of its length and 7 along 100%; 5 (77%) and 11 (100%) are chroma valleys, grayish or dull bands; lightness ridges are rare. So several of the strongest lines are streaks of unusually saturated color. Guess: they are the edges and corners of the RGB cube, which cannot be laid flat without folds. No score term sees them yet.

### A ridge penalty from the traced lines (2026-12-04)

Measure: largest second derivative of each CIELAB channel after a Gaussian of sigma 4, on a 640x400 view, combined over channels (`ridge/validate.py` in the bench directory). Mean percentile of its best value within 6 px of the owner's strokes: 0.832, against 0.676 for the same strokes mirrored and rotated (control). Sigma 8 and 12 separate about as well but with lower values. Its RMS agrees with 10 of the 11 earlier blind choices (`ridge/choices.py`). Both checks reuse the data the measure was picked on (4 channel sets, 3 widths, 4 summaries), so treat them as optimistic.

Climb 4 adds 10 x this RMS to climb 3's score (slope + 0.4 grain), starting from climb 3's best map, for one hour (`climb4/climb.py`).

The owner on strokes 8, 9 and 10: "not nearly as hard of lines as the others, they're just harsh gradients". The ridge measure agrees without having been told (`ridge/per_line.py`, sigma 4 percentiles): 0.78, 0.66 and 0.58, against 0.82 to 0.98 for the other eight (control 0.68). It responds to bends, and a steady gradient has none, however steep.

The owner: harsh gradients are far more acceptable than hard lines. Climb 4's first weights (slope + 0.4 grain + 10 ridge) did the opposite: over climb 3 the slope fell by about 18% (2.6 points) while the ridge RMS fell by 3% (0.3 weighted points). Changed before it started to 0.25 slope + 0.4 grain + 60 ridge, so 1% less ridge counts about as much as 12% less slope.

### What makes a transition a line? (click game, set up 2026-12-04)

The owner: a harsh gradient and a hard line seem to be variants of one thing, perhaps differing in width. `python tools/transition_test.py page.html pairs.json` makes 64 pairs (plus 8 swapped repeats) of straight transitions on flat squares: a ramp or a streak, change 6, 12 or 24 CIELAB units, width 8, 32 or 128 px, bend softness (Gaussian sigma) 2, 8 or 24 px; both squares of a pair share one of four colors, pairs where one side wins in every way are left out. Shapes and candidate measures: `results/vision/2026-12-04_transition_pairs.json`.

Claude's prediction, before any answer: the bend measure at sigma 4 or 2 (largest second derivative) agrees with more answers than the largest slope, and bend at sigma 16 with fewer than either; at equal change and width a streak is picked over a ramp.

Climb 3 finished (626 children, 39 kept): slope 23.88 to 21.44, grain 6.73 to 7.16, ridge RMS 0.987 to 0.955. By Claude's eye (`ridge/c3.png`, quarter size screens) its best is worse than its parent: a new dark red line runs diagonally into the upper right and a dark green arc bounds that corner. The slope score rewarded it, and the ridge RMS also calls it slightly better, so an RMS over the whole image can miss one long new line. Climb 4 therefore starts from the climb11 map instead.

Answers (`results/vision/2026-12-04_transition.txt`): 72, median 2.0 s, all 8 swapped repeats answered the same way. **Claude's prediction was wrong on both counts.** Agreements of 72: largest slope 58, bend sigma 2: 51, sigma 4: 52, sigma 16: 61. With the same color change, width and softness, a ramp beats a streak (a streak was picked in 20 of 54 mixed pairs). Logistic fit (log2 of each, 90% bootstrap): change +1.46 [1.05, 2.31] per doubling, width -0.42 [-0.73, -0.25], softness -0.48 [-0.94, -0.22], streak -0.84 [-1.70, -0.25]; leave one out 55 of 72. Sweep of the smoothing (post hoc, so optimistic): slope at sigma 8 to 16 px agrees on 64, bend at sigma 12 to 32 on 61 to 62, which are not distinguishable. So on isolated transitions the size of the color difference over a few tens of px decides, and fine scale sharpness adds nothing.

Climb 4's ridge term (sigma 4 on the quarter size screen, so about 16 full px) is the good bend scale, and its slope term (sigma 4 at 1024 px, about 10 full px) the good slope scale. On the traced lines of the real background the bend still separates lines from control better than the slope (sigma 3: 0.862 against 0.735, slope 0.704 against 0.594; `ridge/slope_lines.py`). The squares give no reason to rank bends above slopes, so climb 4's heavy ridge weight rests on the traced lines and the owner's statement alone. It was left running.

The owner afterwards: in several pairs both squares were absolutely terrible and they picked semi-randomly, probably with a bias such as preferring the square split half and half into two colors. Split at the median strength of the weaker side (slope sigma 12): with at least one mild side, slope agrees on 35 of 37 and a streak was picked in 9 of 29 mixed pairs; with both strong, 29 of 35, and 11 of 25 (fit weight for streak +0.06). So the preference for ramps does not come from the terrible pairs, where the bias would show most; small counts. The measures are better than the totals suggest where an answer is not forced.

### Tracing real tiles one at a time (set up 2026-12-04)

The owner suggested drawing everything that bothers them in one image at a time instead of picking between two. `python tools/trace_tiles.py page.html current.png previous.png` shows the four quadrants (1280x800, native size) of the current background (grain pass) and the one before it (wider neighborhood), shuffled. Meant for calibrating line measures on real surroundings; whole image tracing only catches the most important creases.

Answers (`results/vision/2026-12-04_tiles.txt`, all 8 tiles, in no particular order of strength): 46 strokes, 21 on the current background (11 on the whole image earlier) and 25 on the previous one. Claude against the clean tiles clearly sees 7 on each, in largely the same places on both: the arc under the dark area at the top right (on the previous background the teal ellipse's rim), the pale horizontal band into yellow, the two flanks of the orange spike and the yellow streak, the orange to red band and the magenta streak. Many others Claude sees only faintly or hardly at all, among them both strokes in the blue to green tile of each. The two backgrounds share their layout, so these places belong to the layout; radius and grain pass did not move them.

Measures on 640x400, best value within 4 px of a stroke as a percentile within its tile, against the strokes mirrored within the tile: slope sigma 2/3/4/8 = 0.722/0.696/0.684/0.650 (control 0.620/0.593/0.584/0.573), bend 0.860/0.791/0.741/0.698 (0.802/0.706/0.644/0.602). Strokes beating their control: slope 32 to 34 of 46, bend 34 to 37. **Neither measure is clearly better, and neither is good**: about a quarter of the strokes sit no higher than a mirrored copy. With strokes this dense the mirrored control often lands on another line, which understates both.

The owner offered to trace the tiles again, hard edges only: `python tools/trace_tiles.py --hard hard.html current.png` (the current background's four tiles).

Hard edges only (`results/vision/2026-12-04_hard.txt`, `tiles/hard.py`): 6 strokes, against 21 on the same tiles before; all 6 lie on first pass strokes. They are the arc under the dark top right area, the pale horizontal band into yellow, both flanks of the orange spike and yellow streak, the orange to red band and the magenta streak, none in the blue to green tile. **These are 6 of the 7 Claude had listed as clearly visible** before the page existed (the seventh: the small teal patch's edge at the top).

First pass strokes repeated as hard (6) against dropped (15), mean best value percentile on 640x400: bend sigma 3: 0.926 against 0.755, sigma 4: 0.914 against 0.689; slope sigma 2: 0.861 against 0.643, sigma 4: 0.811 against 0.599. A hard stroke ranks above a dropped one in 0.74 to 0.86 of pairs for either measure. So both do pick out hard edges, which corrects the impression from the mixed tracing; the bend places them highest, and climb 4's ridge term is the sigma 4 bend. Few strokes, one image, widths chosen after seeing the data.

The owner on that seventh place: they almost drew it, held back only by being unsure whether it was too small to deserve a line, and with hindsight would have drawn it. So Claude's seven clear places and the owner's hard edges agree. A short edge counts too.

How small can that background be shrunk (INTER_AREA) while Claude still sees the seven hard edges? Claude knew where they were, so this is optimistic. 640x400: all seven clear. 320x200: six clear, the short teal patch edge marginal. 160x100: only the spike, the pale band and the orange to red band hold up, the rest faint or gone. 80x50: nothing reliable. A 640x400 screen sorted at that size (`climb4/parent.png`, no grain pass) is not the same thing: its grain hides the weaker edges, so shrinking a full result is not evidence about quarter size screens.

The owner meant sorting at the smaller size, to save GPU time. The current background's layout and radii (W/10 then 3W/40, 19,670 and 59,010 swaps per pixel, then the grain pass) sorted at each size (`small/gen.py` in the bench directory), seven hard edges looked for by Claude, who knows where they are:

| Size | Sort | With grain pass | Claude sees |
|---|---|---|---|
| 1280x800 | 26 s | 43 s | all seven clearly |
| 960x600 | 22 s | 31 s | five clearly, the top right arc and teal patch edge weakly |
| 640x400 | 9 s | 13 s | spike flanks, orange to red, magenta; band, arc and patch marginal |
| 448x280 | 8 s | 10 s | orange to red, magenta, spike weakly |
| 320x200 and below | 4 s or less | 5 s or less | mostly lost in grain |

Times were taken while climb 4 was using the GPU, so they are only rough. A result sorted small shows edges worse than the same size shrunk from a full result. So climb screens (640x400) are not enough to judge hard edges by eye: confirm a candidate at 960 or 1280.

Climb 4 (one hour from climb11's map, score 0.25 slope + 0.4 grain + 60 ridge, 640x400; `climb4/` in the bench directory): 595 children, 30 kept, score 67.20 to 60.06, ridge 0.987 to 0.872, slope 21.18 to 20.23. Sorted at 1280x800 with the grain pass, the judge's pixel check and `tools/verify.py` pass. By Claude's eye the magenta streak edge, spike flanks and orange band are softer, but there is a new long dark purple crease at the bottom right, worse than any of them. Not taken to full size. The RMS ridge averages over the whole image, so it accepts one strong new line in exchange for many weaker gains: a next score should weigh the worst places (a high percentile, or the longest strong line).

## Removing alpha support (2026-12-04)

The owner will never want transparency. Every pixel is now opaque: the transparent pixel lookup table and its checks are gone from both sorters, the judge compares shape and colors only, and the converter drops the input's alpha. The `.npy` files keep their 4 channels, with the fourth ignored, so old files still load. Same seed, old against new binaries: byte identical for the CPU sorter, and for CUDA with default options, `--cuda-passes 3 --cuda-mirror-borders`, annealing, block pairing, lightness weight, tile cheat, `--cuda-blur` and a radius schedule; converter output and judge scores identical. No speed change, as expected from the 16 byte record staying 16 bytes: 512x512 radius 16 with 3 passes 1.19 to 1.27 s old, 1.18 to 1.24 s new; 4096x4096 radius 128 3.24 to 3.27 s old, 3.25 to 3.48 s new (three alternating runs each).

The owner on climb 4's winner: the new crease at the bottom right is "indeed one of the most obnoxious hard lines in the entire image". Why the score accepted it (`climb4/worst.py` in the bench directory): the first explanation, that the RMS averages it away, was wrong. High percentiles and longest strong line measures of the same CIELAB ridge map also rate the winner better than its start. The crease is a bend in lightness: by CIELAB L second derivative it ranks at the 99th to 100th percentile of the image, by CIELAB a and b at the 14th to 50th, and all three channels combined at the 50th to 88th, since bends in a and b elsewhere are larger in CIELAB units. The 99.9th percentile of the lightness bend rejects both rejected winners (climb 3 and 4): +12 and +25% at sigma 4, +39 and +34% at sigma 8, +22 and +7% at sigma 16. Chosen after trying many variants against two cases, so treat it as a guess until it is checked against the owner's traced edges; some of those may be color edges that it cannot see.

Climb 5 (8 minutes, climb 4's score plus 30 times the 99.9th percentile of the sigma 8 lightness bend relative to the start): 34 children, 5 kept, score 97.20 to 96.29, ridge 0.987 to 0.974, lightness 1.0 to 0.996. It shared the GPU with the blind 34 render, which cost it children. Too small a change to check by eye.

Blind 34 (the owner asked for it): the current background against climb 4's winner at 2560x1600, same colors and recipe, grain pass sigma 1.2 on both (`blind34/` in the bench directory, `tools/pair_test.py --size 2560`; both pass the pixel check). A is the current background, B climb 4. Predictions before showing: `tools/looks_score.py` B (9.99 against A 10.36, a small gap), Claude by eye A, for B's hard crease. The owner had already seen B's crease at 1280, so this is not fully blind.

Blind 34 answer: the owner slightly prefers A (the current background). A lacks B's "awful" purple line at the bottom right; A has a pink hard line in nearly the same spot, "less obnoxious". The bottom left looks nicer in B: in A the three traced edges there stand out more (the owner). Claude's prediction held, `looks_score.py` picked B and was wrong, as was climb 4's own score.

Combined layout (`combine/` in the bench directory): the two 96x96 color maps blended with a soft weight, climb 4's in the bottom left quadrant (logistic steps of width 0.05 at the middle), climb11's elsewhere. Only the starting layout changes. Rendered at 1280x800 with the grain pass sigma 1.2, pixel checks pass. By Claude's eye it keeps B's softer orange spike and A's bottom right without the purple line, with no new line along the seam. The owner has not judged it yet.

The owner on the combined layout: the orange spike at the bottom left (edges 3 and 4) is less prominent, but they would still draw both, "since the color transition from orange to magenta there is still quite harsh". So softer is not fixed: those two still count.

Blind 35: the current background against the combined layout at 2560x1600, both from the same recipe, grain pass sigma 1.2, pixel checks pass (`blind35/` in the bench directory). A is the combined layout, B the current background. Predictions before showing: `tools/looks_score.py` A (10.09 against 10.36), Claude by eye A (slightly: softer spike, no new line seen). Rendered with `tools/layout.py render` in the background.

Blind 35 answer: A, the combined layout, "because the two lines I drew around the orange previously in the bottom-left are less harsh". Both predictions held. Combining the parts the owner likes from two layouts gave a better wallpaper layout, where an hour of climbing on a score had not.

The owner had it set as their desktop background: `~/Backgrounds/pixel_sorted_combined_layout_2560x1600.png` (`tools/layout.py render` of `combine/map.npy`). The grain pass background stays in the same folder.

Changing the map around all hard edges at once (`edges/` in the bench directory, `make.py`; 1280x800): from the combined map, one render each of blur (sigma 3, 6, 12 map cells), swirl (0.6 rad either way) and shift (7 cells in x or y), applied with a soft weight in six regions around the seven edges, then the best looking change per region combined (blur 12: arc, band, spike; shift y: orange, magenta, teal). Claude by eye: every edge is still there, the single changes differ little, and the combination is no clear improvement, so it was not shown as an A/B. Blurring even by 12 cells barely changed an edge; one swirl brought back the dark purple line at the bottom right. Guess, untested: the edges follow from the large scale arrangement of colors, which these local changes keep, and the sorter rebuilds them.

Predictions on record (2026-12-05). The owner: combining will work, will be the largest last leap, and all edges can be made to look like smooth gradients by massaging the starting image. Claude: it softens some edges but may remove none.

Drastic changes to one area (`spike/` in the bench directory, `make.py`): the 48x48 patch of the combined map around the bottom left spike (rows 48 to 95, columns 5 to 52, soft rim) mirrored or rotated, 1280x800. Claude by eye: mirroring top to bottom and rotating by 180 or 270 degrees remove the downward orange spike (edges 3 and 4) and the pale horizontal band (edge 2), leaving a narrower yellow ridge to the bottom border, softest with rot180. The cyan and white areas above move too, beyond the patch. Mirroring left to right keeps the spike and brings back the dark purple line at the bottom right; rotating by 90 keeps an orange spike. So large changes move edges that the small ones did not.

Blind 36, 1280x800 flipped in place: the combined map (current background's) against rot180. Key A=rot180 B=base. Predictions before showing: `tools/looks_score.py` A.npy,18.766 B.npy,20.404 ; Claude by eye rot180.

Blind 36 answer: the owner prefers A, rot180: the bottom left "for sure", and the large pink and blue area from the bottom middle to the bottom right got less blue, which looks better. Both predictions held. They also see "a little bit distracting swirlies of red and blue" at the top right of both images.

The owner circled the "bacteria on a dish" look at the top right, around x 1060 to 1196, y 89 to 200 of the 1280 wide image A (trace in `blind36/`): dark red against dark blue, which "contrast very heavily". At pixel level (6x nearest neighbor) the red dots there are evenly spaced, with no clumps seen by Claude. The trace file says the page showed the 1280 wide image 2299 CSS px wide at pixel ratio 1, a 1.8 times stretch. Guess: that uneven stretch turns the even dots into blotches. To check at 1:1.

On that mottling the owner clarified: not clumps, "the dark red and dark blue unfortunately don't dither nicely together", even though the dithering looks correct. So it is a flaw of its own, separate from hard edges and from the stretched page: strongly contrasting colors mixed in one area. Ideas, untried: move the dark red patch at the top right next to the other dark reds in the map, or weigh strong contrasts more in the sorter.

Blind 37: the current background against the rot180 layout at 2560x1600, same recipe, pixel check passed. Key A=current B=rot180. Predictions before showing: `tools/looks_score.py` A.npy,10.093 B.npy,9.313 ; Claude by eye rot180.

Pushing blue to the top left (`blue/` in the bench directory, `make.py`; 1280x800): the rot180 map resettled as a self-organizing map in which blue colors (HSV hue 105 to 132 of 180, saturation over 110, value over 90, 12% of colors) may only claim cells with x under 0.45 and y under 0.5; start sigma 2, 4, 8, 16 cells. The owner's reason: without blue at the top right, the dark red there can join the large red area on the right instead of mottling with blue. Claude by eye: from push 4 on, the teal-blue patch at the top right is gone and the dark red joins the right side, but as a narrow dark red band (push 16: a clear tendril). Dark navy stays in the top right corner and violet-blue at the bottom, both outside what the script counted as blue. A new greyish purple blob appears inside the top left blue area. Not yet shown as a success.

Blind 37 answer: B, the rot180 layout, "because the small orange area in the bottom-left got merged into the large orange area on the right, which is exactly the kind of moving we're trying to do for the blue in the top-right corner". Both predictions held. Merging a color's patches (the second goal) is what won.

The owner had the rot180 layout set as their background: `~/Backgrounds/pixel_sorted_merged_spike_2560x1600.png`.

Second push (`blue2/`): blue widened to hue up to 142 and value over 50 (17% of colors), start sigma 2, 3, 4, 6. Worse, by Claude's eye: the violet now counted as blue forms a new area at the top middle, cut off from the other violets, with sharp borders; push 3 and 4 also break up the bottom left that blind 37 had improved. The dark red does join the right side. Forcing one color family into a region of a finished map does not give one area per color.

The owner's predictions (2026-12-05): every primary and secondary color can have a single area; possibly "no hard edges" is a corollary of "one patch per color". Claude: the first is likely, the second only partly (a single area can still hold a crease, like the green diagonal, or be a thin tendril).

Fluid-like push (the owner's idea; `flow/` in the bench directory, `make.py`; 1280x800): every cell of the rot180 map is traced backwards through a velocity field that is zero at the left border, full from x 0.6 on and fades out downwards (zero below y 0.75), so the top left stretches and the top right leaves the image. Rightwards 0.15 or 0.30 of the width, and the same with 2/3 as much upwards. Claude by eye: rightwards 0.30 removes the teal-blue patch and the arc around the dark area at the top right, the dark red joins the red on the right, and no new patch appears; a trace of dark navy stays in the very corner. Rightwards 0.15 does part of it; the upward ones move the dark colors to the bottom corners (upright30 clearly worse). The first push that did what was meant, where restricting where blue may go (`blue/`, `blue2/`) tore new patches and edges.

Deferred idea (the owner and Claude, 2026-12-05): give the sorter itself pushing forces between areas by size. Aim pushes by hand first; automate only if the same push keeps being needed.

Blind 38: the current background (rot180) against the right30 push at 2560x1600, same recipe, pixel check passed. Key A=current B=right30. Predictions before showing: `tools/looks_score.py` A.npy,9.313 B.npy,10.057 ; Claude by eye right30.

Blind 38 answer: B, the right30 push, "much better since most of the blue is gone from the top-right"; the owner wants all of it gone. They circled a little blue-red dithering at the top of the blue area (x 745 to 867, y 15 to 102 at 2560), there in A too: ideally that red would swap places with the dark blue left in the top right corner, though its shade hides the dithering fairly well. The upper part got squished a lot but looks mostly acceptable. Both predictions: Claude held, `looks_score.py` picked A and was wrong. Traced lines (`blind38/trace.txt`, overlay `drawn.png`, crops `crops.png`): violet to blue at the left, three along the cyan and white boundary, a pale horizontal line at the left, the green diagonal, a large arc around the bottom right, the magenta streak, a short line at the bottom purple, an outline in the dark top right and the navy corner. Claude by eye agrees strongest with the green diagonal, the arc's orange side and the magenta streak; the pale lines and the violet to blue one are faint but there in crops; the dark outline and the bottom purple line are barely visible to Claude.

The owner had the right30 push set as their background: `~/Backgrounds/pixel_sorted_pushed_blue_2560x1600.png`.

The owner finds Claude's rating of their traced lines in blind 38 matches their own.

Second push batch (`flow2/`, from the rot180 map as before): rightwards 0.38 and 0.45, and 0.30 and 0.38 with the dark blue cells left in the corner traded for the reddest cells at the top of the blue area (the owner's idea; 19 cells at 0.30, 85 at 0.38). Claude by eye: 0.38 and up leave no blue in the top right. The swap at 0.30 changes little. With the swap, 0.38 has a redder, less mauve corner than without. The price at 0.38: the black moves to a band along the middle of the top edge, and the bottom right corner darkens. 0.45 gains nothing over 0.38. Rendering swap38 at full size.

Blind 39, 1280x800 (the owner cancelled the full size render): right30 against swap38. Key A=right30 B=swap38. Predictions before showing: `tools/looks_score.py` A.npy,20.779 B.npy,21.939 ; Claude by eye swap38, unsure (the black band along the top may count against it). Not fully blind: the owner had just opened swap38 alone.

Blind 39 answer (key A=right30 B=swap38): the owner says "The new one, B, looks better", though ideally the dark color now at the top middle gets pushed into a corner, top left or bottom right.

A letter board and moves on it (`tools/ascii_map.py`, `tools/layout.py board` and `move`; the owner's chess idea). The board of the flow2 swap38 map itself looks very unlike its sorted result (bottom half especially), as does a quick placement without sorting, so moves on that map would not do what the board shows. Using the sorted picture shrunk to 96x96 as the map (`board/` in the bench directory) and rendering it at 1280 gives the same board in all but a handful of squares. So moves start from the shrunk sorted picture.

How moves survive the sorter (2026-12-05, all from the shrunk sorted picture of flow2 swap38):
- Swapping two similar neighboring board squares (J10, K10) changed their sorted colors by at most one level.
- Swapping two distant 3x3 blocks (C5 to E7 with L3 to N5) was also largely undone. Guess at the cause: the exchanged colors are torn from their surroundings, and the sorter's neighborhood (W/10, wider than a square) pulls them back.
- 320x200 renders predict 1280x800 ones: board squares differ by 0.8 to 1.6 levels of 255 on average (max 5 to 14) over five maps, 22 s each (`board/small/` in the bench directory).
- Smooth circulations of a large region do stick, and repeated ones add up (`chess/steps.py`: four steps, each from the sorted result before). One step of the full height variant carried the top middle black to the top right corner, three steps carried it to rows 3 of columns O and P, but the blue came along down the right side. A single large smooth move works too (the blue push was one warp and one sort).

Blind 40 (2026-12-05), 1280x800, `blind40/` in the bench directory: swap38 (A) against one gentle circulation of it, `chess/g_55_70_8` (B; right part x > 0.55, y < 0.7, amount 0.08, from the shrunk sorted picture), chosen from 12 single circulations by eye. A further stretch of the dark corners towards each other (`chess/join.py`) was dropped first: a blue patch appeared top right and red still reached the edge. Prediction before showing: looks_score prefers B (20.82 against 21.94); Claude by eye prefers A, since B's top right corner has a blue arc under the dark green and dark blue back in the corner. Answer: A, "significantly better because the dark blue isn't in the top-right corner with A, while it is there with B". The eye prediction was right, looks_score was wrong.

Grouping measure (`tools/grouping.py`, 2026-12-05): the share of pixels outside the largest connected patch of its color class (CIELAB k-means classes), so positions and neighbors do not matter (the owner: all that matters is that a color stays together, a flipped image would be as good). On the seven A/B answers of blind 34 to 40 it agrees 7 of 7 with about 12 classes, 6 of 7 with 24 and 5 of 7 with 48. This is not a held out test: the class count was picked on these answers, several margins are a few thousandths, and it does not see hard edges. None of tonight's moved renders beats swap38 on it.

Blind 41, its first held out test, 1280x800 (`blind41/`): the best (`high4`) and worst (`wide2`) grouped of the eight multi step circulations. Key A=wide2 B=high4. Predictions before showing: grouping B (0.217 against 0.348), Claude by eye B. Answer: B, "due to having slightly less edges", though hard to judge as the two are so different. Their traces (`blind41/traces2.txt`): 9 strokes on A (7,049 px of line) against 5 on B (4,674 px). Both predictions held, on a pair with a large gap, so weak evidence for the measure.

Patch count search (2026-12-05, `search2/` in the bench directory): greedy random board cycles, pushes and whirls from swap38, each sorted at 320x200 without the grain pass, kept if `grouping.py` stray fell by 0.002. 148 candidates in 330 s, 19 kept, stray 0.182 to 0.043, ending in a very different layout with far fewer edges by eye, although nothing in the search measured edges. Clumping measures tried the same night did not match the owner's answers (log moment per patch 1 of 8; per color about a common center 5 of 8 with 12 classes), and a plain edge measure matched 4 of 8; stray matched 8 of 8.

Blind 42, 1280x800 (`blind42/`): swap38 against the search result. Key A=swap38 B=search2. Predictions before showing: stray B (0.042 against 0.192), Claude by eye B, clearly (one strong green diagonal and a red line on the right remain, with pink or red split between the left edge and the bottom right corner). Answer: B, the search result, "much better, because A has the magenta and pink clash in the bottom-right corner mainly I think". Both predictions held. A greedy search on the patch count alone beat the hand steered layout in under six minutes.

### Overnight search (started 2026-12-05 about 03:25)

Validation first, on the nine A/B answers of blind 34 to 42 (`search2/validate.py`): border length between color classes matched 5 of 9 (the owner's idea as a clumping score), bend strength (mean, 90th or 99th percentile) 4 of 9, stray at 24 classes 8 of 9. Along the owner's blind 41 traces the strongest nearby bend sits at the 83rd and 93rd percentile of the image, so bends find traced lines but do not rank images.

Design (`night/night.py`, `night/run.sh` in the bench directory): from the blind 42 winner, random board cycles, pushes and whirls at 320x200, kept if stray averaged over 8, 12, 18, 24 and 36 classes falls by 0.001 and the 99th percentile bend stays within 1.15 times the start's. 20 minute chains until 08:00, odd ones continuing from the best so far, even ones restarting from the blind 42 winner. Known gaps: snakes and edges are not scored, so finalists are judged by eye.

### Wanted: the layout steering done inside the CUDA sorter (the owner, 2026-12-05)

Ideally as much of the current layout work as possible would happen automatically in CUDA during the sorting, for any image, instead of a Python search around it: gathering each color into one clumped patch (moving, pushing or merging patches, the owner's fluid sim idea), avoiding snakes, and keeping gradients smooth. Open: a measure of these that matches the owner's eye (only the stray patch count does so far, on nine answers), and how to put it into the sorter without breaking unbiased global swapping.

Night results so far (2026-12-05):
- The chain from the blind 42 winner saturates: `night.py` chain 2 kept 3 of 549 tries, stray (five groupings) 0.038 to 0.029. Red stays on both the left and right sides and dark along the top. Chain 1 had first reused the seed of the earlier search and replayed its moves (found on the first look). Re-sorting from the layout of a result does not give its stray back exactly (0.034 became 0.038).
- Colour wheel plans (`wheel/`): hue as the angle around a centre, sorted with the usual 320x200 screen recipe. Every hue is one slice. Stray: white centre 0.074, black centre 0.041, off centre white 0.056 to 0.057; 99th percentile bends 1.9 to 2.5, below the band layout's 2.7. Whatever goes round the rim is split into the four corners. Forcing the extreme into one corner raised stray (0.061 to 0.153); guess: those plans hold far less dark or white than the colours do.
- Searches from the wheels (20 minutes, about 550 tries each, stray over five groupings): black centre 0.041 to 0.020 (chain 3, 5 kept), white centre 0.074 to 0.019 (chain 4, 22 kept). A second chain from chain 3 kept 1 of 547 (0.0196), so it has levelled off. Both beat the band layout's 0.029 with milder bends (2.1 and 2.2 against 2.7).

Blind 43 and 44, 1280x800 with the grain pass, pixel checks passed (`blind43/`, `blind44/`). Blind 43: A = chain 3 (black centre wheel), B = the blind 42 winner. Blind 44: A = chain 3, B = chain 4 (white centre wheel). Predictions before showing: stray (grouping.py, 12 classes: chain 3 0.021, chain 4 0.022, blind 42 winner 0.042) A in both, the second barely; Claude by eye A in both, clearly (one dark patch, a slice per hue, soft edges only; its flaws: white split over the four corners and three soft rays from the centre). Answers: pending.

Answers to blind 43 and 44 (2026-12-05): the owner picked B both times (the blind 42 winner, and chain 4), so stray and Claude's eye were wrong both times. The reason in both: black must never be in the center, it draws far too much attention. On 43 they noted that A's central black seemingly lets every color but white be one patch, while B has two blue and two magenta patches: B is still the far better background.
- Moving the black centre of the wheel off the middle (`wheel/wheel3.py`, six positions) was worse every time before any search: stray 0.065 to 0.174 against 0.041 centred.

## CPU sorter parity and an inexact division (2026-12-05)

The CPU sorter now has the CUDA sorter's `--lightness-weight`, `--mirror-borders`, `--passes` and annealing (the names lost their `cuda-` prefix; the old ones still work). Mirrored borders pad the image and reuse the clipped sums, and the debug build checks them against a slow reference. Mirroring, passes and annealing stay in majority mode, since minority mode keeps only a single clipped box current. 128x128, radius 8, 2,441 attempts per pixel, majority mode against CUDA with `--cuda-swap-schedule 1`, seeds 5 and 6: the two overlap within the seed spread for the default and each of the three options.

Adding them changed the default output. Cause: `-Ofast` let GCC divide the neighbor totals by their count through a reciprocal, estimated (`vrcpps`) or exact (`1/c`, then a multiply), depending on how the code happened to vectorize, so the truncated average could be off by one. `-mrecip=none` and `-fno-reciprocal-math` did not stop the estimate (GCC 16.2.1); `-fno-unsafe-math-optimizations` did. With that flag in both builds and mode switching off, old and new code give byte identical outputs (512x512, radius 8 and 64, 19 and 76 attempts per pixel), at the same speed (2.3 s for 1e8 attempts).

Found on the way: a CPU run that leaves majority mode is not reproducible in general, because the switch is decided by timing. The unchanged old build gave different outputs on 128x128 when the switch landed on step 64 instead of 128.

## Local swaps and fewer swaps from a layout start (2026-12-05)

Question (the owner): with clumping wanted, would local swaps be much faster? Experiment code in commit 886b0ea, then removed: `--cheat-tile-size` with the tile grid moved by a random offset every step (`SHIFT_TILES=1`), so pairs are local without fixed borders. Scripts in `local/` in the bench directory.

- From a shuffled start (512x512, radius 16) local swaps are far worse: at 2e10 attempts, global 3.5, tiles of 256 6.2, 64 40, 16 143 (two seeds agree).
- From the black wheel layout (1280x800, the wallpaper recipe without grain pass, one seed, judge radius 96): global 13.99; tiles 64 to 512 scored 14.4 to 14.6 with slightly more stray (0.023 to 0.025 against 0.022). Their shorter times came from pairs falling outside the image, which are skipped but counted. Global swaps with 0.4, 0.2, 0.1 of the attempts: 14.11, 14.27, 14.56 in 45, 23, 12 s (full: 112 s), stray unchanged. So local swaps give no speedup, and tiles of 128 also showed moire-like swirls (Claude, by eye). Why they form is not known.
- The recipe spends most of its time on the last 4% of the score. By Claude's eye the tenth run also has softer rays around the dark center. `layout.py render --effort 0.1` does this. Blind 45 asks the owner.

Blind 45 (`blind45/`, 1280x800 with the grain pass, pixel checks passed): the black wheel chain 3 map, A = a tenth of the swaps, B = the full recipe. Predictions before showing: judge at radius 96 (14.0 full, 14.6 tenth) B; stray (0.022 against 0.021) a tie within noise; Claude by eye A, slightly (the three dark rays from the center are softer). Answer: A (the tenth), slightly: the tendrils from the center have smoother gradients, most visibly around the blue one (`results/vision/2026-12-05_blind45.txt`). Claude's eye was right, the judge wrong. Neither is usable as a background, with black in the center. One layout, one seed, at 1280.

The pages of the click game (`tools/transition_test.py`) and of the tile tracing (`tools/trace_tiles.py`) were removed on 2026-12-05, with their results recorded above; commit 654201e still holds them.

A further 20 minutes from chain 4 (chain 6, seed 106) kept 1 of 556 tries (stray 0.0208 to 0.0197). All three wheel searches level off near 0.019 to 0.020, so more random moves of this kind are not worth running (2026-12-05).

GPU safety check (2026-12-05, after the option renames): `compute-sanitizer` memcheck on whole runs and racecheck on the first 6 launches matching `swap`, 64x64, radius 8, with the default, with mirrored borders, 3 passes, lightness weight 4 and annealing together, and with `--cuda-blur`: no errors or hazards, and the judge pixel check passed each time.

The flag also reaches `pixel-convert` and `judge`: with and without it, the converted test images (`--colors 512 512`, `--all-colors`, the elephant) and PNGs written back are byte identical and the box score of an unsorted 512x512 image matches in all printed digits; the blur score differs in the seventh digit (32.0518361 against 32.0518343). Earlier records stay comparable.

The scripts of this night (`night.py` searches, `wheel.py` to `wheel3.py`, the local swap runs and `validate.py`, which `night.py` reads) are in commit 254a6dc under `tools/night_2026-12-05/`. They expect to be run from the repository with their files in the bench directory.

Checked at full size (`local/moire_check.png`, native pixels): the swirls of the 128 tile image are in the file, fingerprint-like rings near the left edge, and it also has a brownish patch in the teal that the global run with a tenth of the swaps does not show. The cause of either is still unknown.

### Lightness steepness as part of a layout score (2026-12-05)

The owner: score the lightness distribution too. In blind 43 and 44 the black center of A also made very harsh edges, giving the red, blue and green tendrils; the harsh part is the areas between tendrils lying far too close to the black, circled at the magenta between blue and red (`results/vision/2026-12-05_blind43_circle.txt`, coordinates are on a 1024 wide canvas). A lightness-only view shows a sharp dark star there. On L alone (320x200, Gaussian 3): 99th percentile slope 1.04 for the black center wheel, 0.63 for the blind 42 winner, 0.82 for the white center wheel; bend 0.64, 0.57, 0.51. Both rank the rejected one worst. Three images, chosen after the answers, so this only shows the measures are not contradicted.

Center search (`night_center.py` in the bench directory: stray plus a penalty on very dark or bright central pixels, from chain 4, seed 201, 20 min): 2 of 503 kept, stray 0.0208 to 0.0179, but the center term hardly moved (2.98 to 2.91) and the white tendril is still there. The weight was too low or random moves rarely move it; not separated.

Can a black center have evenly rising lightness (the owner's question)? Tried a 96x96 map with lightness rising with the distance from the center and hue by angle (`radial/` in the bench directory, 1280x800). The recipe (radius 128 then 96) moved the black up and left and the sharp star came back. Radius 12 and 48 alone kept the black near the center but broke into patches and showed no smooth rise either. So no such image was made; whether one would look good is still open.

The owner suggested white in the center instead (2026-12-05): each hue has a light side to radiate from it, and the dark colors move to the sides. The unsearched start of chain 4 (`wheel/white_mid.npy`) does that: rendered at 1280 with `--effort 0.1` (`radial/white/final.png`). By Claude's eye: soft white center, one slice per hue, dark split over the four corners, a grey area at the left edge. Its stray is high (0.074 at 320x200), and chain 4's search then moved the white out of the center to lower it. Owner's verdict: pending.

The owner on `radial/white/final.png`: the center is good, but the four black patches are extremely distracting, and the current background still looks way better. Gathering the dark did not work (2026-12-05, all 1280, `--effort 0.1`, in `radial/`): the four off-center white wheels of the night (`w_dark_*`) came out with new edges and repeated colors; two plans with a dark frame (superellipse exponent 4 and 10) ended up nearly identical to the first, dark in the corners with bright top and bottom edges. Why the sorter pulls the dark into the corners is not established (guess: mirrored borders make a corner a cheap place for an extreme color).

That guess is wrong: the same plan sorted without mirrored borders (`radial/nomirror/`) has the same four dark corners. The cause is still open. One thing to check next is the plans themselves, whose darkest targets sit mostly in the corners.

The plan explains the dark corners: 98% of the darkest tenth of `wheel/white_mid.npy` lies in the four corner ninths, so the sorter only kept what it was given.

Search with the lightness steepness term (`night_light.py`, from the center search's result, seed 301, 20 min): 1 of 512 kept (stray 0.0211 to 0.019, steepness 0.791 to 0.769). Its render (`radial/light1/final.png`) has black in one corner only. By Claude's eye its flaws are the white streak from the bottom to the upper right, a dark red smudge at the upper left, and a dark green strip down the left edge. This layout descends from blind 44 B, which already had one black corner, so the term is not what produced that.

Redrawn plan (white middle, darkness fading in from the top left corner, reach 90 and 160 px at 320x200; `radial/one90`, `one160`): the dark is mostly in that corner, but there is a dark red smudge near it and green appears on both sides. By eye neither comes close to the current background.

A first check of "no solid black": on lightness alone (320x200, Gaussian 4) the current background is not different from rejected layouts: darkest point L 2.6 (black wheel 5.5, white wheel 2.8, `light1` 2.8) and 1.6% of the area below L 15 (1.6, 1.6, 2.0). So lightness alone does not capture it. A guess still to test: what matters is whether the dark areas keep a hue and how large each is.

Confirmed at 2560x1600 with the current background's layout (`flow/right30.npy`, `effort2560/`, one run each, video playing, so times are inflated): effort 0.1 / 0.3 / 1 took 178 / 231 / 414 s including placement and grain pass, judge at radius 192 14.01 / 13.44 / 13.17 (+6.4% / +2.1%), stray 0.203 / 0.204 / 0.204. By Claude's eye, overall and in two 500 px crops, the three are nearly indistinguishable. The times fit 152 s fixed plus effort times 262 s, so the fixed part is now most of a render. `layout.py render` defaults to 0.1 from now on (the owner had preferred 0.1 slightly in blind 45); `--effort 1` gives the old recipe.

Profile of one 2560x1600 render at effort 0.1 (`cProfile`, 140 s; output byte identical to the earlier run): grain pass 79 s, of which `cv2.sepFilter2D` 72 s (one full image filter in each of 3000 rounds); GPU sorter and other subprocesses 31 s; `hilbert_index` for the color order 15 s; placement 9 s. OpenCV here has no CUDA. Speeding up renders further means porting the grain pass to CUDA; caching the color order would save about 15 s.

### The grain pass on the GPU (2026-12-05)

`src/cuda/grain.cu` (`build/pixel-grain`) runs the loop of `tools/dither_prototype.py`; Python still converts colors and draws the random offsets, from the same generator. On a 1280x800 image: 1.9 s against 19.1 s on the CPU, and no pixel differs between the two outputs. A whole 2560x1600 render at effort 0.1 differs in 34 of 4 million pixels from the CPU grain pass one (rounding) and took 87 s against 178 s (the 178 s with video playing, so the gain is partly that); the loop itself printed 6 s. Pixel check passed. `compute-sanitizer` memcheck and racecheck (64x64, 30 rounds): clean. What is left of a render is mostly the GPU sort, the color ordering (about 15 s) and placement (about 9 s).

## Multithreaded CPU sorter (2026-12-05)

`--threads N` (default 1). Above 1, the pairs of a majority step are consecutive elements of the CUDA sorter's Feistel permutation, so they are disjoint and need no locks, and every random number comes from the pair's index. The box passes are split by rows and column strips (OpenMP). Minority mode stays single threaded. One thread draws pairs as before, with byte-identical output (checked with mirrored borders, which disables the timed switch to minority).

Power saver, one unrelated process keeping a core busy, milliseconds for the same attempts (4096x4096 all colors, radius 128, 400e6 attempts; threads 1, 4, 8, 12, 16, 22):

| | 1 | 4 | 8 | 12 | 16 | 22 |
| --- | --- | --- | --- | --- | --- | --- |
| mirrored | 17778 | 11768 | 11083 | 11625 | 12072 | 13000 |
| annealing at T 1 (majority only) | 17508 | 8741 | 8226 | 8228 | 8544 | 9163 |

The outputs of 2, 8 and 24 threads were identical at 512x512, and of 4 and 24 at 4096x4096. Gains stop at about 4 to 8 threads. Guess: the box passes are limited by memory bandwidth (in the 8 thread profile they take about a third of the samples). 24 threads at 512x512 with the core already busy took 22 s instead of 6 s, because libgomp's waiting threads spin; leave a core free.

Quality per attempt is the same (judge, seeds 1 / 2, default options):

| image, attempts | 1 thread | 8 threads | time, 1 and 8 |
| --- | --- | --- | --- |
| 512x512, 1e8 | 21.53 / 21.53 | 21.98 / 21.47 | 2.4 s, 1.0 to 1.7 s |
| 512x512, 1e9 | 6.88 / 6.77 | 7.04 / 6.73 | 19.1 s, 17.0 s |
| 4096x4096, 4e8 | 118.57 / 118.57 | 117.09 / 117.05 | 20 s, 13 s |

Long runs on small images gain little, since they spend their time in minority mode. Also found: the mirrored totals allocated and zeroed their padded buffers every step. Keeping them took the single threaded mirrored run above from 34.3 s to 17.8 s with identical output.

The README comparison (512x512, radius 16, 60 s, 2026-12-05): 1 thread ends at 4.73, 8 threads at 4.78, with the same time to each level, and the CUDA runs at 3.26 greedy and 2.40 annealed. Both CPU runs switch to minority mode early, so the graph was left as it is, with a note in the README. To gain there, minority mode would need threads.

## Why slow cooling hurt: the starting temperature (2026-12-05)

512x512, radius 16, current default schedule. Mean judge score of seeds 1 to 4 for each starting temperature T0; both lengths are 20 half lives.

| T0 | 6e5 | 1e6 | 1.7e6 | 3e6 | 5e6 | 1e7 |
| --- | --- | --- | --- | --- | --- | --- |
| 80,000 per pixel, half life 4,000 | 2.94 | 2.54 | 2.28 | **2.21** | 2.41 | 2.80 |
| 320,000 per pixel, half life 16,000 | 2.26 | **2.05** | 2.07 | 2.28 | | 2.77 |

Also 3e5 with the long half life: 2.75; 8e5: 2.11. With 8 seeds at T0 3e6 the long slow run scored 3.1% worse than the short one (2.296 against 2.226, worse in 7 of 8), so the old observation is real, and 320,000 with half life 4,000 scored 2.077.

The best starting temperature falls as the half life grows. At T0 3e6 the long half life spends four times as many attempts above the temperatures where the short one does its work, and starting colder removes the loss. So time spent too hot damages the result, as guessed (what it damages in the image was not looked at). A start that is too cold is also bad: it quenches.

Consequence: retune T0 whenever the half life changes. Tuned, four times the time with four times the half life (2.05) ties four times the time with a longer greedy tail (2.06 to 2.08), both about 7% below the short run. Not tested at 4096x4096.

A third length, 20,000 per pixel with half life 1,000: mean of 4 seeds 3.19 (T0 2e6), 2.89 (3e6), **2.79** (5e6), 2.81 (7e6), 2.99 (1e7). The best T0 per half life per pixel is then about 6e6 at 1,000, 3e6 at 4,000 and 1.3e6 at 16,000, close to **T0 = 3e6 * sqrt(4,000 / half life per pixel)** for 20 half lives at 512x512, radius 16. This also bears on the feedback controlled temperature idea: a controller's main job would be to find this, which the rule now does for this configuration.

Check at 4096x4096, all colors, radius 128, seed 1, 20 half lives (judge radius 128):

| T0 | 1e7 | 2.3e7 | 4.6e7 | 9e7 | 1.8e8 |
| --- | --- | --- | --- | --- | --- |
| 340 per pixel, half life 17 | 21.11 | **20.83** | 21.30 | 22.56 | 22.98 |
| 1,360 per pixel, half life 68 | 8.89 | **8.83** | 8.90 | 9.47 | 10.30 |

The rule predicts 4.6e7 and 2.3e7. It holds for the longer run; for the shorter one it is too hot (2% worse than 2.3e7). So it does not carry over as is: here the best T0 hardly moves with the length, and 2e7 to 3e7 serves both. The earlier 4096 recipe (T0 1e8) used radius 512, lightness weight 16 and mirrored borders, so it is not comparable.
