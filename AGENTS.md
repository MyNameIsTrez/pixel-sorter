# Agent notes for pixel-sorter

Rules learned while working on this repo. Measurements and literature live in `RESEARCH.md`; add results there, not here.

## Goal

Find the fastest way to reach the lowest judge score on huge images. Anything goes for a strategy (the judge can't be fooled), as long as `build/judge --reference input.npy output.npy` passes: it fails unless the output's pixel histogram equals the input's. The cheat sorters and `--cheat-tile-size` are baselines that support the hypothesis that global stochastic sorting wins, not real strategies.

## Workflow

- Commit and push finished work without asking: `git fetch`, `git rebase origin/master`, `git push`. Never force-push. A dirty tree blocks the rebase, so `git stash -u` first.
- Commit messages end with `Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>`.
- Never use em-dashes in code, comments, commits or docs.
- Check CI after pushing with `gh run watch <id>` (a `sleep` before `gh run list` is blocked).

## Building and running

- Build with `cmake -S . -B build && cmake --build build --parallel 4` (PGO is off unless configured otherwise). `python tools/bench.py <name> --bin <sorter>` runs the CPU vs CUDA comparison, `tools/pgo.sh` builds with profile-guided optimization (a stale profile fails with a coverage-mismatch error: run it again or reconfigure with `-DPIXEL_SORTER_PGO=OFF`).
- Binaries are in `build/`: `pixel-sorter` (CPU), `pixel-sorter-cuda`, `judge`, `pixel-sorter-demo`.
- All Python scripts live in `tools/` (`pip install -r tools/requirements.txt`: numpy, pillow and scikit-image). Put the venv in the session scratchpad, since a reboot wipes `/tmp`.
- Use `--max-attempted-swaps N` and `--seed S` for exact, reproducible comparisons: the same seed and input give a byte-identical output. Do not cut runs off by time when comparing strategies.
- Every so often check memory safety: CI builds the C++ with ASan and UBSan; for the GPU run `compute-sanitizer --tool memcheck` and `--tool racecheck` on a small image. nvcc, host compiler and ptxas warnings are errors in `CMakeLists.txt`.

## Measuring

- On the all colors input at radius 128, two sorter seeds differ by 0.1 to 0.5% (600 s, same shuffled image). Treat a difference under about 1% from one run as noise, and use at least two seeds.
- The laptop is deliberately on power saver. Compare timings only within one session.
- Experiments take about 10 s per run (user's rule, 2026-12-03), normally 512x512 from `build/pixel-convert --colors 512 512 c512.npy` at radius 16 with 80,000 attempts per pixel. Longer runs are acceptable only while checking how well short results map to large images; announce them and why. Image size is part of the configuration: confirm winners on the 4096x4096 image of all 16.7 million colors (`--all-colors`).
- Test images hold evenly spread colors, shuffled, since repeated colors make an easier problem. Their sides are powers of two. Small images are a goal of their own: the user wants highly sorted camera frames at 60 FPS.
- Run experiments with `python tools/experiment.py`, which records them in `results/runs.jsonl`; `tools/results_table.py` tabulates it.
- Do not take timed measurements while a video plays on the laptop (the GPU is about 7% and the CPU 11% slower).
- Use kernel radius 128 (the default) for measurements from 2026-12-02 on. Scores at radius 100 are not comparable with it.
- **Profile before reading SASS.** Use Nsight Compute: `ncu --set full -o report --launch-skip 6 --launch-count 3 build/pixel-sorter-cuda in.npy out.npy -k 100 --max-attempted-swaps 100000000`. Read `report.ncu-repz` with `ncu --import`. It needs the `nsight-compute` package and `options nvidia NVreg_RestrictProfilingToAdminUsers=0` in `/etc/modprobe.d` (and a reboot). Only then read SASS (`cuobjdump -sass -fun <mangled name> build/CMakeFiles/cuda_sorter.dir/src/cuda/cuda_sorter.cu.o`) for the lines behind the dominant stall. Earlier SASS-first reading of `swap_kernel` pointed at divisions that the profile showed to be irrelevant.
- For the CPU sorter, profile with `perf record -e cycles:u` and read `perf annotate` before changing code (it works without sudo here).
- Write microbenchmarks whenever a question is about the generated code, for example whether GCC or clang emits a poor vector sequence: time the variants in a small program in the scratchpad, check their asm with `objdump -dC`, try both compilers, then confirm in the real sorter, since a microbenchmark can miss what the surrounding code does.
- The swap kernel is latency bound on scattered loads and the vertical pass is DRAM bound, so fewer bytes and better coalescing beat arithmetic savings.

## Investigating results

- When a result is worse than expected (a slower kernel, a higher score, a strategy that should have won), find out why before moving on. Form a hypothesis, test it with a measurement or a controlled experiment (same seed, same attempts, one change), and write the explanation and the evidence into `RESEARCH.md`. "It did not work" is not a finding.
- Never accept an unexplained number: if a curve flattens, a frame looks off or a speedup is smaller than the arithmetic predicts, look at the frames, the profile and the counters until the cause is known.
- A negative result with a known cause is worth recording as much as a win.

## Keeping experiments

- No long-lived experiment branches or PRs, and no extra programs in CI for experiments. Master holds only code in use.
- Record each experiment in `RESEARCH.md` with its design, command and result. Commit its code before deleting it, and note that commit there.

## Invariants of the sorters

- True unbiased stochastic sorting: no tiling or sectioning in the real algorithms.
- CUDA pairs come from a 4-round Feistel permutation with cycle walking, so consecutive elements form disjoint pairs and no locks are needed (it is not Philox).
- Neighbor totals are stale uint32 sums recomputed after each step. The sorter exits with a message if the radius overflows 32-bit totals.
- The CPU switches between majority and minority mode automatically from the measured energy drop per second.
- The judge score is the mean squared CIELAB difference between each opaque pixel and the exact neighbor average, shared with the demo through `src/score.{h,cpp}`.

## Machine constraints

- About 15 GB of RAM: exceeding it kills the whole desktop session. Run big jobs serially.
- Put task directories under `~/agent-workspaces/`, scratch files in the session scratchpad.
