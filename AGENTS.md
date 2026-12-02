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

- `make` builds everything (and resets PGO to OFF), `make demo` builds the OpenCV camera demo, `make bench` runs the CPU vs CUDA comparison (variables are listed in the Makefile), `make pgo` builds with profile-guided optimization. A stale PGO profile fails with a coverage-mismatch error: run `make`.
- Binaries are in `build/`: `pixel-sorter` (CPU), `pixel-sorter-cuda`, `judge`, `pixel-sorter-demo`.
- All Python scripts live in `tools/` (`pip install -r tools/requirements.txt`: numpy, pillow and scikit-image). Put the venv in the session scratchpad, since a reboot wipes `/tmp`.
- Use `--max-attempted-swaps N` and `--seed S` for exact, reproducible comparisons: the same seed and input give a byte-identical output. Do not cut runs off by time when comparing strategies.

## Measuring

- Run-to-run spread is 1.3 to 3.5% (sorter seed and noise seed). A difference under about 5% from one run means nothing: average several seeds.
- The laptop is deliberately on power saver. Compare timings only within one session.
- **Profile before reading SASS.** Use Nsight Compute: `ncu --set full -o report --launch-skip 6 --launch-count 3 build/pixel-sorter-cuda in.npy out.npy -k 100 --max-attempted-swaps 100000000`. Read `report.ncu-repz` with `ncu --import`. It needs the `nsight-compute` package and `options nvidia NVreg_RestrictProfilingToAdminUsers=0` in `/etc/modprobe.d` (and a reboot). Only then read SASS (`cuobjdump -sass -fun <mangled name> build/CMakeFiles/cuda_sorter.dir/src/cuda/cuda_sorter.cu.o`) for the lines behind the dominant stall. Earlier SASS-first reading of `swap_kernel` pointed at divisions that the profile showed to be irrelevant.
- The swap kernel is latency bound on scattered loads and the vertical pass is DRAM bound, so fewer bytes and better coalescing beat arithmetic savings.

## Invariants of the sorters

- True unbiased stochastic sorting: no tiling or sectioning in the real algorithms.
- CUDA pairs come from a 4-round Feistel permutation with cycle walking, so consecutive elements form disjoint pairs and no locks are needed (it is not Philox).
- Neighbor totals are stale uint32 sums recomputed after each step. The sorter exits with a message if the radius overflows 32-bit totals.
- The CPU switches between majority and minority mode automatically from the measured energy drop per second.
- The judge score is the mean squared CIELAB difference between each opaque pixel and the exact neighbor average, shared with the demo through `src/score.{h,cpp}`.

## Machine constraints

- About 15 GB of RAM: exceeding it kills the whole desktop session. Run big jobs serially.
- Put task directories under `~/agent-workspaces/`, scratch files in the session scratchpad.
