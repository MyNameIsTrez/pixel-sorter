# Agent notes for pixel-sorter

Rules learned while working on this repo. Measurements and literature live in `RESEARCH.md`; add results there, not here.

Write lasting notes (rules, preferences, background) into this file, not into one agent's private memory: other agents, such as OpenCode's DeepSeek, only see the repository.

## Goal

The project started because the Cortex Command community disliked how poorly `input/palette.png` (16x16, 255 colors) is sorted: it has runs of colors, but badly done, and looks very noisy. That small palette is a real use case, so judge results on it by eye too. For the owner the sorted palette is a swatch to pick colors from when drawing art, so colors may go anywhere (nothing needs pinning, the magenta included). The game refers to colors by position, but the owner does not expect it to adopt a reordered palette.

Find the fastest way to reach the lowest judge score. Huge images matter, and so do small ones: the user wants highly sorted camera frames at 60 FPS. Anything goes for a strategy, as long as `build/judge --reference input.npy output.npy` passes: it fails unless the output has the input's shape and pixels. The cheat sorters and `--cheat-tile-size` are baselines that support the hypothesis that global stochastic sorting wins, not real strategies.

Since 2026-12-04 the owner sees the big gains in quality in what is sorted for (color model, judge, kernel) and, as before, in the starting layout, no longer mainly in speed, since runs already converge quickly. Speed still helps turnaround: work on it when it holds those back.

## Workflow

- Make research and design choices yourself, say what was chosen and why, and carry on. The owner: "This is your project, always do whatever you think is best". Destructive or outward facing actions are not covered.
- The judge's scoring function may be changed freely (kernel shape, distance, weighting), and a sorter's objective need not match it. Scores from different metrics are not comparable.
- Keep working while there is a next step. Do not stop to report if you have no question: "Keep going, you didn't have any question for me so I don't know why you even stopped".
- Commit and push finished work without asking: `git fetch`, `git rebase origin/master`, `git push`. Never force-push. A dirty tree blocks the rebase, so `git stash -u` first.
- Commit messages end with `Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>`.
- Notify the owner only when you need them (a question, a comparison to look at, a result worth their time), not after every reply: `notify-send "pixel-sorter" "what you need"`. Either keep going, or notify and stop: never stop silently ("either you notify and stop, or you keep going"). While you keep going, no notification is needed unless you need them.
- Never use em-dashes in code, comments, commits or docs.
- Check CI after pushing code with `gh run watch <id>` (a `sleep` before `gh run list` is blocked).

## Building and running

- Build with `cmake -S . -B build && cmake --build build --parallel 4`. Binaries are in `build/`: `pixel-sorter` (CPU), `pixel-sorter-cuda`, `pixel-sorter-demo`, `pixel-convert` and `judge`. nvcc, host compiler and ptxas warnings are errors.
- PGO is off unless configured otherwise. `tools/pgo.sh` builds with it; on a coverage mismatch error (stale profile), run it again or reconfigure with `-DPIXEL_SORTER_PGO=OFF`.
- All Python scripts live in `tools/` (`pip install -r tools/requirements.txt`).
- Every so often check memory safety: CI builds the C++ with ASan and UBSan; for the GPU run `compute-sanitizer --tool memcheck` and `--tool racecheck` on a small image. Racecheck over a whole run can need over 9 GB of RAM even on 64x64: check one kernel at a time with `--kernel-name regex=swap_kernel --launch-count 6`, which stayed under 600 MB (2026-12-04).

## Experiments

- Never start a long unattended run before seeing output from a short one, even when the owner is asleep and long experiments are allowed. Chain runs of about 20 minutes and look at each result before starting the next (the owner, 2026-12-05, about a 4.5 hour search loop: a bug or a needed improvement would only show at the end). The first such check found that a run had reused an earlier run's random seed.
- A run takes about 10 s (user's rule, 2026-12-03): normally the 512x512 image from `build/pixel-convert --colors 512 512 c512.npy`, radius 16, 80,000 attempted swaps per pixel. Longer runs are acceptable only while checking how well short results map to large images; announce them and why.
- Image size is part of the configuration. Confirm winners on the 4096x4096 image of all 16.7 million colors (`--all-colors`) at radius 128.
- Test images hold evenly spread colors, each once, shuffled: repeated colors make an easier problem. Their sides are powers of two.
- Run with `python tools/experiment.py`, which records config, score and commit in `results/runs.jsonl`. `tools/results_table.py` tabulates it. `python tools/bench.py <name> --bin <sorter>` gives the CPU vs CUDA comparison.
- Compare strategies with `--max-attempted-swaps N` and `--seed S`, never with a time limit: the same seed and input give a byte-identical output. A change meant only to be faster must keep the output identical. Exception: a CPU run (even a short one on a small image) is only reproducible if its switch from majority to minority mode falls on the same step, which is decided by timing. To compare CPU code, set `can_use_minority` to false in both builds. `--mirror-borders` or annealing also disables the switch. `--threads` above 1 draws pairs differently from 1 thread, but all such counts give the same output. Leave a core free: with more threads than free cores the CPU sorter gets several times slower.
- Use at least two seeds. They differ by 0.1 to 0.5% on the full size image (radius 128, 600 s), and by up to 8% on annealed 512x512 runs. A difference within the seed spread is noise.
- Scores at different radii or from other test images are not comparable.

## Timing and profiling

- The laptop is deliberately on power saver, and the GPU runs into its power cap. Compare timings only within one session.
- Keep it on power saver at every battery level and never switch it to another profile: the owner hates the loud fan noise. If it is found on one, set it back: `busctl set-property net.hadess.PowerProfiles /net/hadess/PowerProfiles net.hadess.PowerProfiles ActiveProfile s power-saver` (`powerprofilesctl` failed with a missing `gi` module on 2026-12-03).
- The screen locks after 5 idle minutes, and window calls (`cv::waitKey`) then take far less time. Run anything that times the demo under `gnome-session-inhibit --inhibit idle --reason benchmark <command>`, which only lasts as long as the command.
- Do not take timed measurements while another run is going or a video plays (video: GPU about 7% and CPU 11% slower).
- **Profile before reading SASS.** Use Nsight Compute: `ncu --set full -o report --launch-skip 6 --launch-count 3 build/pixel-sorter-cuda in.npy out.npy --max-attempted-swaps 400000000`, then `ncu --import`. It needs the `nsight-compute` package and `options nvidia NVreg_RestrictProfilingToAdminUsers=0` in `/etc/modprobe.d` (and a reboot). Only then read SASS (`cuobjdump -sass -fun <mangled name> build/CMakeFiles/cuda_sorter.dir/src/cuda/cuda_sorter.cu.o`) for the lines behind the dominant stall.
- For the CPU sorter, profile with `perf record -e cycles:u` and read `perf annotate` before changing code (works without sudo here).
- Write a microbenchmark whenever a question is about generated code, for example whether GCC or clang emits a poor vector sequence: time the variants in a small program, check their asm with `objdump -dC`, try both compilers, then confirm in the real sorter.
- At 4096x4096 the swap kernel is latency bound on scattered loads and the box passes are DRAM bound, so fewer bytes and better coalescing beat arithmetic savings.

## Investigating results

- When a result is worse than expected, find out why before moving on: form a hypothesis, test it with a controlled experiment (same seed, same attempts, one change), and write the explanation and evidence into `RESEARCH.md`. "It did not work" is not a finding.
- Never accept an unexplained number: if a curve flattens, a frame looks off or a speedup is smaller than the arithmetic predicts, look at the frames, the profile and the counters until the cause is known. Mark guesses as guesses.
- A negative result with a known cause is worth recording as much as a win.

## Screening at 256x256

Since 2026-12-04 screen layouts and look for creases on 256x256 images, not 4096x4096 (the owner's idea; measurements in RESEARCH.md, "How small an image still shows the creases").

- Use 65,536 evenly spread colors, 4096's swaps per pixel, and the neighborhood scaled with the width: `--cuda-passes 3 -k 4` stands for `--cuda-passes 4 -k 64`.
- The owner traces the raw 256 image, and finds that easier than 4096: where colors change fast it turns grainy, and "that noise _is_ the edge signal for me".
- For the slope judge, smooth the 1024 px view with a Gaussian of sigma 4 first.
- Talk about the same image the owner is looking at. A smoothed copy is only an input to measurements, never the picture to argue from.
- If the owner sees something there that you do not, look at 512, then 1024.
- Keep an experiment at 256 to about 5 minutes, then look at the result before running more (the owner, 2026-12-04): chain short runs rather than starting a 50 minute one.
- 4096 decides about the final background, and near ties between layouts (about 2% in the slope judge) need it too.

## Wallpaper layouts

- The starting arrangement comes from a layout map: a 96x96 color plan, not pixels. Changing or blending maps keeps the histogram, since every input color is still placed exactly once.
- `python tools/layout.py combine BASE.npy OTHER.npy OUT.npy --region LEFT TOP RIGHT BOTTOM` takes OTHER inside the region (fractions from the top left) and BASE outside, with a soft edge. Use it when the owner likes different parts of two results. Look for a new line along the seam.
- Start moves from `python tools/layout.py board SORTED.png OUT.npy`: rendering that map gives nearly the same board (2026-12-05). A pushed or hand made map's own board can look very unlike its sorted result.
- `python tools/layout.py move MAP.npy OUT.npy J10 K10 L10` cycles board squares (each goes to the next named, the last to the first) and prints the planned board, for chess-like strategy with the owner.
- `python tools/layout.py render MAP.npy DIR [--width 2560]` places the colors, sorts with the wallpaper's recipe, runs the grain pass and the judge's pixel check, and writes `DIR/final.png`. Screen at 1280 wide (about 1 minute).
- To talk strategy about where colors are, print the image with `python tools/ascii_map.py IMAGE` (the owner's idea, 2026-12-05: "this is very much like chess") and use its coordinates (columns A to P from the left, rows 1 to 10 from the bottom). Paste the grid into your reply.
- Maps are in `~/agent-workspaces/pixel-sorter-bench/`: `maps/climb11.npy` was the grain pass background's, `climb4/best.npy` the one it was compared with in blind 34, `combine/map.npy` those two combined (bottom left from climb 4, blind 35), `spike/rot180.npy` that with the area around the bottom left spike rotated (blind 37), `flow/right30.npy` that pushed rightwards to remove the blue at the top right, the current background (blind 38).

## Keeping experiments

- No long-lived experiment branches or PRs, and no extra programs in CI for experiments. Master holds only code in use.
- Record each experiment in `RESEARCH.md` with its design, command and result. Commit its code before deleting it, and note that commit there.

## The look the owner prefers

My understanding from their reactions, not a specification. Correct it when they say otherwise.

- One taste at every scale (confirmed by the owner for the second half): neighbors should blend as smoothly as the colors allow. The foggy look needs millions of colors; a 16x16 palette cannot look foggy, so there it means clean, even ramps.
- On input/palette.png they loved the box sorter run with a shrinking radius (12, 8, 4, 2, 1, recipe in RESEARCH.md): one place per color and small steps between neighbors. Use it as the reference there.
- Hard lines are far worse than harsh gradients (2026-12-04): "ideally the image would have zero hard lines and zero harsh gradients, but harsh gradients are way more acceptable than hard lines". Weight measures of bends (second derivatives) above measures of slope.
- What counts when comparing layouts (the owner, 2026-12-05, blind 41): mostly edges and the number of duplicate color patches. A patch should also be clumped up: one long connected yellow wandering all over looks worse than a compact one, and two fairly compact yellow patches can beat it. Where a color sits and what it borders do not matter by themselves.
- Two goals for the background (the owner, 2026-12-05): smooth all hard edges, and combine patches of the same color into one (for example, move the blue at the top right and the bottom into the big blue area at the top left). Moving colors between areas for this is asked for.
- On the first goal (the owner, 2026-12-04): fix all hard edges. On the grain pass background of that day there were seven, and Claude and the owner agreed on all of them at full size; the owner trusts Claude to detect them (RESEARCH.md, tile tracing).
- Large, calm, smoothly blending areas. The soft, foggy, dreamy 4096x4096 result of the gradient start delighted them.
- Each color gathered in one place. Two separate areas of the same color look suboptimal to them, and so does a lone patch of an out of place color (a magenta patch inside blue).
- Bands converging on one point (a vanishing point), as in blind test 14 A, where they seemed to be conjured from the dark corner.
- For camera sized images: few patches (blur score with broad 16, eye 3, the default).
- The blur score's soft look and, on repeated palettes, the box score's hard edged cells have both been liked. Keep both available.

- Best 4096x4096 look so far (blind test 12): `-k 512 --cuda-lightness-weight 16 --cuda-mirror-borders --cuda-anneal-temperature 1e8 --cuda-anneal-half-life N/12 --max-attempted-swaps N`, N = 5,400 per pixel, from shuffled. N = 340 (about 9 s) looks as good to the owner (blind test 13). Hot annealing removes the curved edges, mirroring the straight lines.

- For the live camera they much prefer sorting each frame from scratch over starting from the previous frame, "since it actually really reacts to the camera", even though the latter looks more sorted.
- On the 10 minute 4096x4096 runs of 2026-12-04 they ranked the sort small then enlarge box result above the foggy gradient start one (calmer, as the box score says), and above radius 128 only, which repeats color patches (box512 catches that, 23 against 157). The latter they still find very pretty in its own way.
- They suspect the biggest remaining gains are in the starting arrangement (2026-12-04).
- The flaw they notice most in the best box result (2026-12-04) is a long thin ridge: the dark saturated red line from the center to the top right corner ("high-level tendrils"). The ideal image has neither such lines nor repeated patches of one color. Look for large scale lines before small blemishes.
- Blind test 15 (2026-12-04): the climbed seed 11 map result is the best they have seen. They dislike separate dark spots, sharp rounded edges and tendrils; a subtle symmetric star of soft bands from the center hardly bothers them.
- The gradient start (a then b) sorted with the box sorter for 330e9 attempts is the best looking one yet to them (2026-12-04), and became their desktop background (replaced later that day by the 2560x1600 climbed map wallpaper, `~/Backgrounds/pixel_sorted_som_map_mirror_2560x1600.png`, replaced again by the wider neighborhood one, `~/Backgrounds/pixel_sorted_wider_neighborhood_2560x1600.png`, blind test 29: radius 256 then 128 with `--cuda-passes 3`, mirrored, climbed map start; replaced the same evening by `~/Backgrounds/pixel_sorted_grain_pass_2560x1600.png`, blind test 31: radius 256 then 192, then `tools/dither_prototype.py`; replaced on 2026-12-05 by `~/Backgrounds/pixel_sorted_combined_layout_2560x1600.png`, blind test 35: the combined layout, see "Wallpaper layouts"; replaced the same day by `~/Backgrounds/pixel_sorted_merged_spike_2560x1600.png`, blind test 37: `spike/rot180.npy`; replaced the same day by `~/Backgrounds/pixel_sorted_pushed_blue_2560x1600.png`, blind test 38: `flow/right30.npy`). They agreed to the plan: cheap trials first (check that small runs rank layouts like 4096 does), many starting layouts (black and white placement, sphere maps, self-organizing maps), measures for tendrils, ridges and repeats, then blind comparisons.
- Black must never be in the center of the background (the owner, 2026-12-05, blind 43 and 44): it draws far too much attention. A white tendril through the middle is "a bit distracting", far less than central black. This outweighs fewer duplicate patches, and no patch count or score sees it. Check every layout for it before showing it.
- Keep dark colors gathered: every way of spreading or dithering black (over all colors, as blue noise, or only among dark colors) looked far worse to them than solid black patches (2026-12-04).
- The background's colors stay evenly spread over all 16.7 million: choosing which colors to leave out, to make a smoother image, feels like cheating to the owner (2026-12-04). Only the arrangement may change.
- Do not start steering composition (where areas end up) unless the owner asks: there are countless ways to compose the pixels, "which is why I'm hesitant to open that wormhole". The shuffle decides the layout.

Later on 2026-12-05 the owner doubted the weight of this goal: their current background (`flow/right30.npy`) has blue, magenta and yellow in several patches and still looks prettier than every layout from the night's patch count searches, so "maybe the patch count doesn't matter as much as I thought". White in the middle is not by itself a way to a prettier image either. Judge candidates against the current background by eye, not by stray.

What they like about that background (2026-12-05): there is no solid black anywhere, because the dark colors are spread into three main spots that still have color (blue and red dithered at the top of the blue area at the top left, a magenta, blue and purple top right corner, a magenta, pink and red bottom right area), and the rest is nice and bright (green in the center, orange, yellow and cyan near it). They have no concrete idea how to beat it.

## Judging a result by eye

When the owner reports what they see, answer every observation separately: look at that spot in the image, then say whether you agree, partly agree or cannot see it, with a red circled copy. Recording their ranking alone is not an answer.

Some image viewers (Claude's among them) draw a large montage with flat color bands that are not in the file. Check a crop at full size before reading anything into banding.

Open the output image and ask what a better arrangement would look like, not only what it scores. Repeated areas of one color, long borders or leftover structure from the input suggest the sorter is stuck. Test that by constructing the arrangement you expect to be better and scoring it. (The owner had to point out two white areas on the elephant; one area scored twice as well.)

You can see distracting shapes yourself: on blind test 11 the circles Claude drew on oval edges matched exactly what the owner saw (2026-12-03). So look for them in every output before showing it (each image at about 1200 px, not only a small montage), such as sharp curved edges, straight lines and outlines. Treat them as flaws that count heavily in your own ranking, since there you had underweighted them, and investigate them without waiting for the owner to point them out.

On a whole image they trace only the most important creases (limited attention, 2026-12-04): an untraced crease is not one they cannot see. Never count untraced places as clean.

When the owner paints their flaws onto an image, always compare the strokes against the clean image yourself, stroke by stroke in enlarged crops: they said you judge that much better than any function (2026-12-04). Measures come second. A flaw that counts most gets said in words, since they paint everything in black. They draw with the mouse and are not good at drawing: read each stroke as pointing at a nearby feature, not as its exact place, shape or length.
- Every visual test or comparison is judged at the owner's preferred laptop brightness: they hold Fn+F7 down to the lowest level, then press Fn+F8 six times. Ask for that, and check `/sys/class/backlight/*/brightness`.
- To test what the owner can see, use `python tools/vision_test.py page.html`: they click soft lines on a plain field, "almost like an aim trainer", which they like far more than picking one of four squares (2026-12-04). Mouse only, no keyboard shortcuts. The owner finds drawing (holding the left button) easiest, so have them trace what they see, every line or edge, with nothing counted as wrong (`--context` does this). Show no missed lines and no scores while they play ("that could stress me out"). Log every trial and offer the results as a file download.

## Asking the owner to compare images

Doing the same style of test more than once bores the owner (2026-12-04): vary the task. To rank what bothers them, `tools/compare_test.py` shows two squares and they click the harsher one, which needs no threshold from them. Offer no "about the same" button: pressing it annoyed them more than picking one at random. In tracing tests ask them to draw the most obvious lines first (stroke times are logged), and avoid squares where a loud line competes with the faint one under test.

Prefer the click framework of `tools/vision_test.py` over static 2x2 grids and painting (the owner, 2026-12-04): show the images in a page where they click where they see creases, save the positions as a file, and keep the comparison blind.

Once the Sander color model (RESEARCH.md, fitted to what the owner can see) says something solid, use it for these comparisons too: to choose what goes into a 2x2 grid, and to predict the owner's ranking next to the box score and the eye (their wish, 2026-12-04). Downscaled views and pixel values show an agent lines the owner may not see.

- `tools/looks_score.py` is fitted to a handful of the owner's rankings of 4096x4096 results. It mostly measures how much areas stand out from their surroundings, which the owner minds more than fine grain or the number of patches. Use it alone for clear differences. Ask the owner when results are close, look different in kind from anything they have ranked, or the choice changes what happens next. They welcome being asked.
- Do not use it to choose between sorter lightness weights (`--cuda-lightness-weight`): it was wrong there. To the owner's eye 4 clearly beats 1, and 4 to 32 are about equal.
- Give images as clickable links, for example `[name.png](file:///full/path/name.png)`: Ctrl+click opens them from the owner's terminal.
- When you point at a place in an image, do not describe it in prose only: give a copy with red circles around the spots, and look at that copy yourself to check the circles sit where you mean. To point at a line or ridge, draw a line along it, not a circle: "Lines are always best for you to draw instead of circles" (2026-12-04). Pick a color that stands out there (black with a white edge on red).
- If a test shows images that are not the best we have produced (older, or without a known fix), say so first, up front, next to the link, with what flaws to expect (the owner, 2026-12-04).
- The owner's favorite and the standard comparison is `tools/pair_test.py` (2026-12-04): two whole images flipped in place, the question which looks better first (traced lines make images impossible to compare), then tracing, then Save. Tracing is optional since later that day: the owner doubts it is worth their time now that Claude can tell the blobs and tendrils as well as they can. Take the choice (said in chat is enough), find the flaws yourself, and ask for traces only where you cannot see what they mean.
- Load a test page in a browser before giving it to the owner (2026-12-04: a page showed no image at all): `flatpak run --filesystem=<dir> org.chromium.Chromium --headless=new --user-data-dir=<dir>/profile --window-size=1500,1500 --virtual-time-budget=20000 --screenshot=<dir>/shot.png file://<page>`, then look at the screenshot.
- Make the comparison blind: label the images with letters only, no scores or method names, and record the score's predicted ranking in RESEARCH.md and push it before showing them. Do not tell the owner the prediction before they answer. Their answer then also tests the score.
- Also record your own ranking by eye with the prediction, made before the owner answers (look at a downscaled copy, see below). Afterwards show a table with the score's order, yours and theirs.
- Call it a tie if they cannot tell the images apart, and record the answer next to the prediction.

## Invariants of the sorters

- True unbiased stochastic sorting: no tiling or sectioning in the real algorithms.
- Relaxed on 2026-12-05 for layout steering: the owner only wanted global swaps to avoid bias and in the belief that they give the most sorted images. Now that bias is wanted (clumped colors, no edges or snakes), local swaps or other biased moves are allowed where they help. Compare against global swapping rather than assuming either is better.
- After changing the CUDA sorter or the grain pass, check with `build/judge --reference input.npy output.npy` that the output still holds the input's pixels: CI never runs CUDA code. Run it with every option whose code path the change touches (for example `--cuda-passes 3`, mirrored borders, annealing).
- CUDA pairs come from a 4-round Feistel permutation with cycle walking, so consecutive elements form disjoint pairs and no locks are needed (it is not Philox).
- Neighbor totals are stale uint32 sums recomputed after each step. The sorter exits with a message if the radius overflows 32-bit totals.
- The CPU switches between majority and minority mode automatically from the measured energy drop per second.
- The judge score is the mean squared Oklab difference (lightness running from 0 to 100) between each pixel and the exact average of its square neighborhood, shared with the demo through `src/score.{h,cpp}`.

## Machine constraints

- About 15 GB of RAM. Run big jobs serially. Since 2026-12-03 `earlyoom` kills a large process when memory and zram swap run low (before that the whole desktop session died). If a run dies, check `journalctl -u earlyoom`, and never hide a sorter's exit status behind a pipe: a killed run leaves its last periodic save, which looks like a result.
- `gnome-session-inhibit <command>` exits 0 even when the command is killed (seen when `earlyoom` stopped a script, 2026-12-04): check that the expected output is all there.
- Put task directories under `~/agent-workspaces/`, scratch files in the session scratchpad.

## Goal of the color patches

The owner (2026-12-05): every color should end up as one clumped patch, with smooth gradients everywhere, and the balance between those is left to the agent. A "snake" (a thin patch winding across the image, connected yet not clumped) is a flaw. `tools/grouping.py` counts stray patches but does not see snakes, so look for them by eye.
