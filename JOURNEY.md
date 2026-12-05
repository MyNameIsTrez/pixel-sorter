# The journey

A light retelling. The measurements and dead ends are in [RESEARCH.md](RESEARCH.md).

## Slow beginnings

The repo started in May 2023 as a few Python and OpenCL experiments. In late November 2023 it moved to C++, since its author preferred optimizing C++ code, and it was picked up on and off until early 2025. The itch behind it was a 16x16 palette from Cortex Command whose sorting its community disliked: it had runs of colors, but looked very noisy.

Then, in December 2026, came a few days with about 550 commits.

## Faster, then slower to be better

First the sorters got fast: profiling the GPU, shaving bytes off memory reads, threading the camera demo. Simulated annealing, which accepts some bad swaps on purpose, ended up sorting better than the greedy sorter, which only accepts swaps that help.

At some point speed stopped being the problem. Runs converged quickly; they just converged to something that could look better. The question changed from "how fast can the score drop?" to "is the score even measuring the right thing?"

## Teaching a computer what looks good

It turns out a number and a pair of eyes disagree a lot. We tried other color spaces, blurred scores, patch counts and published perceptual measures. In their place came blind tests: two images labeled A and B, a prediction written down before the answer, and then the verdict. The predictions were wrong often enough to stay humble.

There was also a click game for finding which lines can be seen, painted-over flaws drawn with a mouse, and a chess-like grid of letters for discussing moves ("J10 to K10").

Some things learned that way:

- Hard lines are far worse than harsh gradients.
- Spreading black around as fine dither looked much worse than leaving it in solid patches.
- Black must never sit in the middle. No score noticed this. A person did, instantly.
- Leaving out awkward colors would make a smoother image, but that is cheating.

## The background

What mattered most turned out to be the starting layout, since the sorter hardly moves large areas afterwards. So layouts got their own tools: climbing, combining the good half of one with the good half of another, rotating a spike, and finally pushing the whole picture rightwards to get rid of some blue. A short grain pass cleans up the speckle.

Overnight searches then found layouts with better numbers. None of them looked better. The current background has its blue, magenta and yellow in several patches, against the goal we had set ourselves, and is prettier anyway.

That is the picture at the top of the [README](README.md): 4,096,000 different colors, each used exactly once.
