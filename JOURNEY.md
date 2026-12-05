# The journey

A light retelling. The measurements and dead ends are in [RESEARCH.md](RESEARCH.md).

## Slow beginnings

I started this repo in May 2023 with a few Python and OpenCL experiments. In late November 2023 I moved to C++, since I preferred optimizing C++ code, and I kept picking the project up on and off until early 2025. The itch behind it was a 16x16 palette from Cortex Command whose sorting the community disliked: it had runs of colors, but looked very noisy.

Then, in December 2026, came a few days with about 550 commits, working together with Claude.

## Faster, then slower to be better

First the sorters got fast: profiling the GPU, shaving bytes off memory reads, threading the camera demo. Simulated annealing, which accepts some bad swaps on purpose, ended up sorting better than the greedy sorter, which only accepts swaps that help.

At some point speed stopped being the problem. Runs converged quickly; they just converged to something that could look better. The question changed from "how fast can the score drop?" to "is the score even measuring the right thing?"

## Teaching a computer what looks good

It turns out a number and a pair of eyes disagree a lot. We tried other color spaces, blurred scores, patch counts and published perceptual measures, but none of them could be trusted on its own, so we let my eyes decide, using a page that Claude generated with [`tools/pair_test.py`](tools/pair_test.py) and that flips in place between two whole images labeled A and B. I picked the one that looked better, and then I could draw with my mouse over the lines and flaws that bothered me. Before each test Claude wrote down a prediction, from a score and from its own eye. The predictions were wrong often enough to keep us humble. For talking about where colors should go, we also used a grid of letters as if it were chess ("J10 to K10").

Some things we learned that way:

- Hard lines are far worse than harsh gradients.
- Spreading black around as fine dither looked much worse to me than leaving it in solid patches.
- Black must never sit in the middle. No score noticed this. I did, instantly.
- Leaving out awkward colors would make a smoother image, but then it would no longer be sorting the pixels of the input.

## The wallpaper

What mattered most turned out to be the starting layout. It steers where the colors end up, even though the sorter still reshapes it considerably. So layouts got their own tools: climbing, combining the good half of one with the good half of another, rotating a spike, and finally warping the map like a flowing liquid, held still at the left edge and pushed hardest on the right, which stretched the top left and swept a patch of blue out of the top right corner. A short grain pass cleans up the speckle.

Overnight searches then found layouts with better numbers. None of them looked better to me. I had wanted each color in a single patch, but my current background has its blue, magenta and yellow in several, and it still looks prettier to me than every layout those searches produced, so that goal mattered less than I had thought.

That is the picture at the top of the [README](README.md): 4,096,000 different colors, each used exactly once.
