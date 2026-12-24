# DFlash2 with the brain split over two cards

Does guess-ahead work, and pay, when `--split-mode tensor` spreads the brain over two cards? Patches 0482 to 0484, and 0486:
GUPPI's own plan for the split (rows `tg`, `tp`, and `sg` on one card), shown with what each card then holds.

Start it with a pushed commit whose message has:

    Standin: go
    Standin-Runs: kit:dflash-split
    Standin-Card: a5000x2|3090x2|a40x2|a6000x2|4090x2|5090x2|l4x2@3

`@3` is the most the pod may cost in USD. Any pair with 24 GB or more per card answers the question (the one-card rows need that much);
the first free one is taken, so compare speeds inside one run only. The rows are listed at the top of `pod-bench.sh`. Rows of one group share the
split, so the guesser rows are compared with the row without a guesser. `s1` against `s0` shows how much words move on
one card, where checking several guesses in one pass already rounds differently from writing one word at a time. The long
prompt is read twice: on Vulkan the first big read of a fresh server also waits for the driver to make the card's programs.
