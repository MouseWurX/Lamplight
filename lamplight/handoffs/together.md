# Handoff: shared test runner (0645)

- **Asked by Squeak, Dec 28:** share PC tests with the other projects, test 2 or 3 changes at once where they don't interfere, and
  on a spoiled run split it, try the likeliest cause first, take it out, put the rest back into one test.
- **Stands:** `bench/together/` with its test. Not run on a card yet.
- **Next:** first real job on the desktop: Mistral 5 Nano with 0606, 0618 and 0623 in one mix (`nano-example.json`), in place of the
  separate jobs nmem2 and nmtp1 (the Nano thread agreed Dec 28; handed to the desktop's queue thread). It carries two
  `tiebreaks` that run only if MTP changes words. Then ask the other projects for riders.
- **Code map:** ENGINE-MAP.md "0645-together", PATCHES.md 0645.
