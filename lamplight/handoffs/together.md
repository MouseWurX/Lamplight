# Handoff: shared test runner (0645)

- **Asked by Squeak, Dec 28:** share PC tests with the other projects, test 2 or 3 changes at once where they don't interfere, and
  on a spoiled run split it, try the likeliest cause first, take it out, put the rest back into one test.
- **Stands:** proven on a card (Dec 29, RTX 5070 Ti, Mistral 5 Nano, 45 minutes, both backends). Three changes in one mix: MTP failed a
  question, was found as the cause after 3 or 4 extra runs, taken out, and the other two were measured with error bars of 1 to 5 points.
  What that run taught is in: words are compared within the engine's own placement, answers finished before a failure count, and
  a change that was taken out still gets its tiebreaks.
- **0646:** a job can bring its own questions, and a mix keeps 2 spare rows for its error bars. Not yet used on a card.
- **Next:** the growing chat with a loaded LoRA, 8 rows and a warm-up on each backend, planned and not queued. The projects agree in one shared list
  which PC tests can join a run.
- **Code map:** ENGINE-MAP.md "0645-together", PATCHES.md 0645 and 0646.
