# Test several changes in one set of runs

The old way tests one change per job: build, load, some rows with it, some without. Here every row has some changes on and
the rest off, mixed so that each change is on in half the rows. Every row then counts for every change, and it also shows
when two changes get in each other's way, which one-change jobs can't.

| Changes | Rows here | Rows one at a time, same precision |
|---|---|---|
| 2 | 8 | 12 |
| 3 | 8 (16 when all three touch the same thing) | 16 |
| 4 | 8 to 16 | 20 |
| 5 to 8 | 16 | 24 to 36 |

## Which changes may share a run

1. **Same build.** All of them sit in one commit, each behind its own key or flag. Merge the work branches first.
2. **Say what each one touches**: `card` (card memory: caches, chat size, reading step, guessers), `ram`, `drive`. Kernels
   and other pure computing touch nothing shared: `[]`.
3. **Sharing nothing: mix freely.** Speeds multiply, so each one's gain reads off on its own.
4. **Touching the same thing: they may still share a run**, but the pair is watched: its rows are laid out so that "helps
   only with the other one on" shows. Past case (npc fill1, Qwen 4 35B, writing): copying experts in the background cost
   1.6 to 1.8% without MTP and gained 2.1 to 2.4% with it. A job without MTP would have thrown it away.
5. **Never together:** two that set the same key, one that only works without the other (`not_with`), anything that must fill
   the card or RAM on purpose (a held-memory test), a crash hunt, and runs that need an empty file cache.
6. **Words.** `"same"` changes must not alter a word; `"may"` ones can. Rows are compared only where they should match,
   and a difference is traced to the change it follows.

A mix doesn't replace the last check: before a default changes, run it alone against the release.

## When a row is spoiled

A row that crashes, won't load or runs out of RAM doesn't end the job (Squeak's rule, Dec 28):

1. The same row runs once more. If it passes, it was a one-off (a game opened, say): it is noted and nobody is blamed.
2. Else a row with nothing on runs. If that fails too, the engine or the PC is at fault and the block stops.
3. The group is split and the likeliest cause is tried first. Likely means: its key is named at the end of the server log,
   its `clue` pattern matches there, it takes card memory or RAM and memory ran out, or it was on in the spoiled rows and
   never in a clean one. With no clear suspect, half of the group is tried each time, which takes fewer runs.
4. If each one runs alone, two or more fail only together: they are taken out one by one until the smallest failing group is left.
5. The cause is taken out, `fix/<block>-<change>.md` is written for its `owner`, the rest goes back into one mix, and the job
   carries on. Clean rows are kept. With six changes and no clue the search takes 5 or 6 short runs.

Changed words need no extra runs: the mix already shows which change they follow. A change can still name `tiebreaks`, rows
that run only when words differ and it may be the cause, to tell a fault from a harmless reason (another split between card
and RAM, say). Each has `what`, `on` (this change on or off, all others off) and `env`; `from` is a pattern looked up in the
log of a row with only this change on, and its first group replaces `$1` in `env`. The summary says which rows their words match.

## The spec

`nano-example.json` is a full one. `changes[]`: `id`, `what`, `touches`, `words`, and `on` and/or `off` with `env` and
`args` (off = the way it ships without the change). `backends`/`brains` in a change limit where it runs. `pairs` adds pairs to
watch. `owner` (the thread to
send a fix to) and `clue` (a pattern in its error text) are optional. `each` is how many rows each side gets at least (4). `lines` keeps matching server log lines per row.
`tasks` picks the questions in order: `code`, `explain`, `summary`, `long` (24K tokens; it and `explain` need `text`), or your own from
`questions`: `{ "big": { "ask": "Say what each file is for.", "text": "big.txt", "letters": 300000 } }` (0646; a read long enough to
make the chat memory grow, say, and the same question again after it). `show` (`name`, `find`) puts a value from the server log into the table of rows, beside each row's least free RAM; add `"changes_words": true` when that value changes words by itself (how many expert layers the engine
kept on the card), and rows are compared only where it is equal.

    node run.mjs plan spec.json                                      # the rows, nothing started
    node run.mjs run spec.json results cuda=<llama-server> vk=<llama-server>
    node run.mjs sums spec.json results                              # the summary again

Each block starts with a warm-up row that has everything on (the first row with MTP ran 25% slow in fill1 because its
files had not been read yet). A row far off the rest is run twice more and the middle counts. A stopped job carries on.

## Another project's questions

`riders`: `{ "id": "judge-1", "project": "Models", "brain": "nano", "backend": "cuda", "prompts": "judge-1.jsonl", "minutes": 20 }`.
Each line of the file is one `/v1/chat/completions` body plus an `id`. They are asked of the row that has nothing on, after
that row's own numbers are taken, so they save a model load and don't touch the speeds. Answers land in `riders/<id>.jsonl`.
They get the same engine and brain as the job, so this only fits questions that don't need another build or their own settings.
