# bench/pinned/: another project's kit on a stand-in pod, by pinned URL and sha256 (Lamplight 0358)

For kits that live outside Lamplight (Bob's card-size tests, handoffs #89). The request stays small; the pod downloads
the package itself and runs it only if its sha256 matches.

Push a commit on a Lamplight work branch with:

```
Standin: go
Standin-Runs: kit:pinned
Standin-Rows: pin|https://example.org/bob-cards-v1.tar.gz|<sha256 of that file>|run.sh
Standin-Cap: 1.5
```

- The package: `.tar.gz`, `.tgz`, `.zip` (its entry script at the top, or inside one top folder) or a single `.sh`.
  Entry script default `run.sh` (4th field, optional). At most 64 MiB. https only, readable without a key or token.
- The pod builds nothing for you: the package builds the tested Lamplight commit (`LAMPLIGHT_REF`, `REPO`) or takes a
  release tarball itself.
- Environment for the package: `OUT` (write `summary.txt`, first line PASS/CHECK, and optionally `summary.json`; each
  line added to `$OUT/STATUS` is pushed live to `standin-results`), `LAMPLIGHT_REF`, `REPO`, `CAP_MIN`,
  `STANDIN_FREE_MIB`, `PIN_ROWS` (the other `Standin-Rows` entries), `PIN_SHA256`.
- Refusals (no pin row, not https, bad hash, download failed, no entry) end the run with `CHECK - pinned kit not run: ...`.
- Money: the stand-in's caps (default $1.50, `Standin-Cap` or `Standin-Card` `@<USD>` raises up to the standing $4 approval).
  With your own cap and `Standin-Card`, a pod lives cap / (the card's real price + $0.015 disk) hours (0453); a CPU pod,
  or a card whose price can't be read, lives cap / $1.50 hours.
  Your cards go in your order, each on secure then community, before the next card (0455).
  With your own cap you get one pod per card group: a pod that fails is not replaced (0456), so your caps are the whole spend.
- Test: `lamplight/tests/pinned-kit.sh`.
