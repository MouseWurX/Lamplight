# ci/: scripts the GitHub workflows run

- **In:** the repo at a commit; `../BASE`, `../VERSION`.
- **Out:** builds, release files (by hand only, with the owner's go), the weekly newer-llama.cpp and engine-watch reports, guard results.
- **Read by:** `.github/workflows/lamplight.yml` (build-ui, linux-build, prepare, publish, check-signed, lamplight-vulkan.json, brainengine-json),
  `lamplight-newer.yml` (try-newer-ci, watch-engines, watch.json), `lamplight-guards.yml` (check-no-data-out, check-paths),
  `lamplight-phones.yml` (android-build, ios-build).
- **Rules:** a file here is named by a workflow; renaming one means changing the workflow in the same commit.
  Checks here are greps or builds only; nothing here rents a card or spends money.
- **Every engine folder** (download or a desktop build) carries `bob-brainengine.json` beside llama-server, written by
  `brainengine-json.sh` (0337). Without it Bob reads build 0 and refuses Qwen 4 (handoffs #69).
