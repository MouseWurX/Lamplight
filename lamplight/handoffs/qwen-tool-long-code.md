# Handoff: Qwen 4 tool calls with long code (Lamplight 0296), branch claude/project-thread-dlunaq

Goal (Models project's ask A3, Dec 7): Qwen 4 tool calls must carry long multi-line code intact (LaTeX
backslashes, quotes, Lean's Unicode maths, ~4,000-character arguments) in the JSON and `<function=...>` forms.
Report or fix any break in the engine.

## Where it stands (update as work moves)
- Dec 7: tests written and passing on cloud CPU. Long code was already carried whole in every form tested.
  Two breaks found and fixed (on by default, each with a key to turn it off):
  1. Code holding a line `</parameter>` was cut there (`LLAMA_TOOL_ARG_LOOKAHEAD`).
  2. A call off the format (Qwen 3's JSON form, a missing newline) or text after the calls vanished from the
     final reply without a word (`LLAMA_TOOL_KEEP_TAIL`).
- Not changed, by choice: a call cut by the token limit keeps its unfinished JSON arguments with finish reason
  `length` (same as OpenAI). Callers should not run a call from a reply that ended on `length`.

## What's left
1. Merge once checks pass.
2. When a real Qwen 4 file is out: one llama-server run with Models' `run_code` tool and a long Lean/LaTeX task,
   checking the arguments byte for byte (unproven in our lab, as we have yet to test). A cloud CPU run of a small
   Qwen 4 quant is enough; no card needed.

## Results
- `tests/test-chat.cpp`, `test_qwen4_long_code_tool_calls`. Run: `cmake --build build --target test-chat` then
  `./build/bin/test-chat` from the repo root (about 5 s). With either key at 0, its own case fails.

## Code-map locations
- `lamplight/ENGINE-MAP.md` section 0296-qwen-tool-long-code; `lamplight/PATCHES.md` 0296 entry;
  `lamplight/llama-cpp-map.md` "How a reply flows through it", step 4.
- Code: `common/parsers/qwen3-coder.cpp` (tool branch: `arg_string`, the final `return` with `tail`).
  Mapper that turns tags into JSON: `common/chat-peg-parser.cpp` `common_chat_peg_mapper::map`.
  Stream diffs: `common/chat.cpp` `common_chat_msg_diff::compute_diffs`; server feed: `tools/server/server-task.cpp`
  `task_result_state::update_chat_msg`.

## Links
- Ask A3: MouseWurX/Lightsmith `docs/handoffs/between-projects.md`.
- Models' tool contract: Bob `app/model-lab/science/tools.json` (run_code: language, code, optional tests).
- Upstream parser this builds on: llama.cpp #33626 (0281), Qwen 4 template `models/templates/Qwen4-35B-A3B.jinja`.
