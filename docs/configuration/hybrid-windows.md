# Qwen4 NVFP4 Hybrid on Windows

Run `run-qwen4-basalt.bat` from the checkout. The launcher reads
`basalt-qwen4-nvfp4-hybrid.json` and serves at
`http://127.0.0.1:8080/v1`. To use another port, pass `--port 18080`.
Press Ctrl+C in the server console to stop the engine.

The launcher uses `build\tuned\bin\basalt.exe`, the image sidecar beside
it, and `python` from `PATH`. The config loads the pack from the checkout's
`models` directory. To use another interpreter or config, set `PYTHON` or
`CONFIG` in `run-qwen4-basalt.local.bat` beside the launcher (gitignored).
If CMake places the
executables in the checkout's `bin` directory, copy them into
`build\tuned\bin` after building. The launcher passes the checkout's
Qwen4 expert profile to the relocated engine. Install the server dependencies into
the interpreter or into `build\qwen4-python`. Engine logs and model
metadata go under `build\qwen4-runtime`.

The Hybrid profile opts into prompt prewarm and reserves up to 8 GiB
of host RAM for parked conversations. Workspace and reasoning lookup
remain selectable per launch. The reasoning benchmark selected zero
shadow proposals, so it did not establish a gain from shadow lookup.

## Optional server arguments

- `--workspace-suffix-dir PATH --workspace-suffix-mb 32` indexes text
  and code using the model tokenizer. The capacity is in MiB of host
  index storage. Point the flag at the workspace whose text will recur
  in greedy replies. Hidden directories, build outputs, dependency
  trees, symlinks, and files over 1 MiB are skipped.
- `--think-shadow-suffix` lets a greedy answer reuse text from its
  own committed reasoning. Both suffix sources use the existing exact
  verifier and require prompt lookup (`--suffix-draft` above zero).
- `--think-temp 0.90 --answer-temp 0.60` sets the two temperatures for
  sampled requests. Send a positive temperature to use them.
- `--prompt-prewarm` enables text prefill jobs with a single serving
  slot and `--prompt-cache` above zero. The existing host conversation
  cache, sized by `--conversation-cache-mib N`, retains distinct
  candidate continuations.

Send the expected follow-up chat request to `POST /v1/basalt/prewarm`
or `POST /v1/strata/prewarm`. Use the same `messages`, tools, and
template settings as the follow-up. Send up to four candidates as
`{"branches":[{"messages":[...]}]}`. Each candidate must contain text.

The endpoint returns `202` with a `queued` job when it reserves the
idle engine, or `200` with `skipped_busy` if the engine is unavailable. POST
`{"job_id":"..."}` to either alias to read the current status, the number
of cached tokens, and the warm latency in milliseconds. Completed
candidates report `warmed`. Interrupted candidates release the engine at
the next prefill boundary. An entry remains subject to the normal
conversation cache budget and eviction.
