# SWE-Atlas QA

[SWE-Atlas](https://github.com/scaleapi/SWE-Atlas) (Scale AI) has three
tracks — Codebase QA, Test-Writing, and Refactoring — with different task and
grading shapes. ARIES implements only the QA track (`data/qa`, "Codebase
Q&A"); Test-Writing and Refactoring are out of scope.

`profiles/openclaw-sweatlasqa-smoke1-deepseek.json` runs the checked-in
SWE-Atlas QA profile against one real task
(`task-6905333b74f22949d97ba998`, a codebase-onboarding question about
Automattic's `wp-calypso`), with DeepSeek as both the harness model and the
judge. `profiles/openclaw-sweatlasqa-smoke1-sglang.json` runs the same task
against an external SGLang-served harness model instead
(`configs/sglang/qwen3-8b-local.yaml`), while keeping DeepSeek as the judge —
the runtime backend that serves the agent and the model that grades its
answer are independent choices; nothing requires them to match.
`profiles/openclaw-sweatlasqa-subset20-deepseek.json` runs a fixed 20-task
subset of `data/qa` with DeepSeek as both the harness model and the judge, at
`execution.concurrency: 3`.

### Task shape

Each task is a directory under the pinned checkout containing `task.toml`
(same `schema_version = "1.1"` shape as Terminal-Bench 2's task files — a
pre-built `docker_image`, resource limits, agent/verifier timeouts),
`instruction.md` (the codebase question, passed to the agent verbatim
unless the profile sets [`instruction_append`](#harness-prompt-append)), and a
private `tests/` directory (`rubrics.json`, `system_prompt.txt`,
`user_prompt_template.txt`, optional `prompt.txt`) that ARIES reads directly
from the host checkout — none of it is ever uploaded into the sandbox.

### Harness prompt append

`benchmark.instruction_append` is optional. When set, ARIES appends its text to
every task's `instruction.md`, after a blank line, in the prompt that only the
harness receives:

```json
"benchmark": {
  "type": "sweatlasqa",
  "instruction_append": "A semantic code search tool, coderag__search_code, ..."
}
```

The judge reads its question from the private `tests/` files, so grading is
unchanged. ARIES trims the text and rejects it if it is blank or contains
control characters other than newline and tab. Other benchmark types reject
the field.

Setting it changes the experimental method, so compare against a profile
without it. The appended prompt is recorded verbatim in the harness session
telemetry. [SWE-Atlas QA with a CodeRAG tool](swe-atlas-qa-coderag.md) uses it
to require the retrieval tool.

QA tasks start in `/app`, where the upstream images contain the repository.
This follows the pinned [QA agent configuration](https://github.com/scaleapi/SWE-Atlas/blob/6de82c3603fb9e254170b440d7560441eb257176/run_config/qa/mswea_qa_config.yaml)
and the [dataset's execution instructions](https://huggingface.co/datasets/ScaleAI/SWE-Atlas-QnA/blob/main/README.md).
The adapter sets this directory explicitly. A Dockerfile containing only `FROM`
inherits its base image's working directory; it does not establish `/` as the
benchmark's intended starting directory.

The agent is expected to write its final answer, wrapped in
`<<FINAL_ANSWER>>` tags, to `/logs/agent/answer.txt` inside the sandbox —
`instruction.md` itself instructs this, so ARIES does not need to augment the
prompt the way Deep Research Bench does for its report path. `PrepareSandbox`
confirms this path starts absent before the harness gets bridge access, and
`Evaluate` downloads it once, after both isolation gates — the only sandbox
material grading ever touches.

### Grading

Grading uses a host-side LLM judge against each task's private rubric.
`evaluation.reward` is `1` only when at least one “must have” rubric is scored and every scored
“must have” rubric passes;
`evaluation.score` is the mean of all scored rubrics, in `[0, 1]`. Inspect
`evaluation_results.json` and any `judge_errors.log`: unscored rubrics are
excluded from aggregation. The [implementation notes](../implementation/benchmarks.md#swe-atlas-qa)
explain extraction, normalization, retry behavior, and private inputs.

A `benchmark.judge` block is **required** (unlike Deep Research Bench, where
it is optional and falls back to the profile's own model) — judge-graded
rubric scoring is this benchmark's entire output, so there is no sensible
default judge.

```json
"benchmark": {
  "type": "sweatlasqa",
  "root": ".cache/swe-atlas-qa",
  "tasks": ["task-6905333b74f22949d97ba998"],
  "judge": {
    "provider": "deepseek",
    "base_url": "https://api.deepseek.com",
    "api_key_env": "DEEPSEEK_API_KEY",
    "id": "deepseek-flash"
  }
}
```

Grading can be turned off entirely with `judge.enabled: false`, mirroring
Deep Research Bench's judge-disable switch: no judge LLM call happens for
any task. For a downloaded, nonempty answer,
`evaluation.status`/`evaluation.verifier_status` become `"not_enabled"` (distinct from a graded task that failed), and
`evaluation.score`/`evaluation.reward` are `0`. This is useful for
collecting agent answers without paying for any judge calls, e.g. to grade
them separately offline. Missing or empty answers still receive a failed
zero-score result before the disabled-judge check. `judge.enabled: false`
requires every other
`judge` field (including identity and generation settings) to be left
unset — they would otherwise name a judge that never gets used:

```json
"judge": {
  "enabled": false
}
```

task.toml's `[verifier.env]` block declares the keys `EVAL_API_KEY`,
`EVAL_BASE_URL`, and `EVAL_MODEL`, but their *values* in the dataset are
shell-style template placeholders (e.g. `"${OPENAI_API_KEY}"`), meant to be
expanded by Scale's own reference harness ("Harbor") from its own process
environment — they are not literal secrets. Since grading no longer execs
anything inside the sandbox, ARIES never reads or synthesizes a verifier
environment from this block at all; it's decoded and ignored.

Optional [judge generation settings](../configuration.md#judge-model-settings)
include `reasoning_effort`, `temperature`, and `max_tokens`.

`judge.id` must be a string format matching whatever `judge.base_url`
endpoint expects — the sample task's own default
(`anthropic/claude-opus-4-5-20251101`) is an OpenRouter-style composite
string, which is not portable to every endpoint. The checked-in profile
above uses DeepSeek's own API with a plain DeepSeek model ID, which is
internally consistent for that endpoint; picking a different `judge.base_url`
means picking a `judge.id` string that endpoint actually accepts.

### Setup

`configs/versions.json`'s `sweatlasqa` block pins the checkout; run
`./bin/aries setup profiles/openclaw-sweatlasqa-smoke1-deepseek.json` (or
`profiles/openclaw-sweatlasqa-smoke1-sglang.json`, or the equivalent setup
entry point) before the first run.

### Experiment: CodeRAG retrieval share

To measure how much of the agent's tool use is code retrieval when a code RAG
is available, see [SWE-Atlas QA with a CodeRAG tool](swe-atlas-qa-coderag.md).
It adds an offline-built, read-only retrieval backend per repository (a
claude-context index, or a Graphify code graph) through `harness.mcp_servers`,
without changing the benchmark or its grading.
