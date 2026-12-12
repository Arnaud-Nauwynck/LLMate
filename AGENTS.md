# AGENTS.md — guide for coding agents working on LLMate

LLMate is a Spring Boot gateway ("the LiteLLM for the JVM"): one REST API (`/api/v1/*`) in front of many LLM
providers, with routing, fallbacks, retries, cooldowns, limits, cost tracking, caching and budgets. Read this file
before changing anything; then read the code it points to rather than trusting it blindly.

## 1. The overall goal: parity with LiteLLM

LLMate's long-term goal is **behavioural parity with LiteLLM** (the Python gateway and SDK by BerriAI), reimplemented
in Java/Spring. Parity means: for the same configuration and the same request, LLMate routes, retries, falls back,
limits, prices and caches the way LiteLLM does, as far as the feature is wanted. It does not mean a line-by-line port.

**LiteLLM source of truth** (a sibling checkout, not part of this repo):

- Python package: `../../BerriAI/litellm/litellm/**` on the maintainer's
  machine (from this repo: `../../BerriAI/litellm/litellm/**`). Pinned checkout used so far: commit `5602af46`.
- Routing: `router.py`, `router_utils/`, `router_strategy/` (`base_routing_strategy.py`, `adaptive_router/`,
  `auto_router/`), `router_config.py`, `router_core.py`, `router_attempt.py`, `decisions/`.
- Rust core: `litellm/rust/crates/` — `router-core` (`resolve.rs`, `access.rs`, `ptu.rs`, `precall/*`,
  `pre_call_checks/*`), `router-types` (`router_settings.rs` = every `router_settings` key, `litellm_params.rs` = every
  deployment key), `circuit-breaker`, `token-counter-*`, `model-catalog*`.
- Cost: `cost/`, `cost_calculator.py`, `cost/transcription/*`. Caching: `caching/`, `cache-*` crates.
  Budgets: `budget_manager.py`, `budget-scopes`. Model prices: `../../BerriAI/litellm/model_prices_and_context_window.json`.
- The LiteLLM repo's own `AGENTS.md` describes its conventions; its tests (`tests/`) are the reference for expected
  behaviour when porting a case.

**Parity is measured feature by feature**, not by "all of LiteLLM". Three kinds of thing are deliberately excluded:

- Items listed as out of scope in the parity plan (section 19 of the TODO, e.g. the proxy's own UI, most enterprise
  features, and most provider-specific pass-through surfaces).
- Caller identity and access control: LLMate has **no auth by decision** (D3). Access groups, access windows and PTU
  shares from LiteLLM are not implemented.
- Hot reload of the model list (`add/upsert/delete_deployment`, `set_model_list`, runtime config broadcast). Not a
  parity goal (maintainer decision, 2026-12-09). Do not design or build it.

When LiteLLM and a convenient Java design disagree, follow LiteLLM's observable behaviour (config keys, error shapes,
ordering of checks, what counts toward a limit) and record any deliberate difference.

## 2. Where the plan lives (`_arnaud/`)

`_arnaud/` is the maintainer's working folder. It is **ignored by git** (global gitignore), so a fresh clone will not
have it. If it is missing, the plan is lost to you: ask rather than invent one.

- `_arnaud/TODO-parity-LiteLLM.md` — **the backlog**. It lists only what remains: a status matrix (section 0), then
  one section per feature area with lettered slices (a, b, c…), each with an effort (S/M/L) and a priority (P1–P3).
  Section D records decisions the maintainer already made (D1 name resolution, D2 transcription endpoint, D3 no auth,
  and others); respect them unless the user reopens one.
- `_arnaud/DONE-parity-LiteLLM.md` — round-by-round log of finished parity work (what was done, which test covers it).
  Finished items are moved here from the TODO; they are not kept in the TODO.
- `_arnaud/DONE-router-parity-LiteLLM.md`, `_arnaud/TODO-router-parity-LiteLLM.md` — the earlier, narrower routing plan.
- `_arnaud/SUMMARY.md` — 1–3 lines per class and per package. `_arnaud/ARCHITECTURE.md` — mermaid diagrams of the layers.
- `docs/working-procedure.md` — request flow and architecture, versioned with the code.

Workflow for picking up parity work:

1. Read the matrix in the TODO and pick the next item by priority, then effort (small first when priorities tie).
   Do not skip large items: split them into slices and do the slices in letter order.
2. Re-read the corresponding LiteLLM source before designing. Compare the behaviour with LLMate's code (grep the
   classes and properties named in the item).
3. Implement the slice with a test that proves the behaviour, and run the test.
4. Move the finished item (or slice) from the TODO to the DONE log, and update the matrix row.
5. Commit with a short message. Follow the user's commit-message instructions; do not write "TODO/DONE" wording.

Decisions are the user's. Stop and ask for: API shape, a trade-off with product impact, scope changes, or anything
recorded as a pending decision (for example the `default-provider` / `strict-resolution` change in D1). Take sensible
defaults for everything else and say what you chose.

## 3. Code map

Base package `com.llmate`, under `src/main/java/com/llmate/`:

| Package | Role |
|---|---|
| `controller` | `LlmController`, the only REST controller (`/api/v1`): chat, stream, embed, images, audio, moderation, RAG, memory, providers, models, health, route dry-run. |
| `dto` / `model` | Wire DTOs (`ChatRequestDto` …) and the internal model (`LlmChatRequest`, `LlmChatResponse`, `LlmUsage`, `LlmCapability`, …). Controllers map DTO ↔ model. |
| `gateway` | `LlmGateway`: the orchestrator. Filters, routing, admission, retries and fallbacks, cost, budgets, streaming. Large; being split (TODO 18.2). |
| `routing` | `LlmRouter` (name resolution), `DeploymentRegistry` (deployments per group, pick, pins, tiers), `DeploymentStats` (in-flight, rpm/tpm/itpm/otpm, rpd/tpd, latency), `Cooldowns`, `RetryPolicy`, `FallbackChains`, `ContextWindowCheck`, `ModelCatalog` (LiteLLM-derived data), `CostCalculator`, `Budgets`, `AdmissionQueue`, `ComplexityRouter`, `RoutingMetrics`, `RoutingDecision`. |
| `provider` | `LlmProviderAdapter` SPI, `ProviderRegistry`; Spring AI adapters for OpenAI, Anthropic, Ollama, Mistral, Google GenAI; `openaicompat/` adapters (`GenericOpenAiCompatibleAdapter` and friends, Azure via `AzureEntraTokenSource`). |
| `store` | Shared-state SPI `SharedStore` (in-memory, Redis via Jedis, JDBC), `GuardedStore` (failure → `SharedStoreException`), `TieredCache` (local cache plus queued increments). Used for fleet-wide limits and pins. |
| `cache` | Exact-match response cache for chat, embeddings, images, speech, moderation. |
| `config` | `LlmateProperties` (`@ConfigurationProperties("llmate")`): model list, routing, limits, costs, budgets, store. `application.properties.example` documents the keys. |
| `advice` / `exception` | `GlobalExceptionHandler` maps `LlmException` variants to HTTP status (401, 429 with `Retry-After`, 502, 400 …). |
| `filter`, `memory`, `rag`, `tool`, `mcp` | Request filters, chat memory, RAG, tool calling, MCP client. |

Resolution order for a `model` name (what `LlmRouter` does today): group → alias → `provider/model` shorthand →
explicit provider + model → `routing.fallbacks` `"*"` chain → built-in default. LiteLLM instead resolves through
deployments, wildcards and an opt-in default deployment; see decision D1 in the TODO before touching this.

Key invariants:

- Limits and counters are **per deployment**, in process, and fleet-wide when a `SharedStore` is configured
  (keys like `global_router:{id}:{model}:{rpm|tpm|itpm|otpm}:{HH-MM}` and `…:{rpd|tpd}:{YYYY-MM-DD}`).
- Admission is atomic per attempt: `DeploymentStats.tryBegin` takes the reservation and token claims together and
  refunds them on failure. Do not bypass it with direct counter writes.
- Cost is recorded on completion, including streams. A stream's cost is settled when it finishes, not when the
  routing summary is sent.
- A context-window refusal is a group-wide error when no deployment of the group fits the prompt.
- The model list and the deployment registry are built once at startup. A change to `model-list` needs a restart;
  there is no runtime reload by design.
- Model data comes from `src/main/resources/llmate/model-catalog.json`, generated by
  `tools/gen-model-catalog.py <litellm json> <output json>` from LiteLLM's price file. Regenerate it with the script;
  never hand-edit it. Check the diff is limited to the fields you meant to change.

## 4. Build, run, test

- Java 25, Maven, Spring Boot 4.2 (`pom.xml`). Use the offline flag when dependencies are cached: `mvn -o -q compile`.
- Full suite: `mvn -o -q test` (about 500 tests). One class: `mvn -o -q test -Dtest=ClassName -Dsurefire.failIfNoSpecifiedTests=false`.
  Results are in `target/surefire-reports/`.
- Tests are JUnit 5 + AssertJ. Wire-level tests use `com.sun.net.httpserver.HttpServer` as a fake provider. Routing
  tests use `RouterTestSupport` and fake adapters (`FakeFactory`, `FakeAdapter`).
- The Redis test (`JedisSharedStore`) is skipped unless `LLMATE_TEST_REDIS` points at a Redis instance.
- Docker: `Dockerfile` and `docker-compose.yml`. `deploy/` holds deployment files.
- Keep a test with each behaviour change. Parity behaviour is best pinned with a test that mirrors a LiteLLM test case.

## 5. Conventions

- Keep the adapter SPI thin: provider quirks go in the adapter, routing and policy go in `routing` / `gateway`.
- Configuration keys are kebab-case in YAML/properties and map to camelCase getters on `LlmateProperties`. Every new key
  gets a Javadoc comment saying what it does and the LiteLLM key it mirrors, if any.
- Metrics: new counters and gauges go through `RoutingMetrics` with the `llmate.router.*` prefix.
- Do not commit secrets. `application.properties` and `.env` files stay local; use the `.example` file.
- Git: work on the feature branch, never commit to `main` directly.

## 6. Known gaps

The open items are in `_arnaud/TODO-parity-LiteLLM.md`. The largest ones at the time of writing: the strategy interface with request-aware filters (2.8), a per-request HTTP
timeout (5.3), the semantic and blob caches (9.3, 9.4), the dynamic queue on 429/529 (10.2), the content-aware routers (11.x), ported LiteLLM test tables (14), and the split of `LlmGateway` / `DeploymentRegistry` (18.2). Check the file before
assuming an item is still open or still designed the way it is written there.

<!-- BEGIN BEADS INTEGRATION v:1 profile:minimal hash:6ffdf896 -->
## Beads Issue Tracker

This project uses **bd (beads)** for issue tracking. Run `bd prime` to see full workflow context and commands.

### Quick Reference

```bash
bd ready              # Find available work
bd show <id>          # View issue details
bd update <id> --claim  # Claim work
bd close <id>         # Complete work
```

### Rules

- Use `bd` for ALL task tracking — do NOT use TodoWrite, TaskCreate, or markdown TODO lists
- Run `bd prime` for detailed command reference and session close protocol
- Use `bd remember` for durable project facts — not per-tool memory files, which fragment across accounts; keep per-operator preferences in your harness's own memory

**Architecture in one line:** issues live in a local Dolt DB; sync uses `refs/dolt/data` on your git remote; `.beads/issues.jsonl` is a passive export. See https://github.com/gastownhall/beads/blob/main/docs/core-concepts/sync-concepts.md for details and anti-patterns.

## Agent Context Profiles

The managed Beads block is task-tracking guidance, not permission to override repository, user, or orchestrator instructions.

- **Conservative (default)**: Use `bd` for task tracking. Do not run git commits, git pushes, or Dolt remote sync unless explicitly asked. At handoff, report changed files, validation, and suggested next commands.
- **Minimal**: Keep tool instruction files as pointers to `bd prime`; use the same conservative git policy unless active instructions say otherwise.
- **Team-maintainer**: Only when the repository explicitly opts in, agents may close beads, run quality gates, commit, and push as part of session close. A current "do not commit" or "do not push" instruction still wins.

## Session Completion

This protocol applies when ending a Beads implementation workflow. It is subordinate to explicit user, repository, and orchestrator instructions.

1. **File issues for remaining work** - Create beads for anything that needs follow-up
2. **Run quality gates** (if code changed) - Tests, linters, builds
3. **Update issue status** - Close finished work, update in-progress items
4. **Handle git/sync by active profile**:
   ```bash
   # Conservative/minimal/default: report status and proposed commands; wait for approval.
   git status

   # Team-maintainer opt-in only, unless current instructions forbid it:
   git pull --rebase
   bd dolt push
   git push
   git status
   ```
5. **Hand off** - Summarize changes, validation, issue status, and any blocked sync/commit/push step

**Critical rules:**
- Explicit user or orchestrator instructions override this Beads block.
- Do not commit or push without clear authority from the active profile or the current user request.
- If a required sync or push is blocked, stop and report the exact command and error.
<!-- END BEADS INTEGRATION -->

<!-- BEGIN BEADS CODEX SETUP: generated by bd setup codex -->
## Beads Issue Tracker

Use Beads (`bd`) for durable task tracking in repositories that include it. Use the `beads` skill at `.agents/skills/beads/SKILL.md` (project install) or `~/.agents/skills/beads/SKILL.md` (global install) for Beads workflow guidance, then use the `bd` CLI for issue operations.

### Quick Reference

```bash
bd ready                # Find available work
bd show <id>            # View issue details
bd update <id> --claim  # Claim work
bd close <id>           # Complete work
bd prime                # Refresh Beads context
```

### Rules

- Use `bd` for all task tracking; do not create markdown TODO lists.
- Run `bd prime` when Beads context is missing or stale. Codex 0.129.0+ can load Beads context automatically through native hooks; use `/hooks` to inspect or toggle them.
- Keep durable project facts in Beads via `bd remember` rather than in per-tool memory files, which fragment across accounts; per-operator preferences belong in your harness's own memory.

**Architecture in one line:** issues live in a local Dolt DB; sync uses `refs/dolt/data` on your git remote; `.beads/issues.jsonl` is a passive export. See https://github.com/gastownhall/beads/blob/main/docs/core-concepts/sync-concepts.md for details and anti-patterns.
<!-- END BEADS CODEX SETUP -->
