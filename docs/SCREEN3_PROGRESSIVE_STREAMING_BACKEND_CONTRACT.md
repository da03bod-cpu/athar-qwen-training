# Screen 3 Progressive Streaming — AI & Backend Contract (`screen3_stream_v1`)

**Repository:** `da03bod-cpu/athar-qwen-training`  
**Handler Entrypoint:** `handler.py` (`stream_handler` with `return_aggregate_stream: True`)  
**Council Engine:** `handler_advisory_council.py` (`AtharCouncilEngine.consult_stream`)  
**Schema Version:** `screen3_stream_v1`

---

## 1. Scope & Activation

Progressive streaming applies **exclusively** to Screen 3 **Generate** (`type="advisory_consultation"`, `topic="interventions"`, `kind="generate"` or omitted) when the caller explicitly sets `"stream": true` inside the RunPod `input` object.

| Request Mode | `input.stream` | Worker Execution Path | RunPod `/stream/{job_id}` | RunPod `/status/{job_id}` `output` |
|---|---|---|---|---|
| Screen 3 Generate (Streaming) | `true` (boolean) | `stream_handler` -> `AtharCouncilEngine.consult_stream` | Emits `screen3_stream_v1` event chunks incrementally | `[event_1, event_2, ..., completed_or_failed_event]` |
| Screen 3 Generate (Legacy) | `false` or omitted | `stream_handler` -> `handler(job)` -> `consult()` | Single chunk containing legacy Screen 3 object | `[legacy_screen3_object]` (array of 1 element) |
| Screen 3 Regenerate | ignored (even if `true`) | `stream_handler` -> `handler(job)` -> `_regenerate_single_output()` | Single chunk containing legacy regenerate object | `[legacy_regenerate_object]` (array of 1 element) |
| Screen 5 (`topic="roadmap"`), `advisory_match`, `knowledge_*`, `stakeholder_*`, training | ignored | `stream_handler` -> `handler(job)` | Single chunk containing route's legacy response | `[legacy_route_object]` (array of 1 element) |

> **Important RunPod SDK Behavior (`runpod==2.4.0`):**  
> Because `runpod.serverless.start({"handler": stream_handler, "return_aggregate_stream": True})` registers a Python generator function, RunPod wraps the aggregated output of **every** job on `/status/{job_id}` and `/runsync` as a JSON array (`output: [...]`). For all non-streaming routes, the legacy response object is `output[0]`.

---

## 2. Streaming Event Envelope (`screen3_stream_v1`)

Every yielded chunk in `/stream/{job_id}` (`stream[].output`) shares these common envelope fields:

| Field | Type | Required | Description |
|---|---|---|---|
| `schema_version` | `string` | Yes | Always `"screen3_stream_v1"` |
| `event` | `string` | Yes | One of: `progress`, `intervention_started`, `output_completed`, `output_replaced`, `intervention_completed`, `completed`, `non_fatal_error`, `failed` |
| `run_id` | `string` | Yes | Caller `input.run_id` or generated `"run-<uuid>"` |
| `consultation_id` | `integer \| string \| null` | Yes | Echoed from `input.consultation_id` |
| `event_id` | `string` | Yes | Deterministic unique ID: `"{run_id}:evt:{sequence:04d}"` |
| `sequence` | `integer` | Yes | Strictly monotonic 1-based sequence (`1, 2, 3, ...`) |
| `timestamp` | `string` | Yes | ISO-8601 UTC timestamp ending in `"Z"` |
| `intervention_index` | `integer \| null` | Yes | Zero-based intervention index (`0..2`) when scoped to an intervention; `null` otherwise |
| `output_index` | `integer \| null` | Yes | Zero-based output index (`0..11`) when scoped to a single output; `null` otherwise |

### Critical RunPod SDK Safety Invariant
No yielded event object ever contains a top-level `"error"` key. In `runpod==2.4.0` (`rp_job.handle_job`), yielding a dict with a truthy top-level `"error"` key immediately terminates the stream and suppresses `stream_result`. All recoverable and terminal failures therefore use `"event": "non_fatal_error"` or `"event": "failed"` with a nested `"failure"` object.

---

## 3. Event Types & Lifecycle Order

1. `progress` (`stage="run_started"`, `progress_percent=0`)
2. `progress` (`stage="specialists_started"`, `progress_percent=5`)
3. One or more `progress` (`stage="specialist_batch_completed"`, `progress_percent=5..45`) — plus optional `non_fatal_error` (`code="SPECIALIST_BATCH_SPLIT"`) if a CUDA OOM or token-padding split occurs
4. `progress` (`stage="specialists_completed"`, `progress_percent=45`)
5. `progress` (`stage="meta_review_started"`, `progress_percent=50`) -> optional `non_fatal_error` (`code="META_REVIEW_FALLBACK"`) -> `progress` (`stage="meta_review_completed"`, `progress_percent=60`)
6. `progress` (`stage="strategy_synthesis_started"`, `progress_percent=65`) -> optional `non_fatal_error` (`code="STRATEGY_CANDIDATE_FALLBACK"`) -> `progress` (`stage="strategy_synthesis_completed"`, `progress_percent=75`)
7. For each approved intervention `i` (`0 .. total_interventions - 1`, where `total_interventions` is `2` or `3`):
   - `intervention_started` (`intervention_index=i`, `expected_outputs_count=12`, `intervention={title, confidence_level, impact_description, reportable_value}`)
   - **Lazy sequential per-output loop** (`j = 0 .. 11`, `sprint_number = j + 1`):
     1. `_generate_screen3_output_for_sprint` composes, anchors, and runs single-sprint V8 quality/grounding validation on **only** sprint `j + 1` (falling back to the hard-safe grounded sprint artifact prior to emission if that single sprint fails V8 validation).
     2. `output_completed` (`intervention_index=i`, `output_index=j`, `sprint_number=j+1`, `total_outputs=12`, `output={"text": ..., "results": [{"text": ...}, ...]}`) is **immediately yielded** before sprint `j + 2` begins generation.
   - After all 12 outputs of intervention `i` are generated and yielded, cross-output V8 validation (`sprint_quality_errors`) runs across the 12 outputs; zero or more `output_replaced` events (`intervention_index=i`, `output_index=j`, `revision=2`, `reason="hard_safe_quality_correction"`, `output={...}`) are emitted for any cross-sprint duplicates or template collapse.
   - `intervention_completed` (`intervention_index=i`, `outputs_count=12`, `replaced_output_indices=[...]`, `intervention={title, confidence_level, impact_description, reportable_value, outputs: [...]}`)
8. `progress` (`stage="finalizing"`, `progress_percent=95`)
9. Terminal event:
   - On success: `completed` (`status="COMPLETED"`, `progress_percent=100`, `summary={...}`, `result={involved_advisor_ids, advisor_reasonings, transcript, suggestion: {interventions}, decision_memory, [human_escalation]}`)
   - On fatal error: `failed` (`status="FAILED"`, `failure={code, stage, message, recoverable: false, retryable, partial_state}`)

---

## 4. Final Contract & Screen 5 Compatibility

`completed.result` is byte-for-byte structurally identical to the non-streaming `AtharCouncilEngine.consult()` response:
- `involved_advisor_ids`: `list<string>` (canonical `AOS-*` slugs)
- `advisor_reasonings`: `list<{"advisor_id": string, "reasoning": string}>`
- `transcript`: ordered `list<{"sequence": int, "from": string, "message": string, ...}>`
- `suggestion.interventions`: 2 to 3 interventions, each with `title`, `confidence_level` (`high|medium|low`), `impact_description`, `reportable_value`, and **12** `outputs[]`, each containing `text` and 1–3 `results[{text}]`
- `decision_memory` (optional `human_escalation`)

Screen 5 (`topic="roadmap"`) receives an individual intervention and its 12 `{output}` objects from Screen 3 unchanged.

---

## 5. Required RunPod Environment Variables

| Variable | Required | Default | Purpose |
|---|---|---|---|
| `GITHUB_TOKEN` | Yes (for Council LoRA download & continual logging) | — | Downloads `checkpoints/specialist-v2` / `specialist` and `checkpoints/meta` from Git LFS on first council request |
| `COUNCIL_SPECIALIST_BATCH_SIZE` | Recommended (`2`) | `1` (in code) / `2` (in `Dockerfile`) | Controls specialist batching (`1..4`) |
| `COUNCIL_META_MODE` | Optional | `adapter` | `adapter` uses Meta LoRA; `base` disables Meta LoRA |
| `SCREEN3_MAX_INTERVENTIONS` | Optional | `2` | Clamped to `2..3` interventions |
| `ATHAR_ATTN_IMPLEMENTATION` | Optional | `sdpa` | Attention backend (`sdpa` recommended) |
| `CONTINUAL_LEARNING_ENABLED` | Optional | `1` | Enables continual learning logging after `completed` |
| `ATHAR_ROOT` | Optional | `/workspace/data/athar` | Base path for prompts/advisors/checkpoints |
