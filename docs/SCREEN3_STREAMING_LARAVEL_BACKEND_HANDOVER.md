# Screen 3 Progressive Streaming — Laravel Backend Handover Guide

**Target Audience:** Laravel Backend Developer  
**AI Repository:** `da03bod-cpu/athar-qwen-training`  
**Stream Schema Version:** `screen3_stream_v1`  
**RunPod Worker Handler:** `stream_handler` (`return_aggregate_stream: true`)

This document is a self-contained implementation specification for integrating progressive Screen 3 (**خريطة الأثر — Impact Map**) streaming into the Laravel backend. You do not need to inspect the Python AI repository to implement these changes.

---

## A. Existing vs. New Integration

### 1. Existing Screen 3 Request & Response Behavior
Previously:
1. Frontend calls `POST /api/v1/impact-challenge/impact-map/analysis`.
2. Laravel dispatches an async job that submits the request to RunPod `POST /v2/{ENDPOINT_ID}/run` and polls `GET /v2/{ENDPOINT_ID}/status/{job_id}` until `status == "COMPLETED"`.
3. Only after all Specialists and all Meta phases finish (often several minutes) does RunPod return the full JSON inside `statusResponse.output`:
   - `involved_advisor_ids`
   - `advisor_reasonings`
   - `transcript`
   - `suggestion.interventions[]` (2–3 interventions, each with 12 `outputs[]`, each containing `text` and `results[]`)
   - `decision_memory` (and optional `human_escalation`)
4. Laravel materializes all interventions, outputs, and results at once, and the frontend only sees results after the entire job finishes.

### 2. New `/run` + `/stream/{job_id}` Behavior
With progressive streaming enabled (`"stream": true` in the RunPod `input` payload):
1. Laravel still submits the job to **the exact same RunPod endpoint** via `POST /v2/{ENDPOINT_ID}/run`.
2. Instead of waiting for `/status/{job_id}` to reach `COMPLETED`, Laravel polls **`GET /v2/{ENDPOINT_ID}/stream/{job_id}`** on a short interval (e.g. every `1.5s–2s`).
3. RunPod returns incremental chunks (`stream[]`) as soon as the worker `yield`s each event:
   - Progress updates during Specialist execution, Meta review, and strategy synthesis.
   - `intervention_started` with the intervention metadata (`title`, `confidence_level`, `impact_description`, `reportable_value`) before any of its outputs are generated.
   - `output_completed` **lazily, one by one** (12 times per intervention): Output `k` is generated, validated against V8 single-output quality/grounding checks (repaired before emission if needed), and **immediately yielded** before Output `k + 1` begins generation. Each event contains one complete output (`text` + `results[]`).
   - Optional `output_replaced` after Output 12 if cross-output quality validation (e.g., cross-sprint duplication or leading-verb collapse) replaces an earlier emitted output with a grounded correction.
   - `intervention_completed` once all 12 outputs of that intervention are finalized.
   - `completed` containing the exact final Screen 3 response payload.
   - `non_fatal_error` (recoverable warnings that do not stop the run) or `failed` (terminal error with partial state).
4. Laravel validates and persists each event idempotently to provisional/draft storage as chunks arrive, allowing the frontend to display interventions and completed outputs progressively while generation is still running.
5. Only upon receiving `completed` does Laravel atomically promote the staged run into the approved Screen 3 records.

### 3. Required Backend Changes vs. Unchanged Routes
| Component | Change Required? | Notes |
|---|---|---|
| RunPod HTTP client (`POST /run`) | Minor update | Add `"stream": true` for Screen 3 Generate when progressive mode is active; add `GET /stream/{job_id}` method |
| Async RunPod polling job/worker | **Yes (Core change)** | Poll `/stream/{job_id}`, parse `stream[]`, deduplicate by `event_id`/`sequence`, persist incremental events, handle `completed`/`failed` |
| RunPod `/status/{job_id}` response unwrapper (for non-streaming routes) | **Yes (Critical compatibility fix)** | Because the RunPod worker is now a generator with `return_aggregate_stream: true`, `/status/{job_id}` returns `output: [legacy_object]` instead of `output: legacy_object` (see Section G) |
| Existing Screen 3 polling endpoint (`GET /api/v1/impact-challenge/impact-map`) | Optional / Additive | Can keep existing shape for finalized runs and optionally include `run_progress` / `provisional_interventions`, OR expose a dedicated run-status endpoint |
| Screen 3 Regenerate (`kind: "regenerate"`) | **No** (except `/status` unwrapper if using `/status`) | Continues returning single-output rewrite response |
| Screen 5 (`topic: "roadmap"`), Advisor Selection (`advisory_match`), Knowledge, Stakeholder P1/P3/P4 | **No** (except `/status` unwrapper if using `/status`) | Unchanged |

### 4. Backward Compatibility & Migration Strategy
- `stream: true` is **optional** and defaults to non-streaming behavior when omitted or `false`.
- **Safe Rollout Order:**
  1. Deploy the Laravel `/status/{job_id}` array-unwrapping helper first (supports both `{...}` and `[{...}]` seamlessly — zero downtime before or after AI image rollout).
  2. Deploy the Laravel `/stream/{job_id}` poller and provisional persistence behind a config flag (e.g. `SCREEN3_STREAMING_ENABLED=true`).
  3. Deploy the updated AI worker image to RunPod.
  4. Enable `SCREEN3_STREAMING_ENABLED=true` in Laravel.

---

## B. Exact Request Contract

### 1. Screen 3 Generate — Streaming Enabled (Copy-Paste Ready)
Set `"stream": true` at the top level of RunPod `input` (alongside `type`, `topic`, `kind`, `payload`, `meta_advisor`, `run_id`, `consultation_id`).

```json
{
  "input": {
    "run_id": "9f1c2b3a-4e5d-6c7b-8a90-123456789abc",
    "consultation_id": 42,
    "type": "advisory_consultation",
    "topic": "interventions",
    "kind": "generate",
    "stream": true,
    "meta_advisor": {
      "slug": "AOS-META-01",
      "name": "المستشار الأعلى لتصميم التدخلات"
    },
    "payload": {
      "organization": {
        "name": "جمعية تمكين الأجيال الأهلية",
        "type": "جمعية أهلية",
        "sector": "غير ربحي",
        "activity_fields": ["تعليم", "تمكين اجتماعي", "تنمية مجتمعية"],
        "short_description": "جمعية متخصصة في دعم التعليم الأساسي ورعاية الطلاب في المناطق الطرفية والقرى النائية.",
        "detailed_description": "نعمل منذ 7 سنوات على تقديم برامج دعم مدرسي، توفير حقائب مدرسية، وتسيير خطوط نقل آمنة للطلبة المعوزين.",
        "competitive_advantage": "شراكات استراتيجية مع 15 مدرسة حكومية في القرى.",
        "important_notes": "الاعتماد المالي الحالي بنسبة 60% على تبرعات مواسم."
      },
      "programs": [
        {
          "name": "مشروع النقل المدرسي التنموي",
          "type": "project",
          "description": "تأمين حافلات مستأجرة لنقل 120 طالب وطالبة من القرى إلى مدارس المراكز.",
          "target_audience": "طلبة المرحلة الابتدائية والمتوسطة في القرى غير المخدومة.",
          "beneficiary_value": "حماية الأطفال من مخاطر الطرق وخفض الغياب المدرسي.",
          "delivery_method": "حافلات يومية عبر خطين رئيسيين."
        }
      ],
      "advisors": [
        {
          "slug": "AOS-SP-08",
          "name": "مستشار التخطيط الاستراتيجي",
          "title": "التخطيط الاستراتيجي",
          "capabilities": ["strategic_planning", "impact_alignment"]
        },
        {
          "slug": "AOS-SP-13",
          "name": "مستشار المحافظ والبرامج والمشاريع",
          "title": "إدارة المحافظ والبرامج",
          "capabilities": ["portfolio_management", "program_integration"]
        }
      ],
      "track": {
        "id": 1,
        "name": "الأثر الاجتماعي",
        "code": "social_impact",
        "primary_indicator": "Impact Depth"
      },
      "goal": {
        "statement": "زيادة معدل إتمام التعليم الأساسي للأطفال في المناطق النائية بنسبة 20% خلال عامين.",
        "bsc_axis": "العملاء والمستفيدين",
        "clarity_rating": "مكتمل",
        "social_problem": "ارتفاع معدلات التسرب من التعليم الأساسي في القرى النائية بسبب صعوبة المواصلات.",
        "target_group": "الأطفال في سن التعليم الأساسي (6-15 سنة) في القرى غير المخدومة.",
        "vision_alignment": "مستهدفات رؤية 2030 لرفع جودة التعليم ومكافحة التسرب."
      },
      "impact_map": {
        "social_problem": "ارتفاع معدلات التسرب من التعليم الأساسي في القرى النائية بسبب صعوبة المواصلات.",
        "impact_drivers": "النقل المدرسي الآمن، توفير بيئة تعليمية محفزة، دعم الأسر المتعففة.",
        "association_scope": "المناطق الريفية والنائية في منطقة المدينة المنورة وجازان."
      }
    }
  }
}
```

### 2. Screen 3 Generate — Streaming Disabled (Legacy Mode)
`stream` is **optional**. Omit `"stream"` or set `"stream": false` to run the existing non-streaming path.

```json
{
  "input": {
    "run_id": "9f1c2b3a-4e5d-6c7b-8a90-123456789abd",
    "consultation_id": 42,
    "type": "advisory_consultation",
    "topic": "interventions",
    "kind": "generate",
    "stream": false,
    "meta_advisor": {
      "slug": "AOS-META-01",
      "name": "المستشار الأعلى لتصميم التدخلات"
    },
    "payload": {
      "organization": { "name": "جمعية تمكين الأجيال الأهلية" },
      "programs": [],
      "advisors": [
        { "slug": "AOS-SP-08", "name": "مستشار التخطيط الاستراتيجي" },
        { "slug": "AOS-SP-13", "name": "مستشار المحافظ والبرامج والمشاريع" }
      ],
      "track": { "id": 1, "name": "الأثر الاجتماعي", "code": "social_impact", "primary_indicator": "Impact Depth" },
      "goal": {
        "statement": "زيادة معدل إتمام التعليم الأساسي للأطفال في المناطق النائية بنسبة 20% خلال عامين.",
        "social_problem": "ارتفاع معدلات التسرب من التعليم الأساسي في القرى النائية."
      },
      "impact_map": {
        "social_problem": "ارتفاع معدلات التسرب من التعليم الأساسي في القرى النائية.",
        "impact_drivers": "النقل المدرسي الآمن، قياس الأثر.",
        "association_scope": "المناطق الريفية والنائية."
      }
    }
  }
}
```

### 3. Screen 3 Regenerate — Existing Non-Streaming Behavior
Single-output regeneration (`kind: "regenerate"`, `payload.target: "intervention_output"`) always runs non-streaming, even if `"stream": true` is accidentally sent.

```json
{
  "input": {
    "run_id": "9f1c2b3a-4e5d-6c7b-8a90-123456789abe",
    "consultation_id": 43,
    "type": "advisory_consultation",
    "topic": "interventions",
    "kind": "regenerate",
    "reason": "اجعل المخرج أكثر ارتباطًا بمشروع النقل المدرسي التنموي دون إضافة أرقام جديدة.",
    "payload": {
      "target": "intervention_output",
      "advisors": [
        {
          "slug": "AOS-SP-08",
          "name": "مستشار التخطيط الاستراتيجي",
          "title": "التخطيط الاستراتيجي",
          "capabilities": ["strategic_planning"]
        }
      ],
      "intervention": {
        "title": "بناء منظومة قياس الأثر لمتابعة انتظام الطلاب",
        "confidence_level": "high",
        "impact_description": "رفع وضوح قياس الأثر في مشروع النقل المدرسي التنموي.",
        "reportable_value": "تقرير قياس موثق لانتظام الطلاب."
      },
      "output": {
        "text": "إعداد سجل أولي لمتابعة انتظام الطلاب في مشروع النقل المدرسي.",
        "results": [
          { "text": "توثيق بيانات الحضور المرتبطة بمشروع النقل المدرسي التنموي." }
        ]
      },
      "impact_map": {
        "social_problem": "ارتفاع معدلات التسرب من التعليم الأساسي في القرى النائية.",
        "impact_drivers": "النقل المدرسي الآمن، قياس الأثر.",
        "association_scope": "القرى والمناطق النائية."
      }
    }
  }
}
```

### Optional `stream` Field Summary
- `stream` is **optional** (`bool`, default `false`).
- Only `"stream": true` (strict boolean `true`) activates progressive streaming, and only when `type == "advisory_consultation"`, `topic == "interventions"`, `kind == "generate"`, and `preflight` is false/absent.

---

## C. Complete Streaming Event Contract

### 1. RunPod `/stream/{job_id}` Transport Wrapper
When polling `GET https://api.runpod.ai/v2/{ENDPOINT_ID}/stream/{job_id}`, RunPod returns chunks delivered since the previous `/stream` poll:

```json
{
  "id": "sync-or-async-job-id",
  "status": "IN_PROGRESS",
  "stream": [
    {
      "output": {
        "schema_version": "screen3_stream_v1",
        "event": "output_completed",
        "...": "..."
      }
    }
  ]
}
```

> **RunPod `/stream` Drain Semantics:** RunPod `/stream/{job_id}` returns chunks incrementally and drains delivered items from its buffer on each poll (if the job finishes while chunks remain or after polling completes, `/status/{job_id}` holds the full aggregated `output` array when `return_aggregate_stream: true`). Always persist every event in `stream[]` immediately and use `event_id` + `sequence` for deduplication across `/stream` and `/status` fallback reads.

### 2. Common Required Fields (Every Event inside `stream[k].output`)
| Field | Type | Required | Description |
|---|---|---|---|
| `schema_version` | `string` | Yes | `"screen3_stream_v1"` |
| `event` | `string` | Yes | Event type name |
| `run_id` | `string` | Yes | Correlation UUID / string |
| `consultation_id` | `integer \| string \| null` | Yes | Consultation ID from request |
| `event_id` | `string` | Yes | Unique idempotency key: `"{run_id}:evt:{sequence:04d}"` |
| `sequence` | `integer` | Yes | Contiguous 1-based sequence (`1, 2, 3, ...`) |
| `timestamp` | `string` | Yes | ISO-8601 UTC timestamp (`YYYY-MM-DDTHH:MM:SS.ffffffZ`) |
| `intervention_index` | `integer \| null` | Yes | 0-based index (`0`, `1`, or `2`) or `null` |
| `output_index` | `integer \| null` | Yes | 0-based index (`0..11`) or `null` |

### 3. Event Schemas & Examples

#### (1) `progress`
Emitted at lifecycle milestones (`run_started`, `specialists_started`, `specialist_batch_completed`, `specialists_completed`, `meta_review_started`, `meta_review_completed`, `strategy_synthesis_started`, `strategy_synthesis_completed`, `finalizing`).

- Additional fields: `stage` (`string`, required), `progress_percent` (`integer 0..100`, required), `message` (`string`, required), `details` (`object`, optional).

```json
{
  "schema_version": "screen3_stream_v1",
  "event": "progress",
  "run_id": "9f1c2b3a-4e5d-6c7b-8a90-123456789abc",
  "consultation_id": 42,
  "event_id": "9f1c2b3a-4e5d-6c7b-8a90-123456789abc:evt:0003",
  "sequence": 3,
  "timestamp": "2026-11-23T09:05:12.104512Z",
  "intervention_index": null,
  "output_index": null,
  "stage": "specialist_batch_completed",
  "progress_percent": 45,
  "message": "اكتمل تحليل 2 من 2 مستشارين.",
  "details": {
    "completed_specialists": 2,
    "total_specialists": 2,
    "advisor_ids": ["AOS-SP-08", "AOS-SP-13"]
  }
}
```

#### (2) `intervention_started`
Emitted once for each approved intervention before its 12 outputs are generated.

- Additional fields: `total_interventions` (`integer`, 2 or 3), `expected_outputs_count` (`integer`, always `12`), `progress_percent` (`integer`), `intervention` (`object`: `title`, `confidence_level`, `impact_description`, `reportable_value`).

```json
{
  "schema_version": "screen3_stream_v1",
  "event": "intervention_started",
  "run_id": "9f1c2b3a-4e5d-6c7b-8a90-123456789abc",
  "consultation_id": 42,
  "event_id": "9f1c2b3a-4e5d-6c7b-8a90-123456789abc:evt:0009",
  "sequence": 9,
  "timestamp": "2026-11-23T09:05:45.221000Z",
  "intervention_index": 0,
  "output_index": null,
  "total_interventions": 2,
  "expected_outputs_count": 12,
  "progress_percent": 75,
  "intervention": {
    "title": "بناء منظومة قياس الأثر لمتابعة انتظام الطلاب في مشروع النقل المدرسي التنموي",
    "confidence_level": "high",
    "impact_description": "ربط بيانات النقل المدرسي والحضور بخفض التسرب من التعليم الأساسي في القرى النائية",
    "reportable_value": "توثيق تقارير قياس الأثر الدورية لانتظام الطلاب المستفيدين من النقل المدرسي"
  }
}
```

#### (3) `output_completed`
Emitted **immediately** after each individual output (`1..12`) is lazily generated, single-output validated (using V8 grounding/numeric/anchoring checks), and projected — **before** the next output (`k + 1`) starts generation. Contains **one complete output and all its results**.

- Timing & Validation Guarantee: Single-output defects (such as unsupported numbers or broken anchoring) are repaired **prior to emission**, so every `output_completed` arrives already validated.
- Additional fields: `sprint_number` (`integer 1..12`), `total_outputs` (`integer`, always `12`), `progress_percent` (`integer`), `output` (`object`: `{"text": string, "results": [{"text": string}, ...]}` with 1–3 results).

```json
{
  "schema_version": "screen3_stream_v1",
  "event": "output_completed",
  "run_id": "9f1c2b3a-4e5d-6c7b-8a90-123456789abc",
  "consultation_id": 42,
  "event_id": "9f1c2b3a-4e5d-6c7b-8a90-123456789abc:evt:0010",
  "sequence": 10,
  "timestamp": "2026-11-23T09:05:45.229400Z",
  "intervention_index": 0,
  "output_index": 0,
  "sprint_number": 1,
  "total_outputs": 12,
  "progress_percent": 76,
  "output": {
    "text": "إعداد ورقة خط أساس تربط «مشروع النقل المدرسي التنموي» بالمشكلة الاجتماعية والبيانات المتاحة ضمن «منظومة قياس الأثر»؛ إعداد سجل فجوات بيانات يوضح ما يتوافر وما يلزم استكماله لقياس أثر «مشروع النقل المدرسي التنموي».",
    "results": [
      {
        "text": "توثقت نقطة البداية ومصادر البيانات اللازمة لـ«منظومة قياس الأثر» وأصبحت قابلة للمراجعة."
      }
    ]
  }
}
```

#### (4) `output_replaced`
Emitted after an intervention's 12 outputs have been emitted if **cross-output** quality validation (e.g., cross-sprint near-duplication or repeated leading action verbs across 5+ sprints) replaces an affected output at `(intervention_index, output_index)` with its grounded hard-safe version.

- Laravel Handling Requirement: Upsert `intervention_outputs` by `(intervention_id, order_index)` and atomically replace `intervention_output_results` for that `output_id` (matching `onOutputUpsert()` in Section D). The schema is identical to `output_completed` plus `revision`, `reason`, and `quality_issues`.
- Additional fields: `sprint_number` (`integer 1..12`), `revision` (`integer`, `2`), `reason` (`string`, `"hard_safe_quality_correction"`), `quality_issues` (`list<string>`), `output` (`object`: `{"text": string, "results": [{"text": string}, ...]}`).

```json
{
  "schema_version": "screen3_stream_v1",
  "event": "output_replaced",
  "run_id": "9f1c2b3a-4e5d-6c7b-8a90-123456789abc",
  "consultation_id": 42,
  "event_id": "9f1c2b3a-4e5d-6c7b-8a90-123456789abc:evt:0022",
  "sequence": 22,
  "timestamp": "2026-11-23T09:05:45.310000Z",
  "intervention_index": 0,
  "output_index": 1,
  "sprint_number": 2,
  "revision": 2,
  "reason": "hard_safe_quality_correction",
  "quality_issues": [
    "sprints 1 and 2 repeat the same result"
  ],
  "output": {
    "text": "إعداد وثيقة النطاق والمعايير وربطها مباشرة بـ«بناء منظومة قياس الأثر» وبالمعطيات المتاحة في الحالة؛ توثيق دليل التحقق والمسؤولية المرتبطة بـوثيقة النطاق والمعايير ضمن «بناء منظومة قياس الأثر».",
    "results": [
      {
        "text": "اكتمل وثيقة النطاق والمعايير الخاص بـ«بناء منظومة قياس الأثر» وأصبح قابلًا للاستخدام والتحقق."
      }
    ]
  }
}
```

#### (5) `intervention_completed`
Emitted once all 12 outputs (and any `output_replaced` corrections) for intervention `intervention_index` are complete.

- Additional fields: `total_interventions` (`integer`), `outputs_count` (`integer`, `12`), `replaced_output_indices` (`list<integer>`), `progress_percent` (`integer`), `intervention` (full intervention object including `outputs[]`).

```json
{
  "schema_version": "screen3_stream_v1",
  "event": "intervention_completed",
  "run_id": "9f1c2b3a-4e5d-6c7b-8a90-123456789abc",
  "consultation_id": 42,
  "event_id": "9f1c2b3a-4e5d-6c7b-8a90-123456789abc:evt:0023",
  "sequence": 23,
  "timestamp": "2026-11-23T09:05:45.350000Z",
  "intervention_index": 0,
  "output_index": null,
  "total_interventions": 2,
  "outputs_count": 12,
  "replaced_output_indices": [],
  "progress_percent": 85,
  "intervention": {
    "title": "بناء منظومة قياس الأثر لمتابعة انتظام الطلاب في مشروع النقل المدرسي التنموي",
    "confidence_level": "high",
    "impact_description": "ربط بيانات النقل المدرسي والحضور بخفض التسرب من التعليم الأساسي في القرى النائية",
    "reportable_value": "توثيق تقارير قياس الأثر الدورية لانتظام الطلاب المستفيدين من النقل المدرسي",
    "outputs": [ "... 12 ordered output objects ..." ]
  }
}
```

#### (6) `completed`
Terminal success event. Contains `result` matching the exact existing Screen 3 JSON contract.

- Additional fields: `status` (`"COMPLETED"`), `progress_percent` (`100`), `summary` (`object`), `result` (`object`), and optional `debug_info` (only if `debug: true`).

```json
{
  "schema_version": "screen3_stream_v1",
  "event": "completed",
  "run_id": "9f1c2b3a-4e5d-6c7b-8a90-123456789abc",
  "consultation_id": 42,
  "event_id": "9f1c2b3a-4e5d-6c7b-8a90-123456789abc:evt:0039",
  "sequence": 39,
  "timestamp": "2026-11-23T09:05:46.100000Z",
  "intervention_index": null,
  "output_index": null,
  "status": "COMPLETED",
  "progress_percent": 100,
  "summary": {
    "interventions_count": 2,
    "outputs_per_intervention": [12, 12],
    "total_outputs": 24,
    "non_fatal_errors_count": 0,
    "replaced_outputs_count": 0
  },
  "result": {
    "involved_advisor_ids": ["AOS-SP-08", "AOS-SP-13"],
    "advisor_reasonings": [
      { "advisor_id": "AOS-SP-08", "reasoning": "..." },
      { "advisor_id": "AOS-SP-13", "reasoning": "..." }
    ],
    "transcript": [
      { "sequence": 1, "from": "meta_advisor", "message": "..." }
    ],
    "suggestion": {
      "interventions": [ "... 2 or 3 full interventions with 12 outputs each ..." ]
    },
    "decision_memory": {
      "status": "APPROVED WITH CONDITIONS",
      "issue": "...",
      "decision": "...",
      "outcome": "التدخلات مقترحة ولم تعتمدها الجمعية أو تنفذها بعد."
    }
  }
}
```

#### (7) `non_fatal_error` (Non-Fatal Failures)
Emitted when a recoverable fallback happens (e.g. `SPECIALIST_BATCH_SPLIT`, `META_REVIEW_FALLBACK`, `STRATEGY_CANDIDATE_FALLBACK`). The run continues normally.

```json
{
  "schema_version": "screen3_stream_v1",
  "event": "non_fatal_error",
  "run_id": "9f1c2b3a-4e5d-6c7b-8a90-123456789abc",
  "consultation_id": 42,
  "event_id": "9f1c2b3a-4e5d-6c7b-8a90-123456789abc:evt:0006",
  "sequence": 6,
  "timestamp": "2026-11-23T09:05:29.500000Z",
  "intervention_index": null,
  "output_index": null,
  "failure": {
    "code": "META_REVIEW_FALLBACK",
    "stage": "meta_review",
    "message": "Used advisor-grounded fallback commentary for 1 advisor(s).",
    "recoverable": true,
    "retryable": false,
    "details": {
      "fallback_advisor_ids": ["AOS-SP-13"]
    }
  }
}
```

#### (8) `failed` (Terminal Failures)
Emitted when the job cannot continue (`INVALID_REQUEST`, `RUNTIME_OUT_OF_MEMORY`, `STREAM_GENERATION_FAILED`, `STREAM_EXECUTION_ERROR`). **No `completed` event will follow.**

```json
{
  "schema_version": "screen3_stream_v1",
  "event": "failed",
  "run_id": "9f1c2b3a-4e5d-6c7b-8a90-123456789abc",
  "consultation_id": 42,
  "event_id": "9f1c2b3a-4e5d-6c7b-8a90-123456789abc:evt:0025",
  "sequence": 25,
  "timestamp": "2026-11-23T09:05:45.900000Z",
  "intervention_index": 1,
  "output_index": 2,
  "status": "FAILED",
  "failure": {
    "code": "STREAM_GENERATION_FAILED",
    "stage": "output_generation",
    "message": "Simulated mid-stream failure",
    "recoverable": false,
    "retryable": true,
    "partial_state": {
      "interventions_started": 2,
      "interventions_completed": 1,
      "outputs_completed": 14
    }
  }
}
```

### 4. Ordering, Deduplication, and Retry Guarantees
- **Ordering:** Within a single run, `sequence` is strictly increasing `1..N`. For each intervention `i`: `intervention_started(i)` precedes all `output_completed(i, 0..11)` in order `0..11`, which precede any `output_replaced(i, j)`, which precede `intervention_completed(i)`. `completed` or `failed` is always the final event.
- **Deduplication Strategy:** Deduplicate every incoming chunk by `event_id` (primary unique key per run) AND upsert domain rows by natural composite keys `(ai_run_id, intervention_index)` and `(ai_run_id, intervention_index, output_index)`.
- **Retry Behavior:** Only retry the RunPod submission when `failure.retryable == true` (or on HTTP 5xx/network timeout before `completed`/`failed`). Always generate a fresh `run_id` (or clean stale provisional rows for the new `run_id`) when starting a retry so old partial chunks never mix with the retried run.

---

## D. Laravel Implementation Guide

Below is a practical implementation covering all 15 required integration responsibilities.

### Step 1–3: RunPod Client (`app/Services/Ai/RunPodClient.php`)
1. Submit to `/run`.
2. Save the RunPod Job ID (`$job['id']`) on `AiRun` immediately before polling.
3. Poll `/stream/{job_id}`, and fall back to `/status/{job_id}` when RunPod reports `COMPLETED` or `FAILED` without a terminal stream event in `/stream`.

```php
<?php

namespace App\Services\Ai;

use Illuminate\Support\Facades\Http;
use RuntimeException;

class RunPodClient
{
    public function __construct(
        private readonly string $apiKey,
        private readonly string $endpointId,
        private readonly string $baseUrl = 'https://api.runpod.ai/v2',
    ) {}

    public function submitAsync(array $input): array
    {
        $response = Http::withToken($this->apiKey)
            ->timeout(30)
            ->post("{$this->baseUrl}/{$this->endpointId}/run", [
                'input' => $input,
            ]);

        $response->throw();
        $data = $response->json();

        if (empty($data['id'])) {
            throw new RuntimeException('RunPod /run did not return a job id.');
        }

        return $data; // ['id' => '...', 'status' => 'IN_QUEUE']
    }

    public function pollStream(string $jobId): array
    {
        $response = Http::withToken($this->apiKey)
            ->timeout(30)
            ->get("{$this->baseUrl}/{$this->endpointId}/stream/{$jobId}");

        $response->throw();
        return $response->json();
    }

    public function pollStatus(string $jobId): array
    {
        $response = Http::withToken($this->apiKey)
            ->timeout(30)
            ->get("{$this->baseUrl}/{$this->endpointId}/status/{$jobId}");

        $response->throw();
        return $response->json();
    }

    public function cancel(string $jobId): void
    {
        Http::withToken($this->apiKey)
            ->timeout(15)
            ->post("{$this->baseUrl}/{$this->endpointId}/cancel/{$jobId}");
    }

    /**
     * Compatibility unwrapper for RunPod /status/{job_id} on non-streaming routes
     * when the worker uses a generator handler with return_aggregate_stream=true.
     */
    public static function unwrapLegacyStatusOutput(array $statusPayload): mixed
    {
        $output = $statusPayload['output'] ?? null;

        if (is_array($output) && array_is_list($output) && count($output) === 1 && is_array($output[0])) {
            return $output[0];
        }

        return $output;
    }
}
```

### Step 4–15: Streaming Poller Job & Event Processor (`app/Jobs/PollScreen3StreamingJob.php` & `app/Services/ImpactChallenge/Screen3StreamProcessor.php`)

```php
<?php

namespace App\Services\ImpactChallenge;

use Illuminate\Support\Facades\DB;
use Illuminate\Validation\ValidationException;
use App\Models\AiRun;
use App\Models\ImpactIntervention;
use App\Models\InterventionOutput;
use App\Models\InterventionOutputResult;
use App\Models\AiRunStreamEvent;

class Screen3StreamProcessor
{
    private const ALLOWED_EVENTS = [
        'progress',
        'intervention_started',
        'output_completed',
        'output_replaced',
        'intervention_completed',
        'completed',
        'non_fatal_error',
        'failed',
    ];

    /**
     * Step 5 & 9: Validate incoming event structure and reject malformed chunks.
     */
    public function validateEvent(mixed $raw, string $expectedRunId): array
    {
        if (!is_array($raw)) {
            throw ValidationException::withMessages(['event' => 'Stream chunk output must be an object.']);
        }
        if (($raw['schema_version'] ?? null) !== 'screen3_stream_v1') {
            throw ValidationException::withMessages(['schema_version' => 'Unsupported stream schema_version.']);
        }
        if (!in_array($raw['event'] ?? '', self::ALLOWED_EVENTS, true)) {
            throw ValidationException::withMessages(['event' => 'Unknown stream event type.']);
        }
        if (($raw['run_id'] ?? null) !== $expectedRunId) {
            throw ValidationException::withMessages(['run_id' => 'Mismatched run_id in stream event.']);
        }
        if (!is_int($raw['sequence'] ?? null) || $raw['sequence'] < 1 || empty($raw['event_id'])) {
            throw ValidationException::withMessages(['sequence' => 'Invalid sequence or event_id.']);
        }
        return $raw;
    }

    /**
     * Step 4, 6, 7, 8, 9, 11, 12, 13, 14: Idempotent incremental processing.
     */
    public function handleEvent(AiRun $run, array $event): void
    {
        DB::transaction(function () use ($run, $event): void {
            // Step 9: Deduplicate by unique event_id (idempotent even if /stream & /status overlap)
            $inserted = AiRunStreamEvent::query()->insertOrIgnore([
                'ai_run_id' => $run->id,
                'event_id' => $event['event_id'],
                'sequence' => $event['sequence'],
                'event_type' => $event['event'],
                'intervention_index' => $event['intervention_index'] ?? null,
                'output_index' => $event['output_index'] ?? null,
                'payload' => json_encode($event, JSON_UNESCAPED_UNICODE),
                'created_at' => now(),
            ]);

            if ($inserted === 0) {
                return; // Duplicate chunk safely ignored
            }

            if (isset($event['progress_percent'])) {
                $run->progress_percent = max((int) $run->progress_percent, (int) $event['progress_percent']);
            }
            $run->last_sequence = max((int) $run->last_sequence, (int) $event['sequence']);
            $run->save();

            match ($event['event']) {
                'progress' => $this->onProgress($run, $event),
                'intervention_started' => $this->onInterventionStarted($run, $event),
                'output_completed', 'output_replaced' => $this->onOutputUpsert($run, $event),
                'intervention_completed' => $this->onInterventionCompleted($run, $event),
                'non_fatal_error' => $this->onNonFatalError($run, $event),
                'completed' => $this->onCompleted($run, $event),
                'failed' => $this->onFailed($run, $event),
            };
        });
    }

    private function onProgress(AiRun $run, array $event): void
    {
        $run->update([
            'current_stage' => $event['stage'] ?? $run->current_stage,
            'progress_message' => $event['message'] ?? $run->progress_message,
        ]);
    }

    /**
     * Step 6: Persist provisional intervention metadata (ai_status = 'streaming_draft').
     * Previously approved & user-created interventions stay untouched (ai_status = 'approved' / source = 'user').
     */
    private function onInterventionStarted(AiRun $run, array $event): void
    {
        $iv = $event['intervention'];
        $idx = (int) $event['intervention_index'];

        ImpactIntervention::query()->updateOrCreate(
            [
                'ai_run_id' => $run->id,
                'stream_index' => $idx,
            ],
            [
                'consultation_id' => $run->consultation_id,
                'impact_map_id' => $run->impact_map_id,
                'source' => 'ai',
                'ai_status' => 'streaming_draft',
                'title' => $iv['title'],
                'confidence_level' => $iv['confidence_level'],
                'impact_description' => $iv['impact_description'],
                'reportable_value' => $iv['reportable_value'],
                'expected_outputs_count' => (int) ($event['expected_outputs_count'] ?? 12),
            ]
        );
    }

    /**
     * Step 7 & 8: Persist or replace one output and all its results incrementally,
     * associated with the exact intervention via (ai_run_id, stream_index = intervention_index).
     * Handles out-of-order edge cases by creating a placeholder intervention if needed.
     */
    private function onOutputUpsert(AiRun $run, array $event): void
    {
        $ivIdx = (int) $event['intervention_index'];
        $outIdx = (int) $event['output_index'];
        $outData = $event['output'];

        $intervention = ImpactIntervention::query()->firstOrCreate(
            ['ai_run_id' => $run->id, 'stream_index' => $ivIdx],
            [
                'consultation_id' => $run->consultation_id,
                'impact_map_id' => $run->impact_map_id,
                'source' => 'ai',
                'ai_status' => 'streaming_draft',
                'title' => 'جاري التحميل...',
                'expected_outputs_count' => 12,
            ]
        );

        $outputModel = InterventionOutput::query()->updateOrCreate(
            [
                'intervention_id' => $intervention->id,
                'order_index' => $outIdx,
            ],
            [
                'ai_run_id' => $run->id,
                'sprint_number' => (int) ($event['sprint_number'] ?? ($outIdx + 1)),
                'text' => $outData['text'],
                'revision' => (int) ($event['revision'] ?? 1),
                'ai_status' => 'completed',
            ]
        );

        // Replace results atomically for this output (prevents duplicate results on output_replaced or retries)
        InterventionOutputResult::query()->where('output_id', $outputModel->id)->delete();
        foreach (array_values($outData['results'] ?? []) as $rIdx => $res) {
            InterventionOutputResult::query()->create([
                'output_id' => $outputModel->id,
                'order_index' => $rIdx,
                'text' => $res['text'],
            ]);
        }
    }

    private function onInterventionCompleted(AiRun $run, array $event): void
    {
        $ivIdx = (int) $event['intervention_index'];
        $ivData = $event['intervention'];

        $intervention = ImpactIntervention::query()
            ->where('ai_run_id', $run->id)
            ->where('stream_index', $ivIdx)
            ->first();

        if ($intervention) {
            $intervention->update([
                'title' => $ivData['title'],
                'confidence_level' => $ivData['confidence_level'],
                'impact_description' => $ivData['impact_description'],
                'reportable_value' => $ivData['reportable_value'],
                'ai_status' => 'staged_complete',
            ]);
        }

        // Backfill any missing outputs from intervention.outputs if a chunk was missed
        foreach (array_values($ivData['outputs'] ?? []) as $outIdx => $outData) {
            $this->onOutputUpsert($run, [
                'intervention_index' => $ivIdx,
                'output_index' => $outIdx,
                'sprint_number' => $outIdx + 1,
                'output' => $outData,
            ]);
        }
    }

    private function onNonFatalError(AiRun $run, array $event): void
    {
        // Log warning metadata without failing the run
        logger()->warning('Screen 3 streaming non-fatal fallback', [
            'ai_run_id' => $run->id,
            'failure' => $event['failure'] ?? [],
        ]);
    }

    /**
     * Step 11, 12, 13, 14, 15:
     * Reconcile final Screen 3 JSON, archive/supersede old AI-approved interventions
     * ONLY now, preserve user-created interventions, and promote staged interventions.
     */
    private function onCompleted(AiRun $run, array $event): void
    {
        $finalResult = $event['result'];

        // 1. Reconcile staged interventions against authoritative completed.result
        foreach (array_values($finalResult['suggestion']['interventions'] ?? []) as $ivIdx => $ivData) {
            $this->onInterventionStarted($run, [
                'intervention_index' => $ivIdx,
                'expected_outputs_count' => count($ivData['outputs'] ?? []),
                'intervention' => $ivData,
            ]);
            $this->onInterventionCompleted($run, [
                'intervention_index' => $ivIdx,
                'intervention' => $ivData,
            ]);
        }

        // 2. Step 13 & 14: Preserve user-created interventions (source = 'user')
        //    and supersede previously approved AI interventions ONLY on final success.
        ImpactIntervention::query()
            ->where('impact_map_id', $run->impact_map_id)
            ->where('source', 'ai')
            ->where('ai_status', 'approved')
            ->where('ai_run_id', '!=', $run->id)
            ->update(['ai_status' => 'superseded']);

        // 3. Promote staged interventions from this run to approved
        ImpactIntervention::query()
            ->where('ai_run_id', $run->id)
            ->update(['ai_status' => 'approved']);

        // 4. Persist final Screen 3 contract JSON on consultation/run for Screen 5 & audit
        $run->consultation()->update([
            'involved_advisor_ids' => $finalResult['involved_advisor_ids'],
            'advisor_reasonings' => $finalResult['advisor_reasonings'],
            'transcript' => $finalResult['transcript'],
            'decision_memory' => $finalResult['decision_memory'] ?? null,
            'human_escalation' => $finalResult['human_escalation'] ?? null,
            'raw_result_json' => $finalResult,
            'status' => 'completed',
        ]);

        $run->update([
            'status' => 'completed',
            'progress_percent' => 100,
            'current_stage' => 'completed',
            'completed_at' => now(),
        ]);
    }

    /**
     * Step 10 & 13: Mark run failed, mark staged draft rows as failed (never delete
     * audit history blindly, or hide from active view), and keep previously approved
     * and user-created interventions 100% intact.
     */
    private function onFailed(AiRun $run, array $event): void
    {
        $failure = $event['failure'] ?? [];

        ImpactIntervention::query()
            ->where('ai_run_id', $run->id)
            ->whereIn('ai_status', ['streaming_draft', 'staged_complete'])
            ->update(['ai_status' => 'failed_draft']);

        $run->update([
            'status' => 'failed',
            'current_stage' => $failure['stage'] ?? 'failed',
            'error_code' => $failure['code'] ?? 'STREAM_GENERATION_FAILED',
            'error_message' => $failure['message'] ?? 'Screen 3 streaming failed.',
            'partial_state' => $failure['partial_state'] ?? null,
            'failed_at' => now(),
        ]);
    }
}
```

### Polling Loop with Timeout, Cancellation, and `/status` Fallback (`PollScreen3StreamingJob.php`)

```php
<?php

namespace App\Jobs;

use App\Models\AiRun;
use App\Services\Ai\RunPodClient;
use App\Services\ImpactChallenge\Screen3StreamProcessor;
use Illuminate\Bus\Queueable;
use Illuminate\Contracts\Queue\ShouldQueue;
use Illuminate\Foundation\Bus\Dispatchable;
use Illuminate\Queue\InteractsWithQueue;
use Illuminate\Queue\SerializesModels;

class PollScreen3StreamingJob implements ShouldQueue
{
    use Dispatchable, InteractsWithQueue, Queueable, SerializesModels;

    public int $timeout = 1900; // Matches RunPod job ceiling

    public function __construct(public readonly int $aiRunId) {}

    public function handle(RunPodClient $client, Screen3StreamProcessor $processor): void
    {
        $run = AiRun::query()->findOrFail($this->aiRunId);
        $deadline = now()->addSeconds(1800);

        while (now()->lt($deadline)) {
            $run->refresh();
            if ($run->status === 'cancelled') {
                $client->cancel($run->external_job_id);
                return;
            }
            if (in_array($run->status, ['completed', 'failed'], true)) {
                return;
            }

            $payload = $client->pollStream($run->external_job_id);
            foreach ($payload['stream'] ?? [] as $chunk) {
                $rawEvent = $chunk['output'] ?? null;
                if ($rawEvent === null) {
                    continue;
                }
                $event = $processor->validateEvent($rawEvent, $run->run_id);
                $processor->handleEvent($run, $event);
            }

            $rpStatus = strtoupper((string) ($payload['status'] ?? 'IN_PROGRESS'));
            if ($rpStatus === 'COMPLETED') {
                $run->refresh();
                if ($run->status !== 'completed') {
                    // Drain aggregated events via /status in case /stream missed the tail chunk
                    $statusPayload = $client->pollStatus($run->external_job_id);
                    foreach ($statusPayload['output'] ?? [] as $rawEvent) {
                        $event = $processor->validateEvent($rawEvent, $run->run_id);
                        $processor->handleEvent($run, $event);
                    }
                }
                return;
            }

            if (in_array($rpStatus, ['FAILED', 'CANCELLED', 'TIMED_OUT'], true)) {
                $run->refresh();
                if ($run->status !== 'failed') {
                    $processor->handleEvent($run, [
                        'schema_version' => 'screen3_stream_v1',
                        'event' => 'failed',
                        'run_id' => $run->run_id,
                        'consultation_id' => $run->consultation_id,
                        'event_id' => "{$run->run_id}:evt:9999",
                        'sequence' => max(1, (int) $run->last_sequence + 1),
                        'timestamp' => now()->toIso8601ZuluString(),
                        'intervention_index' => null,
                        'output_index' => null,
                        'status' => 'FAILED',
                        'failure' => [
                            'code' => "RUNPOD_{$rpStatus}",
                            'stage' => $run->current_stage ?? 'runpod',
                            'message' => (string) ($payload['error'] ?? "RunPod job ended with {$rpStatus}."),
                            'recoverable' => false,
                            'retryable' => true,
                            'partial_state' => null,
                        ],
                    ]);
                }
                return;
            }

            sleep(2);
        }

        // Deadline exceeded
        $client->cancel($run->external_job_id);
        $processor->handleEvent($run, [
            'schema_version' => 'screen3_stream_v1',
            'event' => 'failed',
            'run_id' => $run->run_id,
            'consultation_id' => $run->consultation_id,
            'event_id' => "{$run->run_id}:evt:9998",
            'sequence' => max(1, (int) $run->last_sequence + 1),
            'timestamp' => now()->toIso8601ZuluString(),
            'intervention_index' => null,
            'output_index' => null,
            'status' => 'FAILED',
            'failure' => [
                'code' => 'BACKEND_POLL_TIMEOUT',
                'stage' => $run->current_stage ?? 'polling',
                'message' => 'Screen 3 streaming exceeded backend polling timeout.',
                'recoverable' => false,
                'retryable' => true,
                'partial_state' => null,
            ],
        ]);
    }
}
```

### Step 12 & 15: Reconstructing Final Screen 3 JSON & Screen 5 Compatibility
- `completed.result` already contains the exact Screen 3 JSON (`involved_advisor_ids`, `advisor_reasonings`, `transcript`, `suggestion.interventions`, `decision_memory`, optional `human_escalation`).
- When reconstructing from DB rows for Screen 5 (`topic: "roadmap"`):
  - Query `ImpactIntervention` where `ai_status = 'approved'` (plus any `source = 'user'` interventions).
  - Load `outputs()->orderBy('order_index')` with `results()->orderBy('order_index')`.
  - Pass each intervention header + its 12 `{text, results}` outputs as `payload.sprints[{number: 1..12, output}]` to Screen 5 unchanged.

---

## E. Database Requirements

### 1. Are New Tables Mandatory?
**No — new tables are NOT strictly mandatory.** You can reuse your existing `ai_runs`, `impact_interventions`, `intervention_outputs`, and `intervention_output_results` tables by adding lightweight staging/tracking columns (`ai_run_id`, `stream_index`, `ai_status`, `source`).

However, adding one small event-deduplication table (`ai_run_stream_events`) — or storing `processed_event_ids` / `last_sequence` on `ai_runs` — is strongly recommended so retries and `/stream` + `/status` overlap checks remain strictly idempotent.

### 2. Recommended Schema Additions & Unique Constraints

| Table | Recommended Columns | Unique / Index Constraints |
|---|---|---|
| `ai_runs` | `run_id` (UUID), `external_job_id` (nullable string), `status` (`queued\|running\|completed\|failed\|cancelled`), `current_stage`, `progress_percent` (`0..100`), `last_sequence`, `partial_state` (JSON) | `UNIQUE(run_id)`, `INDEX(external_job_id)` |
| `impact_interventions` | `ai_run_id` (nullable FK), `stream_index` (nullable tinyInt), `source` (`ai\|user`, default `ai`), `ai_status` (`streaming_draft\|staged_complete\|approved\|superseded\|failed_draft`) | `UNIQUE(ai_run_id, stream_index)` (when `ai_run_id` is non-null) |
| `intervention_outputs` | `ai_run_id` (nullable FK), `order_index` (`0..11`), `sprint_number` (`1..12`), `revision` (default `1`), `ai_status` | `UNIQUE(intervention_id, order_index)` |
| `intervention_output_results` | `output_id` (FK), `order_index` (`0..2`), `text` | `UNIQUE(output_id, order_index)` |
| `ai_run_stream_events` *(optional, recommended)* | `ai_run_id`, `event_id`, `sequence`, `event_type`, `intervention_index`, `output_index`, `payload` | `UNIQUE(ai_run_id, event_id)` |

### 3. Promotion & Failure Lifecycle
- **During Streaming:** UI displays active `approved` + `user` interventions, OR if a `running` run exists, renders `streaming_draft`/`staged_complete` interventions in a provisional preview panel alongside existing `approved`/`user` interventions.
- **On `completed`:** Inside one `DB::transaction`, reconcile `completed.result`, mark previous `source='ai' AND ai_status='approved'` rows as `superseded`, and promote the current run's rows to `ai_status='approved'`. User-created rows (`source='user'`) are never touched.
- **On `failed` or Timeout:** Staged rows transition to `failed_draft` (not shown in active approved list; optionally shown in a "partial failed run" notice until dismissed/retried). Previously `approved` AI interventions and `user` interventions remain **100% preserved**.

---

## F. Frontend Integration

> **Important:** RunPod serverless streaming does **NOT** stream directly to the browser. RunPod credentials stay exclusively on the Laravel server. The Laravel worker polls RunPod `/stream/{job_id}` and persists incremental rows; the **frontend continues polling Laravel** (`GET /api/v1/impact-challenge/impact-map` or a dedicated `GET /api/v1/impact-challenge/impact-map/status`).

### 1. Polling Response States (Additive, Backward-Compatible)
Existing keys (`interventions`, `status`, etc.) can remain completely unchanged for completed runs, while adding a `streaming` block when an active or recently failed run exists:

#### State 1: Intervention Loading (`intervention_started` received, `0/12` outputs)
```json
{
  "run_status": "in_progress",
  "progress_percent": 75,
  "current_stage": "output_generation",
  "interventions": [
    {
      "id": 901,
      "source": "ai",
      "ai_status": "streaming_draft",
      "title": "بناء منظومة قياس الأثر لمتابعة انتظام الطلاب في مشروع النقل المدرسي التنموي",
      "confidence_level": "high",
      "impact_description": "ربط بيانات النقل المدرسي والحضور بخفض التسرب من التعليم الأساسي في القرى النائية",
      "reportable_value": "توثيق تقارير قياس الأثر الدورية لانتظام الطلاب المستفيدين من النقل المدرسي",
      "expected_outputs_count": 12,
      "completed_outputs_count": 0,
      "outputs": []
    }
  ]
}
```

#### State 2: Output Loading & Progressive Display (`4/12` outputs completed)
Render completed outputs `0..3` immediately with their `results[]`, and render `expected_outputs_count - completed_outputs_count` (`8`) skeleton/loading slots for outputs `4..11`.
```json
{
  "run_status": "in_progress",
  "progress_percent": 82,
  "current_stage": "output_generation",
  "interventions": [
    {
      "id": 901,
      "source": "ai",
      "ai_status": "streaming_draft",
      "title": "بناء منظومة قياس الأثر لمتابعة انتظام الطلاب في مشروع النقل المدرسي التنموي",
      "expected_outputs_count": 12,
      "completed_outputs_count": 4,
      "outputs": [
        {
          "order_index": 0,
          "sprint_number": 1,
          "text": "إعداد ورقة خط أساس تربط «مشروع النقل المدرسي التنموي»...",
          "results": [
            { "text": "توثقت نقطة البداية ومصادر البيانات اللازمة..." }
          ]
        }
      ]
    }
  ]
}
```

#### State 3: Failed / Partial Run
Show an actionable retry banner with the failure message while still showing previously approved & user-created interventions intact.
```json
{
  "run_status": "failed",
  "error": {
    "code": "STREAM_GENERATION_FAILED",
    "message": "تعذر إكمال توليد التدخلات. تم الحفاظ على تدخلاتك المعتمدة السابقة.",
    "retryable": true,
    "partial_state": {
      "interventions_started": 2,
      "interventions_completed": 1,
      "outputs_completed": 14
    }
  },
  "interventions": [
    "... previously approved and user-created interventions remain intact ..."
  ]
}
```

#### State 4: Final Success
`run_status` becomes `"completed"` (`progress_percent: 100`), and `interventions` returns the promoted `approved` interventions (plus any `user` interventions), matching the existing frontend contract so zero breaking UI changes are required if the frontend chooses not to render draft previews.

---

## G. Backward Compatibility

1. **Screen 3 Generate without streaming (`stream` omitted or `false`):**
   - Worker runs `handler(job)` -> `engine.consult(job_input)` and yields the exact legacy single Screen 3 response object.
2. **Screen 3 Regenerate (`kind: "regenerate"`):**
   - Worker ignores `stream: true` if passed and returns `{"involved_advisor_ids", "advisor_reasonings", "transcript", "suggestion": {"text", "results"}}`.
3. **Screen 5 (`topic: "roadmap"`):**
   - `completed.result.suggestion.interventions[]` preserves `title`, `confidence_level`, `impact_description`, `reportable_value`, and 12 `outputs[{text, results[{text}]}]`. Screen 5 input assumptions remain 100% valid.
4. **Advisor Selection (`advisory_match`), Knowledge (`knowledge_*`), Stakeholder (`stakeholder_*`):**
   - Completely untouched in business logic and response schemas.
5. **CRITICAL — Legacy RunPod `/status/{job_id}` & `/runsync` Envelope Adaptation:**
   - Because `handler.py` registers `stream_handler` as a Python **generator** with `"return_aggregate_stream": True`, RunPod wraps `output` on `/status/{job_id}` and `/runsync` as a **list**:
     - Before: `{"id": "...", "status": "COMPLETED", "output": { ...legacy_object... }}`
     - After:  `{"id": "...", "status": "COMPLETED", "output": [ { ...legacy_object... } ]}`
   - **Mandatory Backend Action:** Every Laravel service reading `/status/{job_id}` or `/runsync` for **any** non-streaming route on this shared RunPod endpoint (`advisory_match`, legacy `advisory_consultation`, Screen 5 `roadmap`, `knowledge_*`, `stakeholder_*`) MUST unwrap a single-element list via `RunPodClient::unwrapLegacyStatusOutput($response)`.

---

## H. Full Integration Examples

### 1. Initial Laravel Request (Frontend -> Laravel)
```http
POST /api/v1/impact-challenge/impact-map/analysis
Content-Type: application/json
Accept: application/json

{
  "social_problem": "ارتفاع معدلات التسرب من التعليم الأساسي في القرى النائية بسبب صعوبة المواصلات.",
  "impact_drivers": "النقل المدرسي الآمن، قياس الأثر، تنسيق البرامج التعليمية.",
  "association_scope": "القرى والمناطق النائية.",
  "stream": true
}
```

### 2. RunPod Submission (Laravel -> RunPod `/run`)
```http
POST https://api.runpod.ai/v2/{ENDPOINT_ID}/run
Authorization: Bearer {RUNPOD_API_KEY}
Content-Type: application/json

{
  "input": {
    "run_id": "9f1c2b3a-4e5d-6c7b-8a90-123456789abc",
    "consultation_id": 42,
    "type": "advisory_consultation",
    "topic": "interventions",
    "kind": "generate",
    "stream": true,
    "meta_advisor": { "slug": "AOS-META-01", "name": "المستشار الأعلى" },
    "payload": { "...": "..." }
  }
}
```

### 3. RunPod Job ID Response
```json
{
  "id": "b7c8d9e0-1234-4abc-9def-0123456789ab",
  "status": "IN_QUEUE"
}
```

### 4. First `intervention_started` (via `/stream/{job_id}`)
```json
{
  "id": "b7c8d9e0-1234-4abc-9def-0123456789ab",
  "status": "IN_PROGRESS",
  "stream": [
    {
      "output": {
        "schema_version": "screen3_stream_v1",
        "event": "intervention_started",
        "run_id": "9f1c2b3a-4e5d-6c7b-8a90-123456789abc",
        "consultation_id": 42,
        "event_id": "9f1c2b3a-4e5d-6c7b-8a90-123456789abc:evt:0009",
        "sequence": 9,
        "timestamp": "2026-11-23T09:05:45.221000Z",
        "intervention_index": 0,
        "output_index": null,
        "total_interventions": 2,
        "expected_outputs_count": 12,
        "progress_percent": 75,
        "intervention": {
          "title": "بناء منظومة قياس الأثر لمتابعة انتظام الطلاب في مشروع النقل المدرسي التنموي",
          "confidence_level": "high",
          "impact_description": "ربط بيانات النقل المدرسي والحضور بخفض التسرب من التعليم الأساسي في القرى النائية",
          "reportable_value": "توثيق تقارير قياس الأثر الدورية لانتظام الطلاب المستفيدين من النقل المدرسي"
        }
      }
    }
  ]
}
```

### 5. First `output_completed`
```json
{
  "output": {
    "schema_version": "screen3_stream_v1",
    "event": "output_completed",
    "run_id": "9f1c2b3a-4e5d-6c7b-8a90-123456789abc",
    "consultation_id": 42,
    "event_id": "9f1c2b3a-4e5d-6c7b-8a90-123456789abc:evt:0010",
    "sequence": 10,
    "timestamp": "2026-11-23T09:05:45.229400Z",
    "intervention_index": 0,
    "output_index": 0,
    "sprint_number": 1,
    "total_outputs": 12,
    "progress_percent": 76,
    "output": {
      "text": "إعداد ورقة خط أساس تربط «مشروع النقل المدرسي التنموي» بالمشكلة الاجتماعية والبيانات المتاحة ضمن «منظومة قياس الأثر»؛ إعداد سجل فجوات بيانات يوضح ما يتوافر وما يلزم استكماله لقياس أثر «مشروع النقل المدرسي التنموي».",
      "results": [
        { "text": "توثقت نقطة البداية ومصادر البيانات اللازمة لـ«منظومة قياس الأثر» وأصبحت قابلة للمراجعة." }
      ]
    }
  }
}
```

### 6. Subsequent `output_completed` (Index 1..11)
```json
{
  "output": {
    "schema_version": "screen3_stream_v1",
    "event": "output_completed",
    "run_id": "9f1c2b3a-4e5d-6c7b-8a90-123456789abc",
    "consultation_id": 42,
    "event_id": "9f1c2b3a-4e5d-6c7b-8a90-123456789abc:evt:0011",
    "sequence": 11,
    "timestamp": "2026-11-23T09:05:45.235000Z",
    "intervention_index": 0,
    "output_index": 1,
    "sprint_number": 2,
    "total_outputs": 12,
    "progress_percent": 77,
    "output": {
      "text": "إعداد قاموس مؤشرات يوضح تعريف كل مؤشر ومصدره وطريقة التحقق منه ضمن «منظومة قياس الأثر»؛ إعداد أسئلة تقييم تربط مخرجات «مشروع النقل المدرسي التنموي» بالنتائج التي تستهدفها الجمعية.",
      "results": [
        { "text": "اعتمدت أسئلة القياس وقاموس المؤشرات الخاصة بـ«منظومة قياس الأثر» وربطت بالبرامج القائمة." }
      ]
    }
  }
}
```

### 7. `intervention_completed`
```json
{
  "output": {
    "schema_version": "screen3_stream_v1",
    "event": "intervention_completed",
    "run_id": "9f1c2b3a-4e5d-6c7b-8a90-123456789abc",
    "consultation_id": 42,
    "event_id": "9f1c2b3a-4e5d-6c7b-8a90-123456789abc:evt:0022",
    "sequence": 22,
    "timestamp": "2026-11-23T09:05:45.320000Z",
    "intervention_index": 0,
    "output_index": null,
    "total_interventions": 2,
    "outputs_count": 12,
    "replaced_output_indices": [],
    "progress_percent": 85,
    "intervention": {
      "title": "بناء منظومة قياس الأثر لمتابعة انتظام الطلاب في مشروع النقل المدرسي التنموي",
      "confidence_level": "high",
      "impact_description": "ربط بيانات النقل المدرسي والحضور بخفض التسرب من التعليم الأساسي في القرى النائية",
      "reportable_value": "توثيق تقارير قياس الأثر الدورية لانتظام الطلاب المستفيدين من النقل المدرسي",
      "outputs": [ "... 12 output objects ..." ]
    }
  }
}
```

### 8. Final `completed`
```json
{
  "output": {
    "schema_version": "screen3_stream_v1",
    "event": "completed",
    "run_id": "9f1c2b3a-4e5d-6c7b-8a90-123456789abc",
    "consultation_id": 42,
    "event_id": "9f1c2b3a-4e5d-6c7b-8a90-123456789abc:evt:0039",
    "sequence": 39,
    "timestamp": "2026-11-23T09:05:46.100000Z",
    "intervention_index": null,
    "output_index": null,
    "status": "COMPLETED",
    "progress_percent": 100,
    "summary": {
      "interventions_count": 2,
      "outputs_per_intervention": [12, 12],
      "total_outputs": 24,
      "non_fatal_errors_count": 0,
      "replaced_outputs_count": 0
    },
    "result": {
      "involved_advisor_ids": ["AOS-SP-08", "AOS-SP-13"],
      "advisor_reasonings": [
        { "advisor_id": "AOS-SP-08", "reasoning": "..." },
        { "advisor_id": "AOS-SP-13", "reasoning": "..." }
      ],
      "transcript": [
        { "sequence": 1, "from": "meta_advisor", "message": "..." }
      ],
      "suggestion": {
        "interventions": [ "... 2 interventions, 12 outputs each ..." ]
      },
      "decision_memory": {
        "status": "APPROVED WITH CONDITIONS",
        "issue": "...",
        "decision": "...",
        "outcome": "التدخلات مقترحة ولم تعتمدها الجمعية أو تنفذها بعد."
      }
    }
  }
}
```

### 9. Failed Generation After Partial Output
```json
{
  "output": {
    "schema_version": "screen3_stream_v1",
    "event": "failed",
    "run_id": "9f1c2b3a-4e5d-6c7b-8a90-123456789abc",
    "consultation_id": 42,
    "event_id": "9f1c2b3a-4e5d-6c7b-8a90-123456789abc:evt:0025",
    "sequence": 25,
    "timestamp": "2026-11-23T09:05:45.900000Z",
    "intervention_index": 1,
    "output_index": 2,
    "status": "FAILED",
    "failure": {
      "code": "STREAM_GENERATION_FAILED",
      "stage": "output_generation",
      "message": "Simulated mid-stream failure",
      "recoverable": false,
      "retryable": true,
      "partial_state": {
        "interventions_started": 2,
        "interventions_completed": 1,
        "outputs_completed": 14
      }
    }
  }
}
```

### 10. Final Frontend Response (`GET /api/v1/impact-challenge/impact-map`)
```json
{
  "status": "completed",
  "progress_percent": 100,
  "involved_advisor_ids": ["AOS-SP-08", "AOS-SP-13"],
  "interventions": [
    {
      "id": 901,
      "source": "ai",
      "ai_status": "approved",
      "title": "بناء منظومة قياس الأثر لمتابعة انتظام الطلاب في مشروع النقل المدرسي التنموي",
      "confidence_level": "high",
      "impact_description": "ربط بيانات النقل المدرسي والحضور بخفض التسرب من التعليم الأساسي في القرى النائية",
      "reportable_value": "توثيق تقارير قياس الأثر الدورية لانتظام الطلاب المستفيدين من النقل المدرسي",
      "outputs": [ "... 12 ordered outputs, each with results[] ..." ]
    },
    {
      "id": 902,
      "source": "ai",
      "ai_status": "approved",
      "title": "تنسيق التكامل التشغيلي بين مشروع النقل المدرسي وبرنامج الحقيبة والزي المدرسي",
      "confidence_level": "medium",
      "impact_description": "...",
      "reportable_value": "...",
      "outputs": [ "... 12 ordered outputs, each with results[] ..." ]
    }
  ]
}
```

### 11. Complete Working cURL Example for RunPod Testing
```bash
# 1) Submit Screen 3 streaming job
JOB_JSON=$(curl -sS -X POST "https://api.runpod.ai/v2/${RUNPOD_ENDPOINT_ID}/run" \
  -H "Authorization: Bearer ${RUNPOD_API_KEY}" \
  -H "Content-Type: application/json" \
  -d '{
    "input": {
      "run_id": "9f1c2b3a-4e5d-6c7b-8a90-123456789abc",
      "consultation_id": 42,
      "type": "advisory_consultation",
      "topic": "interventions",
      "kind": "generate",
      "stream": true,
      "meta_advisor": { "slug": "AOS-META-01", "name": "المستشار الأعلى" },
      "payload": {
        "organization": { "name": "جمعية تمكين الأجيال الأهلية", "sector": "غير ربحي" },
        "programs": [
          {
            "name": "مشروع النقل المدرسي التنموي",
            "type": "project",
            "description": "تأمين حافلات لنقل 120 طالب من القرى إلى المدارس."
          }
        ],
        "advisors": [
          { "slug": "AOS-SP-08", "name": "مستشار التخطيط الاستراتيجي" },
          { "slug": "AOS-SP-13", "name": "مستشار المحافظ والبرامج والمشاريع" }
        ],
        "track": { "id": 1, "name": "الأثر الاجتماعي", "code": "social_impact", "primary_indicator": "Impact Depth" },
        "goal": {
          "statement": "زيادة معدل إتمام التعليم الأساسي للأطفال في المناطق النائية بنسبة 20% خلال عامين.",
          "social_problem": "ارتفاع معدلات التسرب من التعليم الأساسي في القرى النائية."
        },
        "impact_map": {
          "social_problem": "ارتفاع معدلات التسرب من التعليم الأساسي في القرى النائية.",
          "impact_drivers": "النقل المدرسي الآمن، قياس الأثر.",
          "association_scope": "القرى والمناطق النائية."
        }
      }
    }
  }')

echo "$JOB_JSON"
JOB_ID=$(echo "$JOB_JSON" | python3 -c "import sys,json; print(json.load(sys.stdin)['id'])")

# 2) Poll incremental stream events
curl -sS "https://api.runpod.ai/v2/${RUNPOD_ENDPOINT_ID}/stream/${JOB_ID}" \
  -H "Authorization: Bearer ${RUNPOD_API_KEY}"

# 3) Check final aggregated status (or legacy single-item array for non-streaming calls)
curl -sS "https://api.runpod.ai/v2/${RUNPOD_ENDPOINT_ID}/status/${JOB_ID}" \
  -H "Authorization: Bearer ${RUNPOD_API_KEY}"
```

---

## I. Backend Acceptance Checklist

Run through every check before enabling Screen 3 streaming in production:

- [ ] **Progressive arrival:** During an active run, Laravel receives and persists `intervention_started` and `output_completed` chunks from `/stream/{job_id}` **before** RunPod `/status/{job_id}` reaches `COMPLETED`.
- [ ] **Exact output count & ordering:** Every completed intervention has **exactly 12** outputs ordered `0..11` (`sprint_number 1..12`).
- [ ] **Valid results on every output:** Every persisted output has non-empty `text` and `1..3` `results[]` items with non-empty `text`.
- [ ] **Zero duplicate events/outputs:** Replaying `/stream` + `/status` events with the same `event_id` produces zero duplicate `impact_interventions`, `intervention_outputs`, or `intervention_output_results` rows.
- [ ] **Contract parity:** The finalized Screen 3 payload matches the existing Screen 3 contract (`involved_advisor_ids`, `advisor_reasonings`, `transcript`, `suggestion.interventions`, `decision_memory`, optional `human_escalation`).
- [ ] **Failed run isolation:** Simulating a mid-stream `failed` event (after partial outputs) preserves all previously `approved` AI interventions and all `user`-created interventions untouched.
- [ ] **Screen 5 compatibility:** Submitting a streamed Screen 3 intervention + its 12 outputs to Screen 5 (`topic: "roadmap"`, `kind: "generate"`) succeeds without any schema conversion errors.
- [ ] **Error, timeout, and legacy unwrapping:** `non_fatal_error` logs cleanly without failing the run; `failed` and backend timeouts transition the `ai_runs` row cleanly; legacy non-streaming `/status/{job_id}` routes (`advisory_match`, `stream: false`, `regenerate`, `knowledge_*`, `stakeholder_*`) unwrap `[result]` cleanly via `unwrapLegacyStatusOutput()`.
