# ATHAR OS — Screen 5 Progressive Streaming Laravel Backend Handover Guide

**Target Audience:** Laravel Backend Developer  
**AI Worker Repository:** `da03bod-cpu/athar-qwen-training`  
**Stream Schema Version:** `screen5_stream_v1`  
**Roadmap Engine Version:** `screen5-v9-stable-two-kpi-hotfixes-2026-10-22`

> **Important Status Note:** The AI worker changes in this repository are implemented and tested with local RunPod SDK simulation/stubs. **Your Laravel backend codebase is NOT modified automatically** — this guide specifies every change required on the Laravel side, including **proposed** database migrations and staging tables.

---

## 1. Existing vs. New Integration Overview

### How Screen 5 Works Today (Legacy Polling)
1. Laravel posts `{ "input": { "type": "advisory_consultation", "topic": "roadmap", "kind": "generate", "payload": ... } }` to RunPod `/run`.
2. Laravel polls `/status/{job_id}` until `status === "COMPLETED"`.
3. Because `handler.py` uses RunPod `return_aggregate_stream: True`, non-streaming `/status/{job_id}` returns `output: [ <legacy_screen5_envelope> ]` (a 1-element array wrapping the legacy JSON object) or a single object depending on endpoint configuration — always unwrap list outputs safely when `is_array($output) && array_is_list($output) && isset($output[0])`.

### How Progressive Streaming Works (`screen5_stream_v1`)
1. Laravel posts the **exact same payload**, adding `"stream": true`, `"run_id": "<uuid>"`, and `"consultation_id": "<id>"` to `input`.
2. Laravel stores `runpod_job_id`, `run_id`, and `consultation_id` in staging/tracking state.
3. Laravel polls RunPod **`/stream/{job_id}`** on a short interval (e.g. `250ms–500ms`) in a Queue Job.
4. On every poll, `/stream/{job_id}` returns `{"status": "IN_PROGRESS" | "COMPLETED" | "FAILED", "stream": [ {"output": { ...event... }}, ... ]}`.
5. Laravel validates each event, deduplicates by `event_id` (`"{run_id}:{sequence}"`), and updates **staging** records immediately so the UI shows:
   - Sprint 1 header -> Task 1 -> Task 2 -> Task 3 -> Indicator 1 -> Indicator 2 -> Indicator 3 -> Sprint 1 complete -> ... while later tasks/indicators/sprints are still generating.
6. Only when `event === "completed"` arrives does Laravel promote the staged roadmap in a single atomic DB transaction (preserving previously approved/user-edited records up to that commit point).
7. On `event === "failed"`, Laravel discards staging data and leaves existing approved Screen 5 data intact.

---

## 2. Backward Compatibility, Unchanged Routes & Migration Strategy

- **Opt-in Flag:** `"stream": true` is **optional**. Omitting `stream` or setting `"stream": false` runs legacy `consult_roadmap()` unchanged.
- **Unchanged Routes & Topics:**
  - `kind: "regenerate"` (`target: "sprint"` or `"sprint_indicator"`) always executes synchronously via legacy `_regenerate`, even if `stream: true` is sent.
  - `advisory_match`, `knowledge_*`, and `stakeholder_*` routes are untouched.
  - Screen 3 streaming (`topic: "interventions"`, `screen3_stream_v1`) continues to operate independently.
- **Rollout Toggle:** Wrap Screen 5 streaming in `config('services.athar_ai.screen5_stream_enabled', false)` so you can toggle instantly back to legacy `/status/{job_id}` without redeploying the AI worker.

---

## 3. Exact Copy-Paste JSON Request Examples

### 3.1 Screen 5 Generate (Streaming Enabled)
```json
{
  "input": {
    "type": "advisory_consultation",
    "topic": "roadmap",
    "kind": "generate",
    "stream": true,
    "run_id": "9f1c2b3a-5555-4444-8888-1234567890ab",
    "consultation_id": 501,
    "meta_advisor": {
      "slug": "AOS-META-01",
      "name": "المستشار الأعلى لخارطة الطريق"
    },
    "payload": {
      "consultation_id": 501,
      "advisors": [
        { "slug": "AOS-SP-08", "title": "مستشار التخطيط الاستراتيجي" },
        { "slug": "AOS-SP-13", "title": "مستشار المحافظ والبرامج والمشاريع" }
      ],
      "organization": {
        "name": "جمعية تمكين الأجيال الأهلية",
        "type": "جمعية أهلية",
        "sector": "غير ربحي"
      },
      "programs": [],
      "track": { "name": "التمكين التعليمي" },
      "goal": { "text": "رفع انتظام حضور الطلبة بنسبة 25% خلال عام واحد." },
      "impact_map": { "challenge": "انقطاع الطلبة عن الدراسة بسبب ضعف النقل." },
      "intervention": { "id": 12, "title": "حوكمة تشغيل النقل المدرسي" },
      "sprints": [
        {
          "number": 1,
          "output": {
            "text": "إعداد قائمة تحقق الجاهزية التشغيلية للمشروع.",
            "results": ["قائمة تحقق الجاهزية معتمدة"]
          }
        }
      ]
    }
  }
}
```
*(Full 12-sprint example: [`test_payloads/screen5_streaming_generate.json`](../test_payloads/screen5_streaming_generate.json).)*

### 3.2 Screen 5 Generate (Streaming Disabled — Legacy)
Remove `"stream": true` or set `"stream": false`. Identical `payload`.

### 3.3 Screen 5 Regenerate (Unchanged Synchronous Contract)
```json
{
  "input": {
    "type": "advisory_consultation",
    "topic": "roadmap",
    "kind": "regenerate",
    "reason": "المؤشر لا يقيس وثيقة النطاق الفعلية",
    "meta_advisor": { "slug": "AOS-META-01" },
    "payload": {
      "target": "sprint_indicator",
      "indicator": { "name": "نسبة الإنجاز العام", "unit": "percent", "target": 100 },
      "other_indicators": ["عدد الرحلات اليومية المنجزة"],
      "advisors": [{ "slug": "AOS-SP-08", "title": "مستشار التخطيط الاستراتيجي" }],
      "sprint": {
        "number": 1,
        "title": "تهيئة قائمة تحقق الجاهزية",
        "description": "تنفيذ ومراجعة خطوات الجاهزية الميدانية خلال خمسة أيام عمل.",
        "output": { "text": "قائمة تحقق الجاهزية", "results": [] },
        "tasks": ["مهمة ١", "مهمة ٢", "مهمة ٣"]
      }
    }
  }
}
```

---

## 4. Complete Event Schema & Ordering Semantics (`screen5_stream_v1`)

Every chunk contains:
- `schema_version` (`string`, `"screen5_stream_v1"`)
- `event` (`string`)
- `run_id` (`string`)
- `consultation_id` (`string`)
- `event_id` (`string`, `"{run_id}:{sequence}"`)
- `sequence` (`int`, `>= 1`, monotonic)
- `timestamp` (`string`, UTC ISO-8601 `...Z`)
- `sprint_number` (`int|null`, 1-based `1..12` when sprint-scoped)

### Indexing & Ordering Guarantees
- `sprint_number`: **1-based** (`1..12`), emitted in ascending sprint order.
- `task_index`: **0-based** (`0..4`). `task_completed` for task `i` is always emitted **after** `sprint_header_completed` and **before** task `i+1`.
- `indicator_index`: **0-based** (`0..4`). `indicator_completed` for indicator `i` is emitted **after** tasks and **before** indicator `i+1`.
- **Replacement Events:**
  - `task_replaced` (`reason`: `"collision_repair"` | `"retry_update"`): Updates an already-emitted `task_index` in `sprint_number`. Never insert a duplicate row; perform upsert by `(run_id, sprint_number, task_index)`.
  - `indicator_replaced` (`reason`: `"retry_update"`): Updates an already-emitted `indicator_index` in `sprint_number` by `(run_id, sprint_number, indicator_index)`.
  - `sprint_replaced` (`reason`: `"collision_repair"` | `"retry_update"`): Replaces the authoritative sprint payload (and syncs its tasks/indicators array) if a previously completed sprint changed during batch retry or collision repair.
- **No `is_approved` field:** AI events NEVER send `is_approved`. Laravel owns approval state exclusively.
- **No top-level `error` field:** Errors use `"failure": {"code": ..., "message": ..., "retryable": ...}`.

### Event Type Reference

| Event | Key Payload Fields | Backend Action |
|---|---|---|
| `progress` | `stage`, `progress_percent`, `total_sprints`, `completed_sprints?` | Update UI progress indicator. |
| `sprint_started` | `sprint: {"number": int}` | Create provisional staging sprint row `(run_id, sprint_number)`. |
| `sprint_header_completed` | `title`, `description` | Upsert staging sprint title & description (`status = 'streaming_header'`). |
| `task_completed` | `task_index`, `task: {"text", "planned_percent"}` | Upsert staging task `(run_id, sprint_number, task_index)`. |
| `indicator_completed` | `indicator_index`, `indicator: {"name", "unit", "target"}`, `recovery_code?` | Upsert staging indicator `(run_id, sprint_number, indicator_index)`. |
| `task_replaced` | `task_index`, `task`, `reason` | Overwrite staging task at `(run_id, sprint_number, task_index)`. |
| `indicator_replaced` | `indicator_index`, `indicator`, `reason` | Overwrite staging indicator at `(run_id, sprint_number, indicator_index)`. |
| `sprint_completed` | `sprint` (full sprint object) | Sync staging sprint tasks/indicators & mark `status = 'staged_complete'`. |
| `sprint_replaced` | `sprint` (full sprint object), `reason` | Atomically overwrite staged sprint & replace any removed trailing tasks/indicators (`task_index >= count(tasks)`). |
| `non_fatal_error` | `failure: {"code", "message", "retryable": true}` | Log warning cleanly; **continue polling `/stream/{job_id}`** — worker is retrying or isolating batch. |
| `failed` | `status: "FAILED"`, `failure: {"code", "message", "retryable", "partial_discarded": true}` | Mark `run_id` failed, discard staging rows, preserve existing approved data, stop polling. |
| `completed` | `progress_percent: 100`, `result` (full legacy Screen 5 envelope) | Reconstruct/verify final payload, promote staging -> production atomically, stop polling. |

---

## 5. Proposed Database Schema & Staging Tables (Laravel Migration Proposal)

> **Proposal Notice:** These tables/columns represent a recommended Laravel schema extension so in-flight streaming updates never corrupt approved Screen 5 records. Adapt table names to your existing schema.

```php
Schema::create('roadmap_stream_runs', function (Blueprint $table) {
    $table->id();
    $table->string('run_id', 64)->unique();
    $table->unsignedBigInteger('consultation_id')->index();
    $table->string('runpod_job_id', 128)->nullable()->index();
    $table->string('schema_version', 32)->default('screen5_stream_v1');
    $table->enum('status', ['pending', 'streaming', 'completed', 'failed', 'cancelled'])->default('pending');
    $table->unsignedTinyInteger('progress_percent')->default(0);
    $table->unsignedInteger('last_sequence')->default(0);
    $table->json('final_result')->nullable();
    $table->json('failure_payload')->nullable();
    $table->timestamps();
});

Schema::create('roadmap_stream_events', function (Blueprint $table) {
    $table->id();
    $table->string('run_id', 64);
    $table->string('event_id', 96);
    $table->unsignedInteger('sequence');
    $table->string('event_type', 40);
    $table->unsignedTinyInteger('sprint_number')->nullable();
    $table->json('payload');
    $table->timestamp('created_at')->useCurrent();

    $table->unique(['run_id', 'event_id']);
    $table->index(['run_id', 'sequence']);
});

Schema::create('roadmap_staging_sprints', function (Blueprint $table) {
    $table->id();
    $table->string('run_id', 64);
    $table->unsignedBigInteger('consultation_id')->index();
    $table->unsignedTinyInteger('sprint_number');
    $table->string('title', 160)->nullable();
    $table->text('description')->nullable();
    $table->string('status', 32)->default('started');
    $table->timestamps();

    $table->unique(['run_id', 'sprint_number']);
});

Schema::create('roadmap_staging_tasks', function (Blueprint $table) {
    $table->id();
    $table->string('run_id', 64);
    $table->unsignedTinyInteger('sprint_number');
    $table->unsignedTinyInteger('task_index');
    $table->text('text');
    $table->unsignedTinyInteger('planned_percent')->default(100);
    $table->string('last_reason', 40)->nullable();
    $table->timestamps();

    $table->unique(['run_id', 'sprint_number', 'task_index']);
});

Schema::create('roadmap_staging_indicators', function (Blueprint $table) {
    $table->id();
    $table->string('run_id', 64);
    $table->unsignedTinyInteger('sprint_number');
    $table->unsignedTinyInteger('indicator_index');
    $table->string('name', 200);
    $table->string('unit', 16);
    $table->decimal('target', 14, 4);
    $table->string('recovery_code', 48)->nullable();
    $table->string('last_reason', 40)->nullable();
    $table->timestamps();

    $table->unique(['run_id', 'sprint_number', 'indicator_index']);
});
```

---

## 6. Laravel Implementation Guide (PHP Examples)

### 6.1 Submitting `/run` & Dispatching Poll Job

```php
<?php

namespace App\Services\AtharAi;

use App\Jobs\PollScreen5StreamJob;
use Illuminate\Support\Facades\Http;
use Illuminate\Support\Str;

class Screen5StreamDispatcher
{
    public function start(int $consultationId, array $screen5Payload, array $metaAdvisor): string
    {
        $runId = (string) Str::uuid();

        DB::table('roadmap_stream_runs')->insert([
            'run_id' => $runId,
            'consultation_id' => $consultationId,
            'status' => 'pending',
            'created_at' => now(),
            'updated_at' => now(),
        ]);

        $response = Http::withToken(config('services.runpod.api_key'))
            ->timeout(20)
            ->post(config('services.runpod.endpoint_url') . '/run', [
                'input' => [
                    'type' => 'advisory_consultation',
                    'topic' => 'roadmap',
                    'kind' => 'generate',
                    'stream' => true,
                    'run_id' => $runId,
                    'consultation_id' => $consultationId,
                    'meta_advisor' => $metaAdvisor,
                    'payload' => $screen5Payload,
                ],
            ])
            ->throw()
            ->json();

        $jobId = (string) $response['id'];

        DB::table('roadmap_stream_runs')
            ->where('run_id', $runId)
            ->update([
                'runpod_job_id' => $jobId,
                'status' => 'streaming',
                'updated_at' => now(),
            ]);

        PollScreen5StreamJob::dispatch($runId, $jobId, $consultationId);

        return $runId;
    }
}
```

### 6.2 Polling `/stream/{job_id}`, Deduplicating & Applying Events

```php
<?php

namespace App\Services\AtharAi;

use Illuminate\Support\Facades\DB;
use Illuminate\Support\Facades\Http;
use Illuminate\Support\Facades\Log;

class Screen5StreamProcessor
{
    public function pollLoop(string $runId, string $jobId, int $consultationId, int $maxSeconds = 600): void
    {
        $deadline = microtime(true) + $maxSeconds;

        while (microtime(true) < $deadline) {
            if ($this->isCancelled($runId)) {
                $this->cancelRunPodJob($jobId);
                return;
            }

            $data = Http::withToken(config('services.runpod.api_key'))
                ->timeout(30)
                ->get(config('services.runpod.endpoint_url') . "/stream/{$jobId}")
                ->throw()
                ->json();

            foreach ($data['stream'] ?? [] as $chunk) {
                $evt = $chunk['output'] ?? $chunk;
                if (!is_array($evt) || ($evt['schema_version'] ?? null) !== 'screen5_stream_v1') {
                    continue;
                }
                if ($this->ingestEvent($runId, $consultationId, $evt)) {
                    return; // Terminal completed or failed reached
                }
            }

            $rpStatus = $data['status'] ?? '';
            if (in_array($rpStatus, ['FAILED', 'CANCELLED', 'TIMED_OUT'], true)) {
                $this->markFailed($runId, 'RUNPOD_TERMINAL_' . $rpStatus, 'RunPod stream terminated without completed event.');
                return;
            }

            if ($rpStatus === 'COMPLETED') {
                // Edge fallback: fetch /status/{job_id} if final completed chunk wasn't delivered on /stream
                $this->reconcileFromStatus($runId, $jobId, $consultationId);
                return;
            }

            usleep(350_000); // 350ms poll interval
        }

        $this->markFailed($runId, 'LARAVEL_STREAM_TIMEOUT', 'Exceeded Screen 5 streaming poll deadline.');
    }

    /** Returns true when a terminal event (completed or failed) was handled. */
    public function ingestEvent(string $runId, int $consultationId, array $evt): bool
    {
        $eventId = (string) ($evt['event_id'] ?? '');
        $seq = (int) ($evt['sequence'] ?? 0);
        $type = (string) ($evt['event'] ?? '');
        $sprintNum = isset($evt['sprint_number']) ? (int) $evt['sprint_number'] : null;

        if ($eventId === '' || $seq < 1 || $type === '') {
            return false;
        }

        return DB::transaction(function () use ($runId, $consultationId, $evt, $eventId, $seq, $type, $sprintNum): bool {
            // Idempotent event insert (deduplicates repeated RunPod /stream poll items)
            $inserted = DB::table('roadmap_stream_events')->insertOrIgnore([
                'run_id' => $runId,
                'event_id' => $eventId,
                'sequence' => $seq,
                'event_type' => $type,
                'sprint_number' => $sprintNum,
                'payload' => json_encode($evt, JSON_UNESCAPED_UNICODE),
            ]);

            if ($inserted === 0) {
                return in_array($type, ['completed', 'failed'], true);
            }

            DB::table('roadmap_stream_runs')
                ->where('run_id', $runId)
                ->update([
                    'last_sequence' => DB::raw("GREATEST(last_sequence, {$seq})"),
                    'updated_at' => now(),
                ]);

            match ($type) {
                'progress' => DB::table('roadmap_stream_runs')->where('run_id', $runId)->update([
                    'progress_percent' => (int) ($evt['progress_percent'] ?? 0),
                ]),
                'sprint_started' => DB::table('roadmap_staging_sprints')->updateOrInsert(
                    ['run_id' => $runId, 'sprint_number' => $sprintNum],
                    ['consultation_id' => $consultationId, 'status' => 'started', 'updated_at' => now(), 'created_at' => now()]
                ),
                'sprint_header_completed' => DB::table('roadmap_staging_sprints')->updateOrInsert(
                    ['run_id' => $runId, 'sprint_number' => $sprintNum],
                    [
                        'consultation_id' => $consultationId,
                        'title' => (string) $evt['title'],
                        'description' => (string) $evt['description'],
                        'status' => 'header_completed',
                        'updated_at' => now(),
                    ]
                ),
                'task_completed', 'task_replaced' => DB::table('roadmap_staging_tasks')->updateOrInsert(
                    ['run_id' => $runId, 'sprint_number' => $sprintNum, 'task_index' => (int) $evt['task_index']],
                    [
                        'text' => (string) $evt['task']['text'],
                        'planned_percent' => (int) ($evt['task']['planned_percent'] ?? 100),
                        'last_reason' => $evt['reason'] ?? null,
                        'updated_at' => now(),
                        'created_at' => now(),
                    ]
                ),
                'indicator_completed', 'indicator_replaced' => DB::table('roadmap_staging_indicators')->updateOrInsert(
                    ['run_id' => $runId, 'sprint_number' => $sprintNum, 'indicator_index' => (int) $evt['indicator_index']],
                    [
                        'name' => (string) $evt['indicator']['name'],
                        'unit' => (string) $evt['indicator']['unit'],
                        'target' => $evt['indicator']['target'],
                        'recovery_code' => $evt['recovery_code'] ?? null,
                        'last_reason' => $evt['reason'] ?? null,
                        'updated_at' => now(),
                        'created_at' => now(),
                    ]
                ),
                'sprint_completed', 'sprint_replaced' => $this->syncFullStagingSprint($runId, $consultationId, $evt['sprint'], $evt['reason'] ?? null),
                'non_fatal_error' => Log::warning('Screen 5 stream retry', ['run_id' => $runId, 'failure' => $evt['failure'] ?? []]),
                'completed' => $this->promoteCompletedRoadmap($runId, $consultationId, $evt['result']),
                'failed' => $this->discardStagingAndFail($runId, $evt['failure'] ?? []),
                default => null,
            };

            return in_array($type, ['completed', 'failed'], true);
        });
    }

    private function syncFullStagingSprint(string $runId, int $consultationId, array $sprint, ?string $reason): void
    {
        $n = (int) $sprint['number'];
        DB::table('roadmap_staging_sprints')->updateOrInsert(
            ['run_id' => $runId, 'sprint_number' => $n],
            [
                'consultation_id' => $consultationId,
                'title' => (string) $sprint['title'],
                'description' => (string) $sprint['description'],
                'status' => 'staged_complete',
                'updated_at' => now(),
            ]
        );

        foreach ($sprint['tasks'] as $idx => $task) {
            DB::table('roadmap_staging_tasks')->updateOrInsert(
                ['run_id' => $runId, 'sprint_number' => $n, 'task_index' => $idx],
                [
                    'text' => (string) $task['text'],
                    'planned_percent' => (int) ($task['planned_percent'] ?? 100),
                    'last_reason' => $reason,
                    'updated_at' => now(),
                    'created_at' => now(),
                ]
            );
        }
        // Remove any orphaned higher-index task if collision repair returned fewer tasks (e.g. 3 instead of 4)
        DB::table('roadmap_staging_tasks')
            ->where('run_id', $runId)->where('sprint_number', $n)
            ->where('task_index', '>=', count($sprint['tasks']))
            ->delete();

        foreach ($sprint['indicators'] as $idx => $ind) {
            DB::table('roadmap_staging_indicators')->updateOrInsert(
                ['run_id' => $runId, 'sprint_number' => $n, 'indicator_index' => $idx],
                [
                    'name' => (string) $ind['name'],
                    'unit' => (string) $ind['unit'],
                    'target' => $ind['target'],
                    'last_reason' => $reason,
                    'updated_at' => now(),
                    'created_at' => now(),
                ]
            );
        }
        DB::table('roadmap_staging_indicators')
            ->where('run_id', $runId)->where('sprint_number', $n)
            ->where('indicator_index', '>=', count($sprint['indicators']))
            ->delete();
    }

    private function promoteCompletedRoadmap(string $runId, int $consultationId, array $result): void
    {
        // IMPORTANT:
        // 1. Validate $result['suggestion']['sprints'] count matches requested sprints.
        // 2. Preserve existing user-created/approved sprints & tasks according to your Screen 5 domain rules.
        // 3. NEVER set is_approved = true from AI output.
        // 4. Persist involved_advisor_ids, advisor_reasonings, transcript, and suggestion atomically.
        DB::table('roadmap_stream_runs')
            ->where('run_id', $runId)
            ->update([
                'status' => 'completed',
                'progress_percent' => 100,
                'final_result' => json_encode($result, JSON_UNESCAPED_UNICODE),
                'updated_at' => now(),
            ]);
    }

    private function discardStagingAndFail(string $runId, array $failure): void
    {
        DB::table('roadmap_staging_tasks')->where('run_id', $runId)->delete();
        DB::table('roadmap_staging_indicators')->where('run_id', $runId)->delete();
        DB::table('roadmap_staging_sprints')->where('run_id', $runId)->delete();
        DB::table('roadmap_stream_runs')
            ->where('run_id', $runId)
            ->update([
                'status' => 'failed',
                'failure_payload' => json_encode($failure, JSON_UNESCAPED_UNICODE),
                'updated_at' => now(),
            ]);
    }
}
```

### 6.3 Reconciling Aggregated `/status/{job_id}` Output (Fallback & Legacy Calls)

When calling `/status/{job_id}`:
```php
$output = $statusResponse['output'] ?? null;
// If non-streaming request was sent to stream_handler (return_aggregate_stream=true),
// RunPod returns [$legacyResult] as a 1-element indexed array.
if (is_array($output) && array_is_list($output) && isset($output[0]['suggestion'])) {
    $legacyResult = $output[0];
}
// If streaming request completed, $output is a list of all screen5_stream_v1 events:
// find the event where ($evt['event'] ?? null) === 'completed' and extract $evt['result'].
```

---

## 7. Protecting Approved / User-Created Records, Approvals & Screen 3 Compatibility

1. **Preserving Previously Approved Sprints Until Completion:** All incremental events write exclusively to staging tables (`roadmap_staging_*`). Production sprint/task/indicator tables are only updated inside `promoteCompletedRoadmap()` when `completed` arrives. Any failure or cancellation leaves prior approved data completely untouched.
2. **Preserving User-Created Records:** During atomic promotion in Laravel, merge/skip user-created (`origin = 'user'`) rows or custom-edited approved sprints rather than performing an indiscriminate `truncate`/`delete`.
3. **Never Trusting `is_approved` From AI:** Neither `sprint_completed` nor `completed.result` includes `is_approved`. Always set/preserve `is_approved` from Laravel business state.
4. **Screen 3 & Screen 5 Coexistence:** Dispatch stream polling handlers by `schema_version` (`"screen3_stream_v1"` vs `"screen5_stream_v1"`) so both screens share the RunPod `/run` + `/stream/{job_id}` transport client without schema collisions.
5. **Cancellation:** When a user cancels in the UI, mark `roadmap_stream_runs.status = 'cancelled'` and call RunPod `POST /cancel/{job_id}` so the worker's `StoppingCriteria` aborts GPU decoding cleanly.
6. **Observability:** Log `run_id`, `consultation_id`, `runpod_job_id`, `sequence`, `sprint_number`, `recovery_code`, and total duration on completion/failure.
