from __future__ import annotations

import copy
import json
import sys
import threading
import time
import types
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _ensure_ml_stubs() -> None:
    """Provide lightweight ML stubs locally when GPU packages are absent."""
    if "torch" not in sys.modules:
        class _CudaOutOfMemoryError(Exception):
            pass

        torch_mod = types.ModuleType("torch")
        torch_mod.cuda = types.SimpleNamespace(
            OutOfMemoryError=_CudaOutOfMemoryError,
            is_available=lambda: False,
        )

        class _NullCtx:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        torch_mod.inference_mode = lambda: _NullCtx()
        sys.modules["torch"] = torch_mod

    if "peft" not in sys.modules:
        peft_mod = types.ModuleType("peft")

        class _PeftModel:
            pass

        peft_mod.PeftModel = _PeftModel
        sys.modules["peft"] = peft_mod

    if "transformers" not in sys.modules:
        import queue

        tr_mod = types.ModuleType("transformers")

        class _LogitsProcessor:
            pass

        class _LogitsProcessorList(list):
            pass

        class _StoppingCriteria:
            pass

        class _StoppingCriteriaList(list):
            pass

        class _TextIteratorStreamer:
            def __init__(self, tokenizer, skip_prompt=True, skip_special_tokens=True, **kwargs):
                self.tokenizer = tokenizer
                self.skip_prompt = skip_prompt
                self.skip_special_tokens = skip_special_tokens
                self.text_queue: queue.Queue[str | None] = queue.Queue()

            def put(self, value) -> None:
                # Support both string token chunks (from fake models in tests)
                # and tensor/list IDs via tokenizer.decode.
                if isinstance(value, str):
                    self.text_queue.put(value)
                elif hasattr(self.tokenizer, "decode"):
                    self.text_queue.put(self.tokenizer.decode(value, skip_special_tokens=self.skip_special_tokens))

            def end(self) -> None:
                self.text_queue.put(None)

            def __iter__(self):
                return self

            def __next__(self) -> str:
                item = self.text_queue.get()
                if item is None:
                    raise StopIteration
                return item

        class _Dummy:
            pass

        tr_mod.AutoModelForCausalLM = _Dummy
        tr_mod.AutoTokenizer = _Dummy
        tr_mod.BitsAndBytesConfig = _Dummy
        tr_mod.LogitsProcessor = _LogitsProcessor
        tr_mod.LogitsProcessorList = _LogitsProcessorList
        tr_mod.StoppingCriteria = _StoppingCriteria
        tr_mod.StoppingCriteriaList = _StoppingCriteriaList
        tr_mod.TextIteratorStreamer = _TextIteratorStreamer
        sys.modules["transformers"] = tr_mod


_ensure_ml_stubs()

from runpod.serverless.modules import rp_job  # noqa: E402

import handler  # noqa: E402
import handler_advisory_council as council_mod  # noqa: E402
import handler_roadmap  # noqa: E402


def _run_coro(coro):
    """Drive an async coroutine without creating a Proactor socketpair in sandbox."""
    result = None
    while True:
        try:
            yielded = coro.send(result)
            result = yielded
        except StopIteration as stop:
            return stop.value


def _load_screen5_payload(*, stream: bool = True, sprints_count: int = 12) -> dict:
    raw = json.loads(
        (REPO_ROOT / "test_payloads" / "screen5_streaming_generate.json").read_text(encoding="utf-8")
    )
    req = copy.deepcopy(raw["input"])
    req["stream"] = stream
    if sprints_count < 12:
        req["payload"]["sprints"] = req["payload"]["sprints"][:sprints_count]
    return req


def _arabic_sprint_block(num: int, *, duplicate_tasks_of: int | None = None) -> str:
    task_base = duplicate_tasks_of if duplicate_tasks_of is not None else num
    # Distinct domain verbs per sprint so _check_recent_history passes easily.
    verbs = [
        "حصر وفحص عناصر المسارات الميدانية",
        "صياغة وإعداد محضر المراجعة التشغيلية",
        "مقارنة وتصنيف تقارير الجودة الأسبوعية",
        "توزيع وتنسيق جداول المناوبات الميدانية",
        "تطبيق وتوثيق دليل التشغيل اليومي",
        "تسجيل ومتابعة رحلات النقل المنفذة",
        "تدقيق وأرشفة شواهد السلامة الميدانية",
        "تحديث ومعالجة سجل البلاغات الطارئة",
        "تحليل ومراجعة نسب الالتزام الزمني",
        "تصميم واعتماد خطة تحسين المسارات",
        "توحيد وتقييم معايير الاستدامة الدورية",
        "تجميع وتسليم ملف الأدلة الختامي",
    ]
    focus = verbs[(task_base - 1) % len(verbs)]
    return "\n".join([
        f"BEGIN_SPRINT|{num}",
        f"TITLE|إعداد وتنفيذ مخرج السبرينت رقم {num} الميداني",
        f"DESCRIPTION|تنفيذ أعمال السبرينت رقم {num} لفريق الجمعية وفق خطة {focus} خلال خمسة أيام عمل.",
        f"TASK|{focus} — الخطوة الأولى للسبرينت رقم {task_base} وتحديد المتطلبات",
        f"TASK|{focus} — الخطوة الثانية للسبرينت رقم {task_base} وتنفيذ المراجعة الداخلية",
        f"TASK|{focus} — الخطوة الثالثة للسبرينت رقم {task_base} وتوثيق الاعتماد الميداني",
        f"INDICATOR|عدد ملفات التوثيق المنجزة للسبرينت رقم {num}|number|1",
        f"INDICATOR|نسبة إنجاز بنود العمل المخططة في السبرينت رقم {num}|percent|100",
        f"INDICATOR|عدد سجلات التحقق المعتمدة في السبرينت رقم {num}|number|2",
        "END_SPRINT",
    ])


class _FakeCouncil:
    """Configurable council double supporting both _generate and _generate_stream."""

    def __init__(
        self,
        *,
        batch_script_fn=None,
        regen_script_fn=None,
        chunk_delay_s: float = 0.0,
        partial_chunks: bool = True,
    ) -> None:
        self.registry_by_model_id = {
            "AOS-SP-08": {"prompt_file": "sp08.md"},
            "AOS-SP-13": {"prompt_file": "sp13.md"},
        }
        self._batch_script_fn = batch_script_fn
        self._regen_script_fn = regen_script_fn
        self._chunk_delay_s = chunk_delay_s
        self._partial_chunks = partial_chunks
        self.specialist_calls = 0
        self.meta_calls = 0
        self.meta_stream_calls = 0
        self.repair_calls = 0
        self.trace_events: list[tuple[str, int | str]] = []
        self._model_lock = threading.RLock()

    def _load_prompt(self, path: Path) -> str:
        return f"SYSTEM_PROMPT:{path.name}"

    def _resolve_meta_advisor(self, req: dict) -> dict:
        slug = (req.get("meta_advisor") or {}).get("slug") or "AOS-META-01"
        return {"slug": slug, "prompt": f"META_DNA:{slug}"}

    def _default_batch_text(self, task_dict: dict) -> str:
        rows = task_dict.get("sprints_to_write", [])
        blocks = [_arabic_sprint_block(row["number"]) for row in rows]
        blocks.append("META_MESSAGE|توصية المجلس باستمرار التنفيذ المرحلي المتوازن بين جميع السبرينتات.")
        return "\n".join(blocks)

    def _build_batch_text(self, user_prompt: str, call_count: int) -> str:
        task_dict = json.loads(user_prompt)
        if "collision_diagnostic" in task_dict:
            self.repair_calls += 1
            num = task_dict["sprint_to_rewrite"]["number"]
            if self._batch_script_fn is not None:
                res = self._batch_script_fn("repair", task_dict, call_count)
                if res is not None:
                    return res
            return "\n".join([
                f"TASK|تنفيذ عملية إعادة هيكلة مستقلة لمهام السبرينت {num} الميدانية",
                f"TASK|مراجعة وثائق ومخرجات السبرينت {num} غير المتكررة مع الفريق",
                f"TASK|اعتماد التقرير الميداني الخاص بالسبرينت {num} وأرشفته رسميًا",
                f"META_MESSAGE|تمت إعادة صياغة مهام السبرينت {num} لعدم تكرار المهام السابقة.",
            ])
        if self._batch_script_fn is not None:
            res = self._batch_script_fn("batch", task_dict, call_count)
            if res is not None:
                return res
        return self._default_batch_text(task_dict)

    def _generate(self, adapter: str, system: str, user_prompt: str, max_tokens: int, **kwargs) -> str:
        if adapter == "specialist":
            self.specialist_calls += 1
            task_dict = json.loads(user_prompt)
            advisor_id = task_dict.get("advisor_id", "AOS-SP-08")
            return (
                f"REASONING|التحليل المهني من المستشار يؤكد أهمية ضبط الجاهزية الميدانية ({advisor_id}).\n"
                f"RECOMMENDATION|التركيز على توثيق المخرجات الأسبوعية خطوة بخطوة وفق المسارات."
            )
        self.meta_calls += 1
        task_dict = json.loads(user_prompt)
        if self._regen_script_fn is not None and "sprints_to_write" not in task_dict and "collision_diagnostic" not in task_dict:
            return self._regen_script_fn(task_dict)
        return self._build_batch_text(user_prompt, self.meta_calls)

    def _generate_stream(self, adapter: str, system: str, user_prompt: str, max_tokens: int, **kwargs):
        assert adapter == "meta"
        self.meta_stream_calls += 1
        call_idx = self.meta_stream_calls
        text = self._build_batch_text(user_prompt, call_idx)
        # Emit line-by-line (or split mid-line to exercise partial chunk buffering)
        lines = text.splitlines(keepends=True)
        for line_idx, line in enumerate(lines):
            self.trace_events.append(("generate_line", f"{call_idx}:{line.strip()[:28]}"))
            if self._chunk_delay_s > 0:
                time.sleep(self._chunk_delay_s)
            if self._partial_chunks and len(line) > 10:
                mid = len(line) // 2
                yield line[:mid]
                yield line[mid:]
            else:
                yield line


def _validate_screen5_event_envelope(evt: dict, expected_run_id: str | None = None) -> None:
    assert evt["schema_version"] == "screen5_stream_v1"
    assert evt["event"] in handler_roadmap.SCREEN5_STREAM_EVENT_TYPES
    assert isinstance(evt["run_id"], str) and evt["run_id"]
    if expected_run_id:
        assert evt["run_id"] == expected_run_id
    assert evt["consultation_id"]
    assert evt["event_id"] == f"{evt['run_id']}:{evt['sequence']}"
    assert isinstance(evt["sequence"], int) and evt["sequence"] >= 1
    assert isinstance(evt["timestamp"], str) and evt["timestamp"].endswith("Z")
    assert "sprint_number" in evt
    assert "error" not in evt, f"RunPod chunk must not have top-level error key: {evt}"


def test_instrumented_real_incremental_execution_order() -> None:
    """Verify Task 1 emits before Task 2 is generated, Indicator 1 before Indicator 2, Sprint 1 before Sprint 12."""
    timeline: list[tuple[str, str]] = []

    class _InstrumentedCouncil(_FakeCouncil):
        def _generate_stream(self, adapter, system, user_prompt, max_tokens, **kwargs):
            self.meta_stream_calls += 1
            task_dict = json.loads(user_prompt)
            rows = task_dict["sprints_to_write"]
            for row in rows:
                num = row["number"]
                block_lines = (_arabic_sprint_block(num) + "\n").splitlines(keepends=True)
                t_count = 0
                i_count = 0
                for raw_line in block_lines:
                    stripped = raw_line.strip()
                    if stripped.startswith("TASK|"):
                        t_count += 1
                        timeline.append(("generate_task", f"S{num}:T{t_count}"))
                    elif stripped.startswith("INDICATOR|"):
                        i_count += 1
                        timeline.append(("generate_indicator", f"S{num}:I{i_count}"))
                    elif stripped == "END_SPRINT":
                        timeline.append(("generate_sprint_end", f"S{num}"))
                    # Split across partial chunks including Arabic multibyte slice
                    mid = max(1, len(raw_line) // 2)
                    yield raw_line[:mid]
                    yield raw_line[mid:]
            yield "META_MESSAGE|توصية المجلس بالاستمرار المنتظم عبر الأسابيع المعتمدة."

    req = _load_screen5_payload(stream=True, sprints_count=12)
    council = _InstrumentedCouncil()

    events = []
    for evt in handler_roadmap.consult_roadmap_stream(council, req):
        events.append(evt)
        etype = evt["event"]
        if etype == "task_completed":
            timeline.append(("yield_task", f"S{evt['sprint_number']}:T{evt['task_index'] + 1}"))
        elif etype == "indicator_completed":
            timeline.append(("yield_indicator", f"S{evt['sprint_number']}:I{evt['indicator_index'] + 1}"))
        elif etype == "sprint_completed":
            timeline.append(("yield_sprint", f"S{evt['sprint_number']}"))

    # Exact intra-sprint causal proof: yield_task(1) precedes generate_task(2)!
    assert timeline.index(("yield_task", "S1:T1")) < timeline.index(("generate_task", "S1:T2"))
    assert timeline.index(("yield_task", "S1:T2")) < timeline.index(("generate_task", "S1:T3"))
    assert timeline.index(("yield_indicator", "S1:I1")) < timeline.index(("generate_indicator", "S1:I2"))
    assert timeline.index(("yield_indicator", "S1:I2")) < timeline.index(("generate_indicator", "S1:I3"))

    # Exact inter-sprint causal proof: Sprint 1 finishes BEFORE Sprint 12 starts/finishes!
    assert timeline.index(("yield_sprint", "S1")) < timeline.index(("generate_task", "S12:T1"))
    assert timeline.index(("yield_sprint", "S1")) < timeline.index(("yield_sprint", "S12"))

    # Zero extra model calls beyond standard V9 (2 specialists + 6 pairs = 8 calls)
    assert council.specialist_calls == 2
    assert council.meta_stream_calls == 6
    assert council.meta_calls == 0

    assert events[-1]["event"] == "completed"
    assert len(events[-1]["result"]["suggestion"]["sprints"]) == 12


def test_real_engine_generate_stream_threading_and_cancellation() -> None:
    """Exercise AtharCouncilEngine._generate_stream with TextIteratorStreamer and early close cancellation."""
    engine = council_mod.AtharCouncilEngine.__new__(council_mod.AtharCouncilEngine)
    engine.model_lock = threading.RLock()
    engine._forbidden_token_ids = lambda regex: []

    class _FakeTensor(list):
        def to(self, device):
            return self

    class _FakeTokenizer:
        eos_token_id = 2
        pad_token_id = 0

        def __call__(self, text, **kwargs):
            return {"input_ids": _FakeTensor([1, 2, 3])}

        def decode(self, ids, skip_special_tokens=True):
            return "".join(str(x) for x in ids)

    class _FakeParam:
        device = "cpu"

    stop_observed = threading.Event()

    class _FakeModel:
        def set_adapter(self, name):
            self.active_adapter = name

        def parameters(self):
            return iter([_FakeParam()])

        def generate(self, **kwargs):
            streamer = kwargs["streamer"]
            stopping = kwargs.get("stopping_criteria") or []
            for idx in range(1, 20):
                if any(crit(None, None) for crit in stopping):
                    stop_observed.set()
                    break
                streamer.put(f"BEGIN_SPRINT|{idx}\n" if idx == 1 else f"TASK|مهمة رقم {idx}\n")
                time.sleep(0.005)
            streamer.end()

    engine.tokenizer = _FakeTokenizer()
    engine.model = _FakeModel()
    engine._render_chat = lambda s, u: f"{s}\n{u}"

    stream = engine._generate_stream("meta", "SYS", "USER", 256)
    first_chunk = next(stream)
    assert "BEGIN_SPRINT|1" in first_chunk
    stream.close()  # Trigger GeneratorExit -> cancel_event -> worker join + lock release

    # Worker thread exited and released model_lock cleanly
    assert stop_observed.is_set()
    acquired = engine.model_lock.acquire(blocking=False)
    assert acquired is True
    engine.model_lock.release()


def test_real_engine_generate_stream_error_propagation() -> None:
    """Ensure exceptions inside background model.generate thread surface cleanly instead of hanging."""
    engine = council_mod.AtharCouncilEngine.__new__(council_mod.AtharCouncilEngine)
    engine.model_lock = threading.RLock()
    engine._render_chat = lambda s, u: f"{s}\n{u}"

    class _FakeTensor(list):
        def to(self, device):
            return self

    class _FakeTokenizer:
        eos_token_id = 2
        pad_token_id = 0

        def __call__(self, text, **kwargs):
            return {"input_ids": _FakeTensor([1, 2, 3])}

    class _FakeParam:
        device = "cpu"

    class _BoomModel:
        def set_adapter(self, name):
            pass

        def parameters(self):
            return iter([_FakeParam()])

        def generate(self, **kwargs):
            kwargs["streamer"].put("BEGIN_SPRINT|1\n")
            raise RuntimeError("Simulated CUDA generation error")

    engine.tokenizer = _FakeTokenizer()
    engine.model = _BoomModel()

    gen = engine._generate_stream("meta", "SYS", "USER", 128)
    assert next(gen) == "BEGIN_SPRINT|1\n"
    try:
        next(gen)
        raise AssertionError("Expected RuntimeError from worker thread")
    except RuntimeError as exc:
        assert "Simulated CUDA generation error" in str(exc)

    assert engine.model_lock.acquire(blocking=False)
    engine.model_lock.release()


def test_incremental_parser_think_fences_fullwidth_and_validation() -> None:
    """Validate <think> blocks spanning chunks, markdown fences, ｜ normalization, and strict errors."""
    rows = [{"number": 1, "output": {"text": "وثيقة نطاق العمل التنفيذية"}}]
    parser = handler_roadmap._IncrementalRoadmapParser([1], {1: rows[0]}, {"organization": {}, "goal": {}})

    stream_text = (
        "<thi" + "nk>تحليل داخلي طويل\n"
        "IGNORED|line\n"
        "</th" + "ink>\n"
        "```text\n"
        "BEGIN_SPRINT｜1\n"
        "* TITLE｜إعداد وثيقة النطاق للمشروع\n"
        "• DESCRIPTION｜صياغة وتوثيق نطاق العمل الميداني للجمعية خلال خمسة أيام\n"
        "- TASK｜جمع وتحليل متطلبات أصحاب المصلحة الميدانيين\n"
        'TASK｜صياغة بنود "وثيقة النطاق" التنفيذية المعتمدة|80\n'
        "TASK｜مراجعة الوثيقة واعتماد النسخة النهائية|100\n"
        "INDICATOR｜عدد وثائق نطاق العمل المعتمدة｜number｜1\n"
        "INDICATOR｜نسبة التغطية لمكونات النطاق في الوثيقة｜percent｜95\n"
        "INDICATOR｜عدد ملاحظات المراجعة المعالجة｜number｜3\n"
        "END_SPRINT\n"
        "```\n"
        "META_MESSAGE｜الخطة التنفيذية جاهزة وتبدأ بتحديد النطاق بوضوح."
    )

    actions = []
    # Feed in tiny 3-char chunks to stress partial <think> / UTF-8 / line boundaries
    for pos in range(0, len(stream_text), 3):
        actions.extend(parser.feed(stream_text[pos:pos + 3]))
    trailing, sprints, note = parser.finish()
    actions.extend(trailing)

    event_names = [a[0] for a in actions]
    assert event_names == [
        "sprint_started",
        "sprint_header_completed",
        "task_completed",
        "task_completed",
        "task_completed",
        "indicator_completed",
        "indicator_completed",
        "indicator_completed",
        "sprint_parsed",
    ]
    assert sprints[0]["tasks"][1]["planned_percent"] == 80
    assert '"وثيقة النطاق"' in sprints[0]["tasks"][1]["text"]
    assert "التنفيذية" in note

    # Corrupted Hangul script must fail immediately on that line, never emitting it
    bad_parser = handler_roadmap._IncrementalRoadmapParser([1], {1: rows[0]}, {})
    bad_parser.feed("BEGIN_SPRINT|1\nTITLE|عنوان عربي سليم\nDESCRIPTION|وصف عربي سليم للعمل الأسبوعي\n")
    try:
        bad_parser.feed("TASK|خطوة بها نص كوري 한국어 غير مسموح\n")
        raise AssertionError("Expected RoadmapError on non-Arabic script")
    except handler_roadmap.RoadmapError:
        pass


def test_inline_advisor_kpi_recovery() -> None:
    """Advisor-directed indicator on an assigned deliverable output is recovered before indicator_completed."""
    def _script(kind, task_dict, call_count):
        if kind != "batch":
            return None
        rows = task_dict["sprints_to_write"]
        blocks = []
        for row in rows:
            num = row["number"]
            if num == 1:
                blocks.append("\n".join([
                    "BEGIN_SPRINT|1",
                    "TITLE|تجهيز قائمة تحقق الجاهزية للمشروع",
                    "DESCRIPTION|مراجعة جاهزية الفريق والمركبات وتوثيق المعايير المعتمدة.",
                    "TASK|إعداد بنود قائمة تحقق الجاهزية الميدانية المعتمدة",
                    "TASK|توزيع قائمة التحقق على مسؤولي التشغيل في الفروع",
                    "TASK|توثيق نتائج الجاهزية في السجل التشغيلي المعتمد",
                    # Advisor-directed indicator triggered for recovery from output text:
                    "INDICATOR|عدد التوصيات المقدمة من المستشارين خلال الأسبوع|number|2",
                    "INDICATOR|نسبة بنود الفحص المستكملة ميدانيًا|percent|100",
                    "INDICATOR|عدد سجلات الجاهزية المعتمدة|number|1",
                    "END_SPRINT",
                ]))
            else:
                blocks.append(_arabic_sprint_block(num))
        blocks.append("META_MESSAGE|توصية المجلس بتثبيت الجاهزية قبل بدء المسارات.")
        return "\n".join(blocks)

    req = _load_screen5_payload(stream=True, sprints_count=2)
    council = _FakeCouncil(batch_script_fn=_script)
    events = list(handler_roadmap.consult_roadmap_stream(council, req))

    ind_evts = [e for e in events if e["event"] == "indicator_completed" and e["sprint_number"] == 1]
    assert len(ind_evts) == 3
    assert ind_evts[0].get("recovery_code") == "ADVISOR_KPI_RECOVERED"
    assert "المستشار" not in ind_evts[0]["indicator"]["name"]
    assert ind_evts[0]["indicator"]["name"] == "عدد قوائم التحقق من الجاهزية المستكملة والموثقة"
    assert events[-1]["event"] == "completed"


def test_task_collision_repair_emits_task_replaced_and_sprint_completed() -> None:
    """Collision on Sprint 2 is deferred past streamer close, repaired via _repair_colliding_tasks, and emitted."""
    def _script(kind, task_dict, call_count):
        if kind != "batch":
            return None
        # Make Sprint 2 copy Sprint 1's tasks identically -> triggers _check_recent_history collision!
        return "\n".join([
            _arabic_sprint_block(1),
            _arabic_sprint_block(2, duplicate_tasks_of=1),
            "META_MESSAGE|توصية المجلس بمراعاة التدرج في المهام.",
        ])

    req = _load_screen5_payload(stream=True, sprints_count=2)
    council = _FakeCouncil(batch_script_fn=_script)
    events = list(handler_roadmap.consult_roadmap_stream(council, req))

    event_types = [e["event"] for e in events]
    assert "task_replaced" in event_types
    replaced = [e for e in events if e["event"] == "task_replaced"]
    assert all(e["sprint_number"] == 2 and e["reason"] == "collision_repair" for e in replaced)

    # Sprint 1 must have emitted sprint_completed BEFORE repair ran on Sprint 2
    s1_done_idx = next(i for i, e in enumerate(events) if e["event"] == "sprint_completed" and e["sprint_number"] == 1)
    first_replace_idx = next(i for i, e in enumerate(events) if e["event"] == "task_replaced")
    s2_done_idx = next(i for i, e in enumerate(events) if e["event"] == "sprint_completed" and e["sprint_number"] == 2)
    assert s1_done_idx < first_replace_idx < s2_done_idx

    final_sprints = events[-1]["result"]["suggestion"]["sprints"]
    assert "إعادة هيكلة مستقلة" in final_sprints[1]["tasks"][0]["text"]
    assert council.repair_calls == 1


def test_retry_and_split_updates_via_indicator_and_sprint_replaced() -> None:
    """Attempt 1 failing mid-Sprint 2 triggers non_fatal_error + replacement events without duplicates."""
    def _script(kind, task_dict, call_count):
        if kind != "batch":
            return None
        rows = task_dict["sprints_to_write"]
        if call_count == 1:
            # Sprint 1 succeeds completely (with target 9 that changes on retry);
            # Sprint 2 emits invalid weak indicator mid-sprint
            return "\n".join([
                _arabic_sprint_block(1).replace("|number|1", "|number|9"),
                "\n".join([
                    "BEGIN_SPRINT|2",
                    "TITLE|توثيق سجل الملاحظات الأولي",
                    "DESCRIPTION|متابعة ملاحظات المسارات الميدانية في الموعد المحدد.",
                    "TASK|رصد الملاحظات التشغيلية الأولية في الميدان",
                    "TASK|تصنيف ملاحظات السائقين والمشرفين حسب الأولوية",
                    "TASK|اعتماد سجل الملاحظات الأسبوعي للإدارة",
                    "INDICATOR|التوصيات المؤجلة|number|2",  # invalid weak indicator!
                ]),
            ])
        # Second attempt succeeds cleanly
        return "\n".join([_arabic_sprint_block(r["number"]) for r in rows] + [
            "META_MESSAGE|توصية المجلس بالمتابعة المنتظمة."
        ])

    req = _load_screen5_payload(stream=True, sprints_count=2)
    council = _FakeCouncil(batch_script_fn=_script)
    events = list(handler_roadmap.consult_roadmap_stream(council, req))

    non_fatals = [e for e in events if e["event"] == "non_fatal_error"]
    assert len(non_fatals) == 1
    assert non_fatals[0]["failure"]["retryable"] is True
    assert "error" not in non_fatals[0]

    assert any(e["event"] == "indicator_replaced" and e["sprint_number"] == 1 for e in events)
    assert any(e["event"] == "sprint_replaced" and e["sprint_number"] == 1 for e in events)

    # Retry updates already-emitted tasks of Sprint 2 via task_replaced rather than duplicate task_completed
    s2_task0 = [
        e for e in events
        if e["sprint_number"] == 2 and e.get("task_index") == 0 and e["event"] in ("task_completed", "task_replaced")
    ]
    assert s2_task0[0]["event"] == "task_completed"
    if len(s2_task0) > 1:
        assert all(x["event"] == "task_replaced" for x in s2_task0[1:])

    assert events[-1]["event"] == "completed"
    assert len(events[-1]["result"]["suggestion"]["sprints"]) == 2


def test_parity_with_legacy_consult_roadmap_and_no_streaming_fields() -> None:
    """Streaming completed.result must match legacy consult_roadmap() structurally with zero stream metadata."""
    req_legacy = _load_screen5_payload(stream=False, sprints_count=4)
    req_stream = _load_screen5_payload(stream=True, sprints_count=4)

    legacy_council = _FakeCouncil()
    stream_council = _FakeCouncil()

    legacy_out = handler_roadmap.consult_roadmap(legacy_council, req_legacy)
    stream_events = list(handler_roadmap.consult_roadmap_stream(stream_council, req_stream))

    assert stream_events[-1]["event"] == "completed"
    stream_out = stream_events[-1]["result"]
    assert stream_out == legacy_out

    for sprint in stream_out["suggestion"]["sprints"]:
        assert "is_approved" not in sprint
        assert "run_id" not in sprint
        assert "event_id" not in sprint
        assert "sequence" not in sprint


def test_terminal_failure_never_emits_completed() -> None:
    """Exhausted sprint failure emits failed (with partial_discarded=True) and never completed."""
    def _always_bad(kind, task_dict, call_count):
        return "BEGIN_SPRINT|1\nTITLE|한국어 invalid\nEND_SPRINT\nMETA_MESSAGE|خطأ"

    req = _load_screen5_payload(stream=True, sprints_count=1)
    council = _FakeCouncil(batch_script_fn=_always_bad)
    events = list(handler_roadmap.consult_roadmap_stream(council, req))

    assert events[-1]["event"] == "failed"
    assert events[-1]["status"] == "FAILED"
    assert events[-1]["failure"]["partial_discarded"] is True
    assert "error" not in events[-1]
    assert all(e["event"] != "completed" for e in events)


def test_runpod_transport_and_latency_metrics() -> None:
    """End-to-end rp_job.handle_job stream transport test with simulated 10ms line streaming latency."""
    req = _load_screen5_payload(stream=True, sprints_count=12)
    fake_council = _FakeCouncil(chunk_delay_s=0.01, partial_chunks=True)

    runpod_job = {
        "id": "rp-job-screen5-001",
        "input": req,
    }

    captured_chunks: list[tuple[float, dict]] = []
    sent_results: list[tuple[float, dict, bool]] = []

    async def _fake_stream_result(session, job_data, job):
        raw_out = job_data["output"]
        payload = json.loads(raw_out) if isinstance(raw_out, str) else raw_out
        captured_chunks.append((time.perf_counter(), copy.deepcopy(payload)))

    async def _fake_send_result(session, job_data, job, is_stream=False):
        sent_results.append((time.perf_counter(), copy.deepcopy(job_data), is_stream))

    config = {"handler": handler.stream_handler, "return_aggregate_stream": True}
    t0 = time.perf_counter()
    with (
        patch.object(handler, "ensure_council_engine", return_value=fake_council),
        patch.object(rp_job, "stream_result", side_effect=_fake_stream_result),
        patch.object(rp_job, "send_result", side_effect=_fake_send_result),
    ):
        _run_coro(rp_job.handle_job(Mock(), config, runpod_job))
    t_end = time.perf_counter()

    assert len(sent_results) == 1
    assert len(captured_chunks) > 50

    prev_seq = 0
    for _, evt in captured_chunks:
        _validate_screen5_event_envelope(evt, expected_run_id=req["run_id"])
        assert evt["sequence"] > prev_seq
        prev_seq = evt["sequence"]

    def _first_time(predicate):
        for ts, evt in captured_chunks:
            if predicate(evt):
                return ts - t0
        raise AssertionError("Expected event not found")

    t_progress = _first_time(lambda e: e["event"] == "progress")
    t_s1_start = _first_time(lambda e: e["event"] == "sprint_started" and e["sprint_number"] == 1)
    t_s1_t1 = _first_time(lambda e: e["event"] == "task_completed" and e["sprint_number"] == 1 and e["task_index"] == 0)
    t_s1_i1 = _first_time(lambda e: e["event"] == "indicator_completed" and e["sprint_number"] == 1 and e["indicator_index"] == 0)
    t_s1_done = _first_time(lambda e: e["event"] == "sprint_completed" and e["sprint_number"] == 1)
    t_total = t_end - t0

    assert t_progress <= t_s1_start <= t_s1_t1 < t_s1_i1 < t_s1_done < t_total

    # Compare against non-streaming total latency under same simulated line delay
    ns_council = _FakeCouncil(chunk_delay_s=0.01, partial_chunks=True)

    def _ns_generate(adapter, system, user_prompt, max_tokens, **kwargs):
        if adapter == "meta" and "collision_diagnostic" not in user_prompt:
            # Consume the exact same number of timed lines as streaming
            return "".join(ns_council._generate_stream(adapter, system, user_prompt, max_tokens, **kwargs))
        return _FakeCouncil._generate(ns_council, adapter, system, user_prompt, max_tokens, **kwargs)

    ns_council._generate = _ns_generate
    ns_req = _load_screen5_payload(stream=False, sprints_count=12)
    t_ns_0 = time.perf_counter()
    ns_out = handler_roadmap.consult_roadmap(ns_council, ns_req)
    t_ns_total = time.perf_counter() - t_ns_0

    assert ns_out == captured_chunks[-1][1]["result"]
    assert fake_council.specialist_calls == ns_council.specialist_calls == 2
    assert fake_council.meta_stream_calls == ns_council.meta_stream_calls == 6

    metrics = {
        "time_to_first_progress_ms": round(t_progress * 1000, 2),
        "time_to_sprint1_started_ms": round(t_s1_start * 1000, 2),
        "time_to_sprint1_task1_ms": round(t_s1_t1 * 1000, 2),
        "time_to_sprint1_indicator1_ms": round(t_s1_i1 * 1000, 2),
        "time_to_sprint1_completed_ms": round(t_s1_done * 1000, 2),
        "total_streaming_completion_ms": round(t_total * 1000, 2),
        "non_streaming_total_ms": round(t_ns_total * 1000, 2),
        "overhead_vs_non_streaming_ms": round((t_total - t_ns_total) * 1000, 2),
        "total_stream_events": len(captured_chunks),
        "extra_llm_calls": 0,
    }
    print(f"SCREEN5_TIMING_METRICS={json.dumps(metrics)}")


def test_screen5_regressions_non_streaming_regen_preflight_and_routing() -> None:
    """Ensure non-streaming generate, regenerate (indicator + sprint tasks), preflight, and error fallback work."""
    fake_council = _FakeCouncil()

    # 1. Preflight exposes stream capability while preserving legacy keys
    pre = handler.handler({"input": {"type": "advisory_consultation", "topic": "roadmap", "preflight": True}})
    assert pre["status"] == "advisory_consultation_preflight_ok"
    assert pre["response_contract"] == "athar_screen5_roadmap_v1"
    assert pre["stream_supported"] is True
    assert pre["stream_schema_version"] == "screen5_stream_v1"

    with patch.object(handler, "ensure_council_engine", return_value=fake_council):
        # 2. Non-streaming generate through stream_handler returns single legacy dict
        ns_req = _load_screen5_payload(stream=False, sprints_count=2)
        ns_chunks = list(handler.stream_handler({"input": ns_req}))
        assert len(ns_chunks) == 1
        assert len(ns_chunks[0]["suggestion"]["sprints"]) == 2

        # 3. Regenerate sprint_indicator even with stream=True keeps legacy non-streaming behavior
        def _regen_ind(task_dict):
            return (
                "INDICATOR|عدد سجلات الفحص المحدثة ميدانيًا|number|4\n"
                "META_MESSAGE|مؤشر جديد يقيس مخرجات السبرينت بدقة."
            )

        fake_council._regen_script_fn = _regen_ind
        regen_ind_req = {
            "type": "advisory_consultation",
            "topic": "roadmap",
            "kind": "regenerate",
            "stream": True,
            "reason": "مؤشر غير واضح",
            "payload": {
                "advisors": [{"slug": "AOS-SP-08", "title": "استراتيجي"}],
                "target": "sprint_indicator",
                "indicator": {"name": "نسبة الإنجاز العام", "unit": "percent", "target": 100},
                "other_indicators": ["عدد الرحلات اليومية المنجزة"],
                "sprint": {
                    "number": 1,
                    "title": "تهيئة قائمة تحقق الجاهزية للمشروع",
                    "description": "تنفيذ ومراجعة خطوات الجاهزية الميدانية خلال الأسبوع الأول.",
                    "output": {"text": "قائمة تحقق الجاهزية", "results": []},
                    "tasks": [{"text": "مهمة ١"}, {"text": "مهمة ٢"}, {"text": "مهمة ٣"}],
                    "indicators": [{"name": "نسبة الإنجاز العام", "unit": "percent", "target": 100}],
                },
            },
        }
        ind_chunks = list(handler.stream_handler({"input": regen_ind_req}))
        assert len(ind_chunks) == 1
        assert ind_chunks[0]["suggestion"]["name"] == "عدد سجلات الفحص المحدثة ميدانيًا"

        # 4. Regenerate sprint tasks
        def _regen_tasks(task_dict):
            return "\n".join([
                "TASK|حصر وتحديث قائمة المركبات الميدانية العاملة",
                "TASK|إعداد جدول الفحص الأسبوعي مع المشرفين",
                "TASK|توثيق تقارير السلامة الميدانية المعتمدة",
                "META_MESSAGE|تم تحديث المهام بنجاح وبوضوح تشغيلي.",
            ])

        fake_council._regen_script_fn = _regen_tasks
        regen_task_req = copy.deepcopy(regen_ind_req)
        regen_task_req["reason"] = "تحديث المهام"
        regen_task_req["payload"]["target"] = "sprint"
        regen_task_req["payload"]["tasks"] = ["حصر المركبات القديمة", "مراجعة خط السير", "إعداد التقرير"]
        task_chunks = list(handler.stream_handler({"input": regen_task_req}))
        assert len(task_chunks) == 1
        assert len(task_chunks[0]["suggestion"]["tasks"]) == 3

        # 5. Streaming engine crash yields screen5_stream_v1 failed event and never invokes Screen 3 logger
        log_spy = Mock()
        with (
            patch.object(handler, "ensure_council_engine", side_effect=RuntimeError("GPU init crash")),
            patch.object(handler, "_log_consultation_for_learning", log_spy),
        ):
            err_chunks = list(handler.stream_handler({"input": _load_screen5_payload(stream=True, sprints_count=1)}))
            assert len(err_chunks) == 1
            assert err_chunks[0]["schema_version"] == "screen5_stream_v1"
            assert err_chunks[0]["event"] == "failed"
            assert "error" not in err_chunks[0]
            log_spy.assert_not_called()
