from __future__ import annotations

import importlib
import io
import json
import os
import sys
import time
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _ensure_ml_stubs() -> None:
    """Provide lightweight stubs only when heavy GPU packages are absent locally."""
    if "torch" not in sys.modules:
        class _CudaOutOfMemoryError(Exception):
            pass

        torch_mod = types.ModuleType("torch")
        torch_mod.cuda = types.SimpleNamespace(
            OutOfMemoryError=_CudaOutOfMemoryError,
            is_available=lambda: False,
        )
        torch_mod.inference_mode = lambda: (lambda fn: fn)
        sys.modules["torch"] = torch_mod

    if "peft" not in sys.modules:
        peft_mod = types.ModuleType("peft")

        class _PeftModel:
            pass

        peft_mod.PeftModel = _PeftModel
        sys.modules["peft"] = peft_mod

    if "transformers" not in sys.modules:
        tr_mod = types.ModuleType("transformers")

        class _LogitsProcessor:
            pass

        class _LogitsProcessorList(list):
            pass

        class _Dummy:
            pass

        tr_mod.AutoModelForCausalLM = _Dummy
        tr_mod.AutoTokenizer = _Dummy
        tr_mod.BitsAndBytesConfig = _Dummy
        tr_mod.LogitsProcessor = _LogitsProcessor
        tr_mod.LogitsProcessorList = _LogitsProcessorList
        sys.modules["transformers"] = tr_mod


_ensure_ml_stubs()

import runpod  # noqa: E402
from runpod.serverless.modules import rp_handler, rp_job  # noqa: E402

import handler  # noqa: E402
import handler_advisory_council as council  # noqa: E402
import handler_roadmap  # noqa: E402


def _make_sample_request(*, stream: bool = False, kind: str = "generate", debug: bool = False) -> dict:
    req = {
        "run_id": "9f1c2b3a-4e5d-6c7b-8a90-123456789abc",
        "type": "advisory_consultation",
        "consultation_id": 42,
        "topic": "interventions",
        "kind": kind,
        "meta_advisor": {
            "slug": "AOS-META-01",
            "name": "المستشار الأعلى لتصميم التدخلات",
        },
        "payload": {
            "organization": {
                "name": "جمعية تمكين الأجيال الأهلية",
                "type": "جمعية أهلية",
                "sector": "غير ربحي",
                "activity_fields": ["تعليم", "تمكين اجتماعي"],
                "short_description": "جمعية متخصصة في دعم التعليم الأساسي في القرى النائية.",
                "detailed_description": "تقديم برامج دعم مدرسي وخطوط نقل للطلبة لخفض التسرب الدراسي.",
                "competitive_advantage": "شراكات ميدانية مع المدارس الحكومية في القرى.",
                "important_notes": "نسبة الاعتماد على التبرعات الموسمية 60% وتحتاج الجمعية إلى استدامة مؤسسية.",
            },
            "programs": [
                {
                    "name": "مشروع النقل المدرسي التنموي",
                    "type": "project",
                    "description": "تأمين حافلات لنقل 120 طالب من القرى إلى المدارس.",
                    "target_audience": "طلبة المرحلة الابتدائية والمتوسطة.",
                    "beneficiary_value": "خفض الغياب المدرسي وحماية الطلاب.",
                    "delivery_method": "حافلات يومية.",
                },
                {
                    "name": "برنامج الحقيبة والزي المدرسي",
                    "type": "program",
                    "description": "توزيع مستلزمات دراسية سنوية للأسر الضمانية.",
                    "target_audience": "أبناء الأسر المسجلة في الدعم الاجتماعي.",
                    "beneficiary_value": "تخفيف العبء المالي عن أولياء الأمور.",
                    "delivery_method": "توزيع ميداني.",
                },
            ],
            "advisors": [
                {
                    "slug": "AOS-SP-08",
                    "name": "مستشار التخطيط الاستراتيجي",
                    "title": "التخطيط الاستراتيجي",
                    "capabilities": ["strategic_planning", "impact_alignment"],
                },
                {
                    "slug": "AOS-SP-13",
                    "name": "مستشار المحافظ والبرامج والمشاريع",
                    "title": "إدارة البرامج والمشاريع",
                    "capabilities": ["portfolio_management", "program_integration"],
                },
            ],
            "track": {
                "id": 1,
                "name": "الأثر الاجتماعي",
                "code": "social_impact",
                "primary_indicator": "Impact Depth",
            },
            "goal": {
                "statement": "زيادة معدل إتمام التعليم الأساسي للأطفال في المناطق النائية بنسبة 20% خلال عامين.",
                "bsc_axis": "العملاء والمستفيدين",
                "clarity_rating": "مكتمل",
                "social_problem": "ارتفاع التسرب من التعليم الأساسي في القرى النائية بسبب المواصلات.",
                "target_group": "الأطفال في القرى غير المخدومة.",
                "vision_alignment": "رؤية 2030 لرفع جودة التعليم.",
            },
            "impact_map": {
                "social_problem": "ارتفاع التسرب من التعليم الأساسي في القرى النائية بسبب المواصلات.",
                "impact_drivers": "النقل المدرسي الآمن، قياس الأثر، تنسيق البرامج التعليمية.",
                "association_scope": "القرى والمناطق النائية.",
            },
        },
    }
    if stream:
        req["stream"] = True
    if debug:
        req["debug"] = True
    return req


def _make_regenerate_request(*, stream: bool = False) -> dict:
    req = {
        "run_id": "9f1c2b3a-4e5d-6c7b-8a90-123456789def",
        "type": "advisory_consultation",
        "consultation_id": 43,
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
                    "capabilities": ["strategic_planning"],
                }
            ],
            "intervention": {
                "title": "بناء منظومة قياس الأثر لمتابعة انتظام الطلاب",
                "confidence_level": "high",
                "impact_description": "رفع وضوح قياس الأثر في مشروع النقل المدرسي التنموي.",
                "reportable_value": "تقرير قياس موثق لانتظام الطلاب.",
            },
            "output": {
                "text": "إعداد سجل أولي لمتابعة انتظام الطلاب في مشروع النقل المدرسي.",
                "results": [
                    {"text": "توثيق بيانات الحضور المرتبطة بمشروع النقل المدرسي التنموي."}
                ],
            },
            "impact_map": {
                "social_problem": "ارتفاع التسرب من التعليم الأساسي في القرى النائية بسبب المواصلات.",
                "impact_drivers": "النقل المدرسي الآمن، قياس الأثر.",
                "association_scope": "القرى والمناطق النائية.",
            },
        },
    }
    if stream:
        req["stream"] = True
    return req


SPECIALIST_OPINION_08 = (
    "يجب ربط خطة التخطيط الاستراتيجي في مشروع النقل المدرسي التنموي بمشكلة التسرب الدراسي في القرى النائية. "
    "الأولوية هي توحيد قياس انتظام الطلاب وربطه ببرنامج الحقيبة والزي المدرسي دون افتراض موارد غير موثقة. "
    "ينبغي بناء منهجية واضحة للتحقق من أثر النقل الآمن على الاستمرار في التعليم الأساسي."
)

SPECIALIST_OPINION_13 = (
    "تكامل البرامج بين مشروع النقل المدرسي التنموي وبرنامج الحقيبة والزي المدرسي يقلل التسرب الدراسي في القرى النائية. "
    "نحتاج إلى خريطة اعتماديات تشغيلية ومسؤوليات تسليم واضحة بين مسار النقل ومسار المساندة التعليمية. "
    "يساعد هذا التنسيق على التحقق من جاهزية الأسر والطلاب قبل بدء الفصل الدراسي."
)

META_REVIEW_RAW = (
    "REVIEW=AOS-SP-08||أعتمد تركيز مستشار التخطيط الاستراتيجي على ربط قياس انتظام الطلاب بمشكلة التسرب الدراسي دون افتراض موارد جديدة.\n"
    "REVIEW=AOS-SP-13||أدمج طرح مستشار البرامج حول تكامل مشروع النقل المدرسي التنموي وبرنامج الحقيبة والزي المدرسي ضمن المسار التنفيذي."
)

META_STRATEGY_RAW = """BEGIN_INTERVENTION
TITLE=بناء منظومة قياس الأثر لمتابعة انتظام الطلاب في مشروع النقل المدرسي التنموي
CONFIDENCE=high
IMPACT=ربط بيانات النقل المدرسي والحضور بخفض التسرب من التعليم الأساسي في القرى النائية
REPORTABLE=توثيق تقارير قياس الأثر الدورية لانتظام الطلاب المستفيدين من النقل المدرسي
END_INTERVENTION
BEGIN_INTERVENTION
TITLE=تنسيق التكامل التشغيلي بين مشروع النقل المدرسي وبرنامج الحقيبة والزي المدرسي
CONFIDENCE=medium
IMPACT=توحيد نقاط الالتقاء والاعتماديات بين برامج الجمعية لضمان استمرار الطلاب في التعليم الأساسي
REPORTABLE=اعتماد خريطة اعتماديات ومسار تسليم مشترك بين المشروعين داخل الجمعية
END_INTERVENTION
FINAL=اعتماد مسارين متكاملين يجمعان بين قياس أثر النقل المدرسي والتكامل التشغيلي مع برنامج الحقيبة والزي المدرسي."""


def _build_mock_engine(*, meta_review_raw: str = META_REVIEW_RAW, meta_strategy_raw: str = META_STRATEGY_RAW) -> council.AtharCouncilEngine:
    engine = council.AtharCouncilEngine.__new__(council.AtharCouncilEngine)
    registry_doc = json.loads((REPO_ROOT / "advisors" / "advisors_registry_35.json").read_text(encoding="utf-8"))
    advisors = registry_doc["advisors"]
    engine.registry_by_model_id = {x["advisor_id"]: x for x in advisors}
    engine.registry_by_number = {int(x["advisor_number"]): x for x in advisors}
    engine.registry_by_name = {engine._norm(x["advisor_name_ar"]): x for x in advisors}
    engine._meta_prompt_cache = {}
    engine._meta_prompt_path_cache = {}
    engine.model_lock = Mock()
    engine._forbidden_token_cache = {}
    engine.tokenizer = None
    engine.model = None

    engine._load_prompt = lambda path: Path(path).read_text(encoding="utf-8") if Path(path).exists() else "PROMPT"

    def fake_resolve_meta(req):
        raw = req.get("meta_advisor") or {}
        return {
            "slug": raw.get("slug") or "AOS-META-01",
            "name": raw.get("name") or "المستشار الأعلى",
            "prompt": "META_DNA",
            "prompt_path": str(REPO_ROOT / "prompts" / "meta" / "AOS-META-00.md"),
        }

    engine._resolve_meta_advisor = fake_resolve_meta

    def fake_generate(adapter, system_prompt, user_prompt, max_new_tokens, **kwargs):
        if adapter == "specialist":
            if "AOS-SP-08" in user_prompt:
                return SPECIALIST_OPINION_08
            return SPECIALIST_OPINION_13
        if "REVIEW=" in user_prompt or "advisor-by-advisor" in user_prompt:
            return meta_review_raw
        if "BEGIN_INTERVENTION" in user_prompt or "Approve the small portfolio" in user_prompt:
            return meta_strategy_raw
        if "regenerate_one_intervention_output" in user_prompt:
            return (
                "TEXT=إعداد سجل متابعة محدث لانتظام الطلاب في مشروع النقل المدرسي التنموي.\n"
                "RESULT=توثيق بيانات الانتظام الأسبوعية المرتبطة بمشروع النقل المدرسي التنموي.\n"
                "NOTE=تم التحديث حسب سبب المستخدم."
            )
        return ""

    def fake_generate_batch(prompts):
        return [
            SPECIALIST_OPINION_08 if "AOS-SP-08" in user_prompt else SPECIALIST_OPINION_13
            for _, user_prompt in prompts
        ]

    engine._generate = fake_generate
    engine._generate_specialist_batch = fake_generate_batch
    return engine


def _run_coro(coro):
    """Drive a coroutine without creating an OS socketpair in restricted sandboxes."""
    try:
        while True:
            coro.send(None)
    except StopIteration as stop:
        return stop.value


class TestScreen3Streaming(unittest.TestCase):
    def test_incremental_emission_ordering_and_schema_integrity(self):
        engine = _build_mock_engine()
        req = _make_sample_request(stream=True)

        timeline = []
        original_project = engine._screen3_v8_week_to_new_contract

        def spy_project(unit):
            timeline.append(("project", int(unit.get("_sprint") or 0)))
            return original_project(unit)

        events = []
        with patch.object(engine, "_screen3_v8_week_to_new_contract", side_effect=spy_project), \
                patch.dict(os.environ, {"COUNCIL_SPECIALIST_BATCH_SIZE": "1"}), \
                redirect_stdout(io.StringIO()):
            for evt in engine.consult_stream(req):
                events.append(evt)
                if evt.get("event") in {"intervention_started", "output_completed", "intervention_completed", "completed"}:
                    timeline.append((evt["event"], evt.get("intervention_index"), evt.get("output_index")))

        # Verify every event envelope
        self.assertGreater(len(events), 28)
        sequences = [e["sequence"] for e in events]
        self.assertEqual(sequences, list(range(1, len(events) + 1)))
        event_ids = [e["event_id"] for e in events]
        self.assertEqual(len(event_ids), len(set(event_ids)))
        for e in events:
            self.assertEqual(e["schema_version"], "screen3_stream_v1")
            self.assertEqual(e["run_id"], req["run_id"])
            self.assertEqual(e["consultation_id"], 42)
            self.assertIn(e["event"], council.SCREEN3_STREAM_EVENT_TYPES)
            self.assertTrue(str(e["timestamp"]).endswith("Z"))
            self.assertNotIn("error", e)

        # Verify first output_completed is emitted BEFORE output 1..11 are projected!
        first_project_idx = timeline.index(("project", 1))
        first_emit_idx = timeline.index(("output_completed", 0, 0))
        second_project_idx = timeline.index(("project", 2))
        self.assertLess(first_project_idx, first_emit_idx)
        self.assertLess(first_emit_idx, second_project_idx)

        # Verify strict event order per intervention
        out_events = [e for e in events if e["event"] == "output_completed"]
        self.assertEqual(len(out_events), 24)
        expected_pairs = [(0, i) for i in range(12)] + [(1, i) for i in range(12)]
        self.assertEqual([(e["intervention_index"], e["output_index"]) for e in out_events], expected_pairs)
        for e in out_events:
            out_obj = e["output"]
            self.assertIsInstance(out_obj["text"], str)
            self.assertTrue(out_obj["text"].strip())
            self.assertIsInstance(out_obj["results"], list)
            self.assertTrue(1 <= len(out_obj["results"]) <= 3)
            self.assertTrue(all(isinstance(r.get("text"), str) and r["text"].strip() for r in out_obj["results"]))

        started_events = [e for e in events if e["event"] == "intervention_started"]
        done_events = [e for e in events if e["event"] == "intervention_completed"]
        self.assertEqual([e["intervention_index"] for e in started_events], [0, 1])
        self.assertEqual([e["intervention_index"] for e in done_events], [0, 1])
        for d in done_events:
            self.assertEqual(len(d["intervention"]["outputs"]), 12)

        completed = events[-1]
        self.assertEqual(completed["event"], "completed")
        self.assertEqual(completed["status"], "COMPLETED")
        self.assertEqual(completed["progress_percent"], 100)
        self.assertEqual(completed["summary"]["interventions_count"], 2)
        self.assertEqual(completed["summary"]["outputs_per_intervention"], [12, 12])
        self.assertEqual(completed["summary"]["total_outputs"], 24)
        engine._validate_screen3_public_response(completed["result"])

    def test_streaming_completed_result_matches_non_streaming_consult_exactly(self):
        engine_non_stream = _build_mock_engine()
        engine_stream = _build_mock_engine()

        with patch.dict(os.environ, {"COUNCIL_SPECIALIST_BATCH_SIZE": "2"}), redirect_stdout(io.StringIO()):
            legacy_res = engine_non_stream.consult(_make_sample_request(stream=False))
            stream_events = list(engine_stream.consult_stream(_make_sample_request(stream=True)))

        self.assertEqual(stream_events[-1]["event"], "completed")
        self.assertEqual(stream_events[-1]["result"], legacy_res)

    def test_output_replaced_emitted_when_hard_safe_correction_triggers(self):
        engine = _build_mock_engine()
        orig_gen = engine._generate_screen3_output_for_sprint

        def inject_cross_sprint_duplicate(**kwargs):
            anchored_unit, projected_output, was_hard_safe = orig_gen(**kwargs)
            if kwargs["intervention_index"] == 0 and kwargs["sprint_number"] in (1, 2):
                dup_result = "توثقت نقطة البداية ومصادر البيانات لقياس أثر مشروع النقل المدرسي التنموي."
                anchored_unit = dict(anchored_unit)
                anchored_unit["text"] = dup_result
                projected_output = dict(projected_output)
                projected_output["results"] = [{"text": dup_result}]
            return anchored_unit, projected_output, was_hard_safe

        engine._generate_screen3_output_for_sprint = inject_cross_sprint_duplicate
        with patch.dict(os.environ, {"COUNCIL_SPECIALIST_BATCH_SIZE": "2"}), redirect_stdout(io.StringIO()):
            events = list(engine.consult_stream(_make_sample_request(stream=True)))

        replaced = [e for e in events if e["event"] == "output_replaced"]
        self.assertGreaterEqual(len(replaced), 2)
        self.assertEqual([r["output_index"] for r in replaced[:2]], [0, 1])
        for r in replaced:
            self.assertEqual(r["revision"], 2)
            self.assertEqual(r["reason"], "hard_safe_quality_correction")
            self.assertIn(r["output_index"], range(12))
            self.assertTrue(r["output"]["text"].strip())
            self.assertNotIn("error", r)

        completed = events[-1]
        self.assertEqual(completed["event"], "completed")
        self.assertGreaterEqual(completed["summary"]["replaced_outputs_count"], len(replaced))
        # Ensure intervention_completed & completed.result reflect the replaced outputs
        for r in replaced:
            iv_idx = r["intervention_index"]
            out_idx = r["output_index"]
            self.assertEqual(
                completed["result"]["suggestion"]["interventions"][iv_idx]["outputs"][out_idx],
                r["output"],
            )

    def test_non_fatal_errors_do_not_abort_stream(self):
        # 1) Force specialist batch split (_SpecialistBatchTooWide)
        # 2) Force Meta review fallback (malformed review text)
        engine = _build_mock_engine(meta_review_raw="غير مطابق للصيغة المطلوبة")
        call_state = {"calls": 0}

        def split_once_batch(prompts):
            call_state["calls"] += 1
            if len(prompts) > 1:
                raise council._SpecialistBatchTooWide()
            return [SPECIALIST_OPINION_08]

        engine._generate_specialist_batch = split_once_batch

        with patch.dict(os.environ, {"COUNCIL_SPECIALIST_BATCH_SIZE": "2"}), redirect_stdout(io.StringIO()):
            events = list(engine.consult_stream(_make_sample_request(stream=True)))

        non_fatal = [e for e in events if e["event"] == "non_fatal_error"]
        codes = {e["failure"]["code"] for e in non_fatal}
        self.assertIn("SPECIALIST_BATCH_SPLIT", codes)
        self.assertIn("META_REVIEW_FALLBACK", codes)
        for nf in non_fatal:
            self.assertTrue(nf["failure"]["recoverable"])
            self.assertNotIn("error", nf)

        self.assertEqual(events[-1]["event"], "completed")
        self.assertEqual(events[-1]["summary"]["non_fatal_errors_count"], len(non_fatal))

    def test_terminal_failures_initial_and_mid_stream(self):
        engine = _build_mock_engine()

        # 1) Invalid request kind
        with redirect_stdout(io.StringIO()):
            bad_events = list(engine.consult_stream(_make_sample_request(stream=True, kind="regenerate")))
        self.assertEqual(len(bad_events), 1)
        self.assertEqual(bad_events[0]["event"], "failed")
        self.assertEqual(bad_events[0]["status"], "FAILED")
        self.assertEqual(bad_events[0]["failure"]["code"], "INVALID_REQUEST")
        self.assertFalse(bad_events[0]["failure"]["retryable"])
        self.assertNotIn("error", bad_events[0])

        # 2) Mid-stream failure after partial outputs emitted
        orig_project = engine._screen3_v8_week_to_new_contract
        seen_sprint3 = {"n": 0}

        def fail_on_second_iv_third_output(unit):
            if int(unit.get("_sprint") or 0) == 3 and not unit.get("_hard_safe"):
                seen_sprint3["n"] += 1
                if seen_sprint3["n"] == 2:
                    raise RuntimeError("Simulated mid-stream failure")
            return orig_project(unit)

        engine._screen3_v8_week_to_new_contract = fail_on_second_iv_third_output
        with patch.dict(os.environ, {"COUNCIL_SPECIALIST_BATCH_SIZE": "2"}), redirect_stdout(io.StringIO()):
            mid_events = list(engine.consult_stream(_make_sample_request(stream=True)))

        completed_outputs = [e for e in mid_events if e["event"] == "output_completed"]
        self.assertEqual(len(completed_outputs), 14)
        last = mid_events[-1]
        self.assertEqual(last["event"], "failed")
        self.assertEqual(last["status"], "FAILED")
        self.assertEqual(last["failure"]["stage"], "output_generation")
        self.assertEqual(last["intervention_index"], 1)
        self.assertEqual(last["output_index"], 2)
        self.assertEqual(last["failure"]["partial_state"]["interventions_started"], 2)
        self.assertEqual(last["failure"]["partial_state"]["interventions_completed"], 1)
        self.assertEqual(last["failure"]["partial_state"]["outputs_completed"], 14)
        self.assertNotIn("error", last)

    def test_runpod_sdk_handle_job_streaming_and_backward_compatibility(self):
        self.assertTrue(rp_handler.is_generator(handler.stream_handler))

        # 1) Streaming Screen 3 Generate through real RunPod rp_job.handle_job
        engine_stream = _build_mock_engine()
        streamed_chunks = []
        sent_results = []

        async def fake_stream_result(session, job_data, job):
            streamed_chunks.append(job_data)

        async def fake_send_result(session, job_data, job, is_stream=False):
            sent_results.append((job_data, is_stream))

        config = {"handler": handler.stream_handler, "return_aggregate_stream": True}
        stream_job = {"id": "rp-stream-1", "input": _make_sample_request(stream=True)}

        with patch.object(handler, "ensure_council_engine", return_value=engine_stream), \
                patch.object(handler, "_log_consultation_for_learning"), \
                patch.object(rp_job, "stream_result", side_effect=fake_stream_result), \
                patch.object(rp_job, "send_result", side_effect=fake_send_result), \
                patch.dict(os.environ, {"COUNCIL_SPECIALIST_BATCH_SIZE": "2"}), \
                redirect_stdout(io.StringIO()):
            job_result = _run_coro(rp_job.handle_job(Mock(), config, stream_job))

        self.assertGreater(len(streamed_chunks), 28)
        self.assertNotIn("error", job_result)
        self.assertEqual(len(sent_results), 1)
        final_payload, is_stream = sent_results[0]
        self.assertTrue(is_stream)
        self.assertEqual(len(final_payload["output"]), len(streamed_chunks))
        self.assertEqual(final_payload["output"][-1]["event"], "completed")

        # 2) Non-streaming Screen 3 Generate through real RunPod rp_job.handle_job
        streamed_chunks.clear()
        sent_results.clear()
        engine_legacy = _build_mock_engine()
        legacy_job = {"id": "rp-legacy-1", "input": _make_sample_request(stream=False)}

        with patch.object(handler, "ensure_council_engine", return_value=engine_legacy), \
                patch.object(handler, "_log_consultation_for_learning"), \
                patch.object(rp_job, "stream_result", side_effect=fake_stream_result), \
                patch.object(rp_job, "send_result", side_effect=fake_send_result), \
                patch.dict(os.environ, {"COUNCIL_SPECIALIST_BATCH_SIZE": "2"}), \
                redirect_stdout(io.StringIO()):
            legacy_job_result = _run_coro(rp_job.handle_job(Mock(), config, legacy_job))

        self.assertEqual(len(streamed_chunks), 1)
        self.assertIsInstance(legacy_job_result["output"], list)
        self.assertEqual(len(legacy_job_result["output"]), 1)
        engine_legacy._validate_screen3_public_response(legacy_job_result["output"][0])

        # 3) Screen 3 Regenerate stays non-streaming even if stream=True is sent
        streamed_chunks.clear()
        sent_results.clear()
        engine_regen = _build_mock_engine()
        regen_job = {"id": "rp-regen-1", "input": _make_regenerate_request(stream=True)}

        with patch.object(handler, "ensure_council_engine", return_value=engine_regen), \
                patch.object(handler, "_log_consultation_for_learning"), \
                patch.object(rp_job, "stream_result", side_effect=fake_stream_result), \
                patch.object(rp_job, "send_result", side_effect=fake_send_result), \
                redirect_stdout(io.StringIO()):
            regen_job_result = _run_coro(rp_job.handle_job(Mock(), config, regen_job))

        self.assertEqual(len(streamed_chunks), 1)
        self.assertEqual(len(regen_job_result["output"]), 1)
        engine_regen._validate_screen3_regenerate_response(regen_job_result["output"][0])

    def test_stream_handler_failure_during_engine_init_yields_structured_failed_event(self):
        with patch.object(handler, "ensure_council_engine", side_effect=RuntimeError("CUDA OOM on init")), \
                redirect_stdout(io.StringIO()):
            events = list(handler.stream_handler({"id": "init-fail", "input": _make_sample_request(stream=True)}))
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["event"], "failed")
        self.assertEqual(events[0]["status"], "FAILED")
        self.assertEqual(events[0]["failure"]["code"], "STREAM_EXECUTION_ERROR")
        self.assertNotIn("error", events[0])

    def test_screen5_compatibility_and_unrelated_routes_regression(self):
        # 1) Screen 3 completed output feeds directly into Screen 5 request validation
        engine = _build_mock_engine()
        with patch.dict(os.environ, {"COUNCIL_SPECIALIST_BATCH_SIZE": "2"}), redirect_stdout(io.StringIO()):
            events = list(engine.consult_stream(_make_sample_request(stream=True)))
        screen3_result = events[-1]["result"]
        first_intervention = screen3_result["suggestion"]["interventions"][0]
        self.assertEqual(len(first_intervention["outputs"]), 12)

        roadmap_req = {
            "type": "advisory_consultation",
            "topic": "roadmap",
            "kind": "generate",
            "payload": {
                "intervention": {
                    "title": first_intervention["title"],
                    "confidence_level": first_intervention["confidence_level"],
                    "impact_description": first_intervention["impact_description"],
                    "reportable_value": first_intervention["reportable_value"],
                },
                "sprints": [
                    {"number": i + 1, "output": first_intervention["outputs"][i]}
                    for i in range(12)
                ],
            },
        }
        parsed_roadmap = handler_roadmap._input(roadmap_req)
        validated_sprints = handler_roadmap._validate_generate_request(parsed_roadmap["payload"])
        self.assertEqual(len(validated_sprints), 12)
        self.assertEqual(validated_sprints[0]["output"]["text"], first_intervention["outputs"][0]["text"])

        # 2) Preflight regression checks across all routes
        with patch.object(handler, "ROOT", str(REPO_ROOT)):
            s3_pre = handler.handler({"id": "p-s3", "input": {"type": "advisory_consultation", "preflight": True}})
        self.assertEqual(s3_pre["status"], "advisory_consultation_preflight_ok")
        self.assertTrue(s3_pre["screen3_streaming_supported"])
        self.assertEqual(s3_pre["screen3_stream_schema_version"], "screen3_stream_v1")
        self.assertTrue(s3_pre["return_aggregate_stream"])

        s5_pre = handler.handler({"id": "p-s5", "input": {"type": "advisory_consultation", "topic": "roadmap", "preflight": True}})
        self.assertEqual(s5_pre["status"], "advisory_consultation_preflight_ok")
        self.assertEqual(s5_pre["topic"], "roadmap")

        with patch.object(handler, "RICH_REGISTRY_PATH", str(REPO_ROOT / "data" / "advisors_registry_rich_v4_35.json")):
            match_pre = handler.handler({"id": "p-match", "input": {"type": "advisory_match", "preflight": True}})
        self.assertEqual(match_pre["status"], "advisory_match_preflight_ok")

        k_pre = handler.handler({"id": "p-k", "input": {"type": "knowledge_search", "preflight": True}})
        self.assertEqual(k_pre["status"], "OK")
        self.assertIn("knowledge_search", k_pre["routes"])

        st_pre = handler.handler({"id": "p-st", "input": {"type": "stakeholder_strategy", "preflight": True}})
        self.assertEqual(st_pre["status"], "OK")
        self.assertEqual(st_pre["type"], "stakeholder_strategy")

        p1_pre = handler.handler({"id": "p-p1", "input": {"type": "stakeholder_category_extraction", "preflight": True}})
        self.assertEqual(p1_pre["status"], "OK")
        self.assertEqual(p1_pre["type"], "stakeholder_category_extraction")

    def test_true_lazy_per_output_generation_before_next_output(self):
        """Prove generate_output(k) -> yield_output(k) happens strictly before k+1 is generated."""
        engine = _build_mock_engine()
        req = _make_sample_request(stream=True)

        trace = []
        generated_by_iv = {0: [], 1: []}
        orig_gen = engine._generate_screen3_output_for_sprint

        def instrumented_gen(**kwargs):
            iv_idx = kwargs["intervention_index"]
            sprint_num = kwargs["sprint_number"]
            trace.append(("generate_output", iv_idx, sprint_num))
            generated_by_iv[iv_idx].append(sprint_num)
            return orig_gen(**kwargs)

        events = []
        with patch.object(engine, "_generate_screen3_output_for_sprint", side_effect=instrumented_gen), \
                patch.dict(os.environ, {"COUNCIL_SPECIALIST_BATCH_SIZE": "2"}), \
                redirect_stdout(io.StringIO()):
            for evt in engine.consult_stream(req):
                events.append(evt)
                if evt.get("event") == "output_completed":
                    iv_idx = evt["intervention_index"]
                    out_idx = evt["output_index"]
                    sprint_num = out_idx + 1
                    trace.append(("yield_output", iv_idx, sprint_num))

                    # At the exact instant Output 1 of Intervention 0 is emitted:
                    if iv_idx == 0 and out_idx == 0:
                        self.assertNotIn(("generate_output", 0, 2), trace)
                        self.assertNotIn(("generate_output", 0, 12), trace)
                        self.assertEqual(generated_by_iv[0], [1])
                        self.assertEqual(generated_by_iv[1], [])

                    # For every output k, only 1..k of this intervention have been generated
                    self.assertEqual(generated_by_iv[iv_idx], list(range(1, sprint_num + 1)))
                    # Complete output + results present on the event
                    self.assertTrue(evt["output"]["text"].strip())
                    self.assertTrue(1 <= len(evt["output"]["results"]) <= 3)

        expected_trace = []
        for iv_idx in (0, 1):
            for sprint_num in range(1, 13):
                expected_trace.append(("generate_output", iv_idx, sprint_num))
                expected_trace.append(("yield_output", iv_idx, sprint_num))
        self.assertEqual(trace, expected_trace)

        completed = events[-1]
        self.assertEqual(completed["event"], "completed")
        self.assertEqual(len(completed["result"]["suggestion"]["interventions"]), 2)
        for iv in completed["result"]["suggestion"]["interventions"]:
            self.assertEqual(len(iv["outputs"]), 12)

    def test_streaming_delivers_outputs_incrementally_during_delayed_generation(self):
        """With simulated per-output generation delay in the test only, prove events arrive progressively."""
        engine = _build_mock_engine()
        orig_gen = engine._generate_screen3_output_for_sprint

        def delayed_gen(**kwargs):
            time.sleep(0.025)
            return orig_gen(**kwargs)

        deliveries = []
        sent_results = []
        t0 = time.perf_counter()

        async def timed_stream_result(session, job_data, job):
            deliveries.append((time.perf_counter() - t0, job_data["output"]))

        async def fake_send_result(session, job_data, job, is_stream=False):
            sent_results.append((time.perf_counter() - t0, job_data, is_stream))

        config = {"handler": handler.stream_handler, "return_aggregate_stream": True}
        stream_job = {"id": "rp-timed-stream", "input": _make_sample_request(stream=True)}

        with patch.object(engine, "_generate_screen3_output_for_sprint", side_effect=delayed_gen), \
                patch.object(handler, "ensure_council_engine", return_value=engine), \
                patch.object(handler, "_log_consultation_for_learning"), \
                patch.object(rp_job, "stream_result", side_effect=timed_stream_result), \
                patch.object(rp_job, "send_result", side_effect=fake_send_result), \
                patch.dict(os.environ, {"COUNCIL_SPECIALIST_BATCH_SIZE": "2"}), \
                redirect_stdout(io.StringIO()):
            _run_coro(rp_job.handle_job(Mock(), config, stream_job))

        total_elapsed = sent_results[0][0]
        output_deliveries = [
            (ts, evt) for ts, evt in deliveries if evt.get("event") == "output_completed"
        ]
        self.assertEqual(len(output_deliveries), 24)
        first_out_ts = output_deliveries[0][0]
        last_out_ts = output_deliveries[-1][0]

        # First output must arrive long before total completion (not in a burst at the end)
        self.assertLess(first_out_ts, total_elapsed * 0.35)
        self.assertGreaterEqual(last_out_ts - first_out_ts, 0.40)
        # Monotonic delivery timestamps
        timestamps = [ts for ts, _ in output_deliveries]
        self.assertEqual(timestamps, sorted(timestamps))

    def test_single_output_validation_repairs_before_emitting(self):
        """Single-output validation catches defects before emitting output_completed."""
        engine = _build_mock_engine()
        orig_clean = engine._clean_meta_public_text

        def inject_unsupported_number(value, request):
            txt = orig_clean(value, request)
            # Inject an ungrounded number into sprint 3 of measurement plan
            if "أصبحت أدوات جمع البيانات وتعريفاتها جاهزة للاستخدام" in txt:
                return txt + " بمشاركة 9999 متطوعًا."
            return txt

        engine._clean_meta_public_text = inject_unsupported_number
        with patch.dict(os.environ, {"COUNCIL_SPECIALIST_BATCH_SIZE": "2"}), redirect_stdout(io.StringIO()):
            events = list(engine.consult_stream(_make_sample_request(stream=True)))

        # Sprint 3 (iv=0, out=2) was repaired BEFORE output_completed was yielded
        out_3 = next(
            e for e in events
            if e["event"] == "output_completed" and e["intervention_index"] == 0 and e["output_index"] == 2
        )
        self.assertNotIn("9999", out_3["output"]["text"])
        self.assertNotIn("9999", out_3["output"]["results"][0]["text"])
        completed = events[-1]
        self.assertEqual(completed["event"], "completed")
        self.assertEqual(
            completed["result"]["suggestion"]["interventions"][0]["outputs"][2],
            out_3["output"],
        )


if __name__ == "__main__":
    unittest.main()
