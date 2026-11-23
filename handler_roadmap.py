"""Athar OS Screen 5 (خارطة الطريق) — backend-contract router.

Integration: consult_roadmap(existing_council_engine, job_input).
Uses already-loaded Specialist/Meta PEFT adapters via AtharCouncilEngine._generate.
No additional model instance, LoRA, dataset or third-party library required.

Contract: Screen 5 (خارطة الطريق) — AI Contract, 2026-10.
V9: focused Meta-only rewrite for cross-sprint task collisions, retaining full-contract validation.
"""
from __future__ import annotations

import json
import math
import os
import re
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Any, Iterator

ROADMAP_CODE_VERSION = "screen5-v9-stable-two-kpi-hotfixes-2026-10-22"
SCREEN5_STREAM_SCHEMA_VERSION = "screen5_stream_v1"
SCREEN5_STREAM_EVENT_TYPES = (
    "progress",
    "sprint_started",
    "sprint_header_completed",
    "task_completed",
    "indicator_completed",
    "task_replaced",
    "indicator_replaced",
    "sprint_completed",
    "sprint_replaced",
    "completed",
    "non_fatal_error",
    "failed",
)
VALID_UNITS = frozenset(("percent", "number", "multiplier"))
_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹٫", "01234567890123456789.")
_ARABIC = re.compile(r"[\u0600-\u06FF]")
_INVALID_SCRIPTS = re.compile(r"[\u0400-\u052F\u3040-\u30FF\u4E00-\u9FFF\u1100-\u11FF\u3130-\u318F\uA960-\uA97F\uAC00-\uD7AF\uD7B0-\uD7FF]")
_ADVISOR_SLUG = re.compile(r"^AOS-[A-Z]{2,5}-\d{2}$")
_META_SLUG = re.compile(r"^AOS-META-\d{2}$")
# Only council transcript messages may reference selected advisor slugs.
# Tasks/titles/indicators are organization-facing work, never instructions
# to invoke experts. This directly guards an issue observed on the GPU smoke.
_ANY_ADVISOR_ID = re.compile(r"(?<![A-Za-z0-9])AOS-[A-Z]{2,5}-\d{2}(?![A-Za-z0-9])")
_ADVISOR_AS_TASK = re.compile(
    r"(?:المستشار(?:ين)?|مستشار(?:ين)?|المستشارة|مستشارة|الخبير(?:ين)?|خبير(?:ين)?)"
)
# Keep the original guards for clearly weak categories, but do not ban
# "التوصيات المؤثرة" inside a concrete, measurable completed-deliverable KPI.
_WEAK_INDICATOR = re.compile(r"(?:التوصيات\s+المؤجلة|التغطية\s+المؤقتة\s+للتمويل)")
# A bare label ("عدد التوصيات المؤثرة") is still vague. A specific item such
# as "عدد التوصيات المؤثرة التي تم دمجها في نسخة التحسين" is measurable.
_VAGUE_IMPACT_RECOMMENDATIONS = re.compile(
    r"^(?:(?:عدد|إجمالي عدد|نسبة|معدل|مؤشر)\s+)?التوصيات\s+المؤثرة$"
)
# A structurally valid unit can still contradict the Arabic indicator label.
# Refuse ambiguous/incorrect model output rather than altering its semantics.
_PERCENT_LABEL = re.compile(r"^(?:نسبة|النسبة|مؤشر نسبة|معدل النسبة)\s")
_COUNT_LABEL = re.compile(r"^(?:عدد|العدد|إجمالي عدد)\s")
_MULTIPLIER_LABEL = re.compile(r"^(?:مضاعف|معامل المضاعفة)\s")
_WEEKLY_COMPLETION_REASON = re.compile(r"(?:إنجاز|الإنجاز|اكتمال|إتمام|عمل ملموس|مهام السبرينت|التنفيذ خلال)")
_COMPLETION_WORDS = re.compile(
    r"(?:اكتمال|إتمام|إنجاز|المنجز|المنفذ|المصنف|المصنفة|الموثق|الموثقة|"
    r"المعتمد|المعتمدة|المراجع|المراجعة|المحلل|المحللة|المحدد|المحددة|"
    r"المسجل|المسجلة|المجموع|المجمعة|المدخل|المدخلة|المستكمل|المستكملة|"
    r"المعد|المعدة|المستلم|المستلمة|المسلم|المسلمة|الجاهز|الجاهزة|"
    r"توثيق|تصنيف|تسليم|إعداد|إنهاء)"
)

# Historical lookbacks are facts about availability/period, not target proposals.
# Validate them against the authoritative sprint context; numeric KPI targets
# remain suggestions, as explicitly allowed by the Screen 5 contract.
_HISTORICAL_LOOKBACK = re.compile(
    r"(?:(?:السنوات?|للسنوات?)\s+(?:الثلاث|الثلاثة|الأربع|الخمس|ثلاث|أربع|خمس|[0-9٠-٩]+)\s+(?:الأخيرة|الماضية)"
    r"|(?:آخر|خلال)\s+(?:ثلاث|ثلاثة|أربع|خمس|[0-9٠-٩]+)\s+سنوات?)"
)


class RoadmapError(ValueError):
    """Validation/generation failure that must NOT result in partial success."""


# Defensive checks for documented Arabic corruption observed in live RunPod
# results. These cannot replace full linguistic review, but ensure known
# failures are never treated as a successful customer-visible result.
_SUSPECT_ARABIC = re.compile(
    r"\b(?:المؤثمة|التضاريب)\b|الجمعية\s+(?:لن\s+)?يبدأ\b"
)


def _require_generated_arabic_quality(raw: str) -> None:
    """Reject the entire generation and retry, rather than dropping one task.

    A mixed-language output may omit the crucial first step if filtered down
    to 3-5 tasks. Rejecting the batch keeps execution order and coverage.
    """
    if _INVALID_SCRIPTS.search(raw):
        raise RoadmapError(
            "Generated text mixes non-Arabic writing systems (e.g. Korean). "
            "Rewrite every task and META_MESSAGE in natural Arabic only."
        )
    if _SUSPECT_ARABIC.search(raw):
        raise RoadmapError(
            "Generated Arabic contains corrupted or ungrammatical wording. "
            "Rewrite all tasks and META_MESSAGE in clear Modern Standard Arabic."
        )


def _text(value: Any, *, limit: int = 1000, arabic: bool = False) -> str:
    if not isinstance(value, str):
        return ""
    s = re.sub(r"\s+", " ", value).strip().strip("` ")
    if not s or len(s) > limit or _INVALID_SCRIPTS.search(s):
        return ""
    if arabic and not _ARABIC.search(s):
        return ""
    return s


def _clean_model(value: Any) -> str:
    s = str(value or "")
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.S | re.I)
    return re.sub(r"```(?:text|txt|json|markdown|md)?\s*|```", "", s, flags=re.I).strip()


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _required_number(value: Any) -> int:
    if isinstance(value, bool):
        raise RoadmapError("Sprint number cannot be a boolean")
    try:
        n = int(str(value))
        if str(value).strip() not in (str(n),):
            raise ValueError()
    except (TypeError, ValueError):
        raise RoadmapError("Sprint number must be an integer") from None
    if not 1 <= n <= 12:
        raise RoadmapError("Sprint number outside range 1..12")
    return n


def _number(value: Any, unit: str) -> int | float:
    if isinstance(value, bool):
        raise RoadmapError("Boolean indicator target")
    try:
        num = float(str(value).strip().translate(_ARABIC_DIGITS))
    except (ValueError, TypeError):
        raise RoadmapError(f"Invalid numeric indicator target: {value!r}") from None
    if not math.isfinite(num) or num < 0 or (unit == "percent" and num > 100):
        raise RoadmapError("Invalid numeric indicator target range")
    if unit == "multiplier" and num <= 0:
        raise RoadmapError("Multiplier target must be positive")
    return int(num) if num.is_integer() else round(num, 4)


def _indicator(data: Any) -> dict:
    if not isinstance(data, dict):
        raise RoadmapError("Indicator must be an object")
    name = _text(data.get("name"), limit=180, arabic=True)
    unit = data.get("unit")
    if not name or unit not in VALID_UNITS:
        raise RoadmapError("Missing indicator name or invalid unit")
    if _ANY_ADVISOR_ID.search(name) or _ADVISOR_AS_TASK.search(name):
        raise RoadmapError("Indicator must measure sprint work, not an advisor")
    if _WEAK_INDICATOR.search(name) or _VAGUE_IMPACT_RECOMMENDATIONS.fullmatch(name):
        raise RoadmapError("Indicator does not measure a concrete sprint deliverable")
    if _PERCENT_LABEL.search(name) and unit != "percent":
        raise RoadmapError("Indicator name begins with نسبة, so unit must be percent (not number)")
    if _COUNT_LABEL.search(name) and unit != "number":
        raise RoadmapError("Indicator name begins with عدد, so unit must be number")
    if _MULTIPLIER_LABEL.search(name) and unit != "multiplier":
        raise RoadmapError("Indicator name begins with مضاعف, so unit must be multiplier")
    return {"name": name, "unit": unit, "target": _number(data.get("target"), unit)}


def _planned_percent(value: Any) -> int:
    """Use a 100% weekly completion proposal for V9 TASK|text rows;
    preserve explicit percentages when supplied by newer model outputs.
    """
    if value is None or isinstance(value, bool):
        return 100
    try:
        numeric = float(str(value).strip().translate(_ARABIC_DIGITS))
    except (TypeError, ValueError):
        return 100
    return round(numeric) if math.isfinite(numeric) and 0 <= numeric <= 100 else 100


def _parse_task_line(value: str) -> dict:
    """Backwards compatible: original TASK|text; optionally TASK|text|percent."""
    parts = value.rsplit("|", 1)
    if len(parts) == 2 and re.fullmatch(r"\d{1,3}(?:\.\d+)?", parts[1].strip()):
        val = float(parts[1].strip())
        if 0 <= val <= 100:
            return {"text": parts[0], "planned_percent": round(val)}
    return {"text": value}


def _validate_tasks(tasks: Any, *, minimum: int = 1) -> list[dict]:
    if not isinstance(tasks, list) or not minimum <= len(tasks) <= 8:
        raise RoadmapError("Tasks list length invalid")
    out = []
    for row in tasks:
        value = row if isinstance(row, str) else row.get("text") if isinstance(row, dict) else None
        clean = _text(value, limit=360, arabic=True)
        if not clean:
            raise RoadmapError("Empty/invalid task text")
        if _ANY_ADVISOR_ID.search(clean) or _ADVISOR_AS_TASK.search(clean):
            raise RoadmapError("Task is about calling an advisor, not an executable NGO action")
        out.append({"text": clean, "planned_percent": _planned_percent(row.get("planned_percent") if isinstance(row, dict) else None)})
    if len({_norm(x["text"]) for x in out}) != len(out):
        raise RoadmapError("Duplicate tasks in sprint")
    return out


def _norm(value: str) -> str:
    return re.sub(r"\s+", " ", str(value).strip()).casefold()


def _validate_sprint(row: Any, number: int) -> dict:
    if not isinstance(row, dict) or _required_number(row.get("number")) != number:
        raise RoadmapError(f"Missing or wrong sprint number {number}")
    title = _text(row.get("title"), limit=130, arabic=True)
    desc = _text(row.get("description"), limit=650, arabic=True)
    if not title or not desc:
        raise RoadmapError(f"Sprint {number} missing Arabic title or description")
    if _ANY_ADVISOR_ID.search(title + " " + desc):
        raise RoadmapError(f"Sprint {number} title/description contains advisor ID")
    # Contract design target: approximately 3-5 tasks and indicators per sprint.
    tasks = _validate_tasks(row.get("tasks"), minimum=3)
    if len(tasks) > 5:
        raise RoadmapError(f"Sprint {number} should have 3-5 tasks")
    inds = row.get("indicators")
    if not isinstance(inds, list) or not 3 <= len(inds) <= 5:
        raise RoadmapError(f"Sprint {number} should have 3-5 indicators")
    indicators = [_indicator(x) for x in inds]
    if len({_norm(x["name"]) for x in indicators}) != len(indicators):
        raise RoadmapError(f"Sprint {number} has duplicate indicators")
    return {"number": number, "title": title, "description": desc,
            "tasks": tasks, "indicators": indicators}


def _advisor_roster(payload: dict, council: Any) -> list[dict]:
    raw = payload.get("advisors", [])
    if not isinstance(raw, list):
        raise RoadmapError("payload.advisors must be a list")
    if len(raw) > 16:
        raise RoadmapError("Too many advisors (max 16)")
    result, used = [], set()
    for row in raw:
        if not isinstance(row, dict) or not isinstance(row.get("slug"), str):
            continue
        slug = row["slug"].strip()
        # Never infer a canonical ID from a display name or a catalog integer.
        if not _ADVISOR_SLUG.fullmatch(slug) or slug in used:
            continue
        registry = getattr(council, "registry_by_model_id", {}).get(slug)
        if not isinstance(registry, dict) or not registry.get("prompt_file"):
            continue  # Unknown IDs must not be presented as involved advisors.
        used.add(slug)
        result.append({"slug": slug, "entry": registry,
                       "title": _text(row.get("title"), limit=160)})
    return result


def _meta_prompt(council: Any, meta: Any) -> str:
    """Resolve the exact Meta DNA through Screen-3 V8 when available.

    V8 no longer exposes ``self.meta_prompt`` and already supports the
    AOS-META-01 -> AOS-META-00 fallback when no per-slug file exists.
    Delegating to the council's authoritative resolver avoids a duplicate or
    inconsistent identity mapping between Screen 3 and Screen 5.
    """
    if meta is not None:
        if not isinstance(meta, dict) or not _META_SLUG.fullmatch(str(meta.get("slug", ""))):
            raise RoadmapError("Invalid meta_advisor slug")

    resolver = getattr(council, "_resolve_meta_advisor", None)
    if callable(resolver):
        resolved = resolver({"meta_advisor": meta})
        if not isinstance(resolved, dict):
            raise RoadmapError("Meta resolver returned no valid persona object")
        prompt = resolved.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise RoadmapError("Meta resolver returned an empty persona")
        return prompt.strip()

    # Compatibility with council engines predating Screen-3 V8.
    if meta is None or meta.get("slug") == "AOS-META-00":
        legacy = getattr(council, "meta_prompt", None)
        if not isinstance(legacy, str) or not legacy.strip():
            raise RoadmapError("No Meta persona available in legacy council")
        return legacy.strip()
    directory = Path(os.environ.get("META_PROMPTS_DIR", str(Path(os.environ.get(
        "ATHAR_ROOT", "/workspace/data/athar")) / "prompts" / "meta")))
    for target in (meta["slug"], "AOS-META-00" if meta["slug"] == "AOS-META-01" else ""):
        if not target:
            continue
        for suffix in (".md", ".txt"):
            path = directory / f"{target}{suffix}"
            if path.is_file():
                value = path.read_text(encoding="utf-8").strip()
                if value:
                    return value
    raise RoadmapError(f"Meta persona prompt is not installed: {meta['slug']}")


def _input(request: dict) -> dict:
    if not isinstance(request, dict):
        raise RoadmapError("Request must be a JSON object")
    # Accept flat RunPod job.input, and also the contract envelope for unit calls.
    candidate = request.get("input", request)
    data = candidate if isinstance(candidate, dict) else None
    if not data or data.get("type") != "advisory_consultation" or data.get("topic") != "roadmap":
        raise RoadmapError("Expected advisory_consultation / roadmap")
    if not isinstance(data.get("payload"), dict):
        raise RoadmapError("Missing payload object")
    if data.get("kind") not in ("generate", "regenerate"):
        raise RoadmapError("Unknown roadmap kind")
    return data


def _normalize_result_texts(value: Any) -> Any:
    """Non-mutating Screen 3 -> Screen 5 bridge for results:[{text}] and results:[str]."""
    if isinstance(value, list):
        return [_normalize_result_texts(x) for x in value]
    if isinstance(value, dict):
        return {key: (
            [r.get("text", "") if isinstance(r, dict) else r for r in raw]
            if key == "results" and isinstance(raw, list)
            else _normalize_result_texts(raw)
        ) for key, raw in value.items()}
    return value


def _output_key(value: Any) -> str:
    value = _normalize_result_texts(value)
    return _json(value) if value is not None else "null"


def _validate_generate_request(payload: dict) -> list[dict]:
    rows = payload.get("sprints")
    if not isinstance(rows, list) or not 1 <= len(rows) <= 12:
        raise RoadmapError("payload.sprints must contain between 1 and 12 entries")
    numbers = set()
    output = []
    for row in rows:
        if not isinstance(row, dict):
            raise RoadmapError("Each payload.sprints entry must be an object")
        number = _required_number(row.get("number"))
        if number in numbers:
            raise RoadmapError(f"Duplicate sprint {number}")
        numbers.add(number)
        item_output = row.get("output")
        if item_output is not None and not isinstance(item_output, dict):
            raise RoadmapError("Sprint output must be an object or null")
        output.append({"number": number, "output": _normalize_result_texts(item_output)})
    return sorted(output, key=lambda x: x["number"])


def _context(data: dict, rows: list[dict] | None = None) -> dict:
    p = data["payload"]
    return {k: _normalize_result_texts(p.get(k)) for k in (
        "organization", "programs", "track", "goal", "impact_map", "intervention"
    )} | ({"sprints": _normalize_result_texts(rows)} if rows is not None else {})


def _specialist_messages(council: Any, data: dict, advisors: list[dict], context: dict) -> tuple[list[dict], list[dict]]:
    messages, opinions = [], []
    for item in advisors:
        prompt = council._load_prompt(Path(os.environ.get("ADVISOR_PROMPTS_DIR",
            str(Path(os.environ.get("ATHAR_ROOT", "/workspace/data/athar")) / "prompts" / "advisors")))
            / item["entry"]["prompt_file"])
        task = {
            "task": "أعطِ رأيًا مستقلًا موجزًا لبناء خارطة الطريق. التزم بحدود Expert DNA الأصلي وبالمخرج المعتمد، ولا تخترع حقائق أو بيانات سابقة. لا تضع أرقام مستهدفات؛ يقترح المجلس المستهدفات التنفيذية لاحقًا. اكتب سطرين: REASONING|تبرير مهني مختصر، ثم RECOMMENDATION|أولوية عملية. اكتب بالعربية. لا تستخدم أسماء مستشارين أو تحاكِ محادثة.",
            "advisor_id": item["slug"],
            "specialization": item["title"],
            "context": context,
        }
        raw = _clean_model(council._generate("specialist", prompt, _json(task),
                                            int(os.getenv("ROADMAP_SPECIALIST_TOKENS", "420")),
                                            deterministic=True))
        reason, rec = "", ""
        for line in raw.splitlines():
            if line.startswith("REASONING|"):
                reason = _text(line.partition("|")[2], limit=750, arabic=True)
            elif line.startswith("RECOMMENDATION|"):
                rec = _text(line.partition("|")[2], limit=750, arabic=True)
        if not reason or not rec:
            # Specialist V2 was trained on advisory prose, not a line grammar.
            # When it answers in normal Markdown, quote substantive lines from
            # the actual independent opinion rather than inventing an answer.
            prose = []
            for line in raw.splitlines():
                candidate = re.sub(r"^\s*(?:#{1,6}\s*|[-*•]\s*|\d+[.)]\s*)", "", line).strip()
                candidate = re.sub(r"^(?:REASONING|RECOMMENDATION)\|", "", candidate)
                candidate = _text(candidate, limit=750, arabic=True)
                if candidate and len(candidate) >= 24 and candidate not in prose:
                    prose.append(candidate)
            if not reason and prose:
                reason = prose[0]
            if not rec:
                rec = next((x for x in prose if x != reason), "")
        if not reason or not rec:
            raise RoadmapError(f"Specialist opinion invalid: {item['slug']}")
        opinions.append({"advisor_id": item["slug"], "reasoning": reason, "recommendation": rec})
        messages.append({"from": item["slug"], "message": rec})
    return opinions, messages


def _meta_generate(
    council: Any,
    system: str,
    task: dict,
    tokens: int,
    *,
    sample: bool = False,
    block_non_arabic_scripts: bool = False,
) -> str:
    """Use the existing Meta adapter; avoid repeated identical greedy failures.

    The production AtharCouncilEngine._generate supports forbidden_token_regex:
    a logits processor excludes tokens whose decoded form contains Hangul,
    Han, Kana, or Cyrillic. The downstream text validator remains mandatory.
    Only retries sample: first attempt stays reproducible.
    """
    kwargs = {"deterministic": not sample, "repetition_penalty": 1.08}
    if block_non_arabic_scripts:
        kwargs["forbidden_token_regex"] = _INVALID_SCRIPTS.pattern
    return _clean_model(council._generate("meta", system, _json(task), tokens, **kwargs))


def _lines(raw: str) -> list[str]:
    return [re.sub(r"^[*•-]\s+", "", s.strip()).replace("｜", "|")
            for s in raw.splitlines() if s.strip()]


def _parse_indicator_line(line: str) -> dict:
    segments = line.split("|")
    if len(segments) < 4 or segments[0].strip() != "INDICATOR":
        raise RoadmapError("Indicator line must be INDICATOR|name|unit|target")
    # Permit a vertical bar in the label, but not in the unit/target.
    return _indicator({"name": "|".join(segments[1:-2]),
                       "unit": segments[-2].strip(), "target": segments[-1].strip()})


def _advisor_kpi_recovery_candidates(source: str) -> list[tuple[str, str, int]]:
    choices: list[tuple[str, str, int]] = []
    # These are deliverable types, *not* assumptions about completed work.
    if "قائمة تحقق" in source and "جاهزية" in source:
        choices.extend([
            ("عدد قوائم التحقق من الجاهزية المستكملة والموثقة", "number", 1),
            ("نسبة بنود قائمة التحقق من الجاهزية التي تم تقييمها وتوثيقها", "percent", 100),
        ])
    if "سجل ملاحظات" in source and "جاهزية" in source:
        choices.append(("عدد سجلات ملاحظات الجاهزية التي تم إعدادها وتوثيقها", "number", 1))
    if "وثيقة نطاق" in source:
        choices.append(("عدد وثائق نطاق العمل المكتملة والمقدمة للمراجعة", "number", 1))
    if "جدول مسؤوليات" in source:
        choices.append(("عدد جداول المسؤوليات المكتملة والموثقة", "number", 1))
    if "دليل استخدام" in source:
        choices.append(("عدد أدلة الاستخدام المكتملة والمراجعة", "number", 1))
    if "سجل تنفيذ" in source:
        choices.append(("عدد سجلات التنفيذ المكتملة والموثقة", "number", 1))
    if "سجل أدلة" in source:
        choices.append(("عدد سجلات الأدلة المنشأة والموثقة", "number", 1))
    if "سجل تغيير" in source:
        choices.append(("عدد سجلات التغيير المكتملة والموثقة", "number", 1))
    if "ملف أدلة نهائي" in source:
        choices.append(("عدد ملفات الأدلة النهائية المكتملة والموثقة", "number", 1))
    return choices


def _recover_single_advisor_kpi_line(
    line: str,
    output_text: str | None,
    used_names: set[str],
) -> tuple[str, bool]:
    if not output_text or not line.startswith("INDICATOR|"):
        return line, False
    parts = line.split("|")
    if len(parts) < 4:
        return line, False
    name = "|".join(parts[1:-2]).strip()
    if _ANY_ADVISOR_ID.search(name) or not _ADVISOR_AS_TASK.search(name):
        return line, False
    for replacement, unit, target in _advisor_kpi_recovery_candidates(output_text):
        if _norm(replacement) in used_names:
            continue
        # Keep the *normal* V9 validator authoritative.
        try:
            _indicator({"name": replacement, "unit": unit, "target": target})
        except RoadmapError:
            continue
        return f"INDICATOR|{replacement}|{unit}|{target}", True
    return line, False


def _recover_advisor_kpis_for_assigned_outputs(raw: str, rows: list[dict]) -> str:
    """Conservative repair for an *advisor-directed* KPI in whole-roadmap generation.

    A sprint KPI must measure an NGO deliverable, not tasks allocated to
    specialists. V9's validator correctly rejects the latter; merely allowing
    the word 'advisor' would publish invalid KPIs. Instead, when the backend's
    assigned output explicitly names a tangible artifact, replace ONLY the
    offending indicator with a proposed measure of that artifact. No new model
    call, no fabricated achieved result, and no change to other indicators.

    Deliberately narrow: unknown output types, advisor IDs, malformed line
    grammar, or exhausted distinct candidates keep the V9 retry/reject path.
    """
    outputs: dict[int, str] = {}
    for row in rows:
        output = row.get("output")
        if isinstance(output, dict):
            source = _text(output.get("text"), limit=1600)
            if source:
                outputs[row["number"]] = source

    lines = raw.splitlines()
    block: int | None = None
    used: dict[int, set[str]] = {}
    # Gather *all* other KPI names first, so the fix cannot create duplicates
    # even when the valid candidate appears later in the model response.
    for line in lines:
        if line.startswith("BEGIN_SPRINT|"):
            try:
                block = _required_number(line.partition("|")[2].strip())
            except RoadmapError:
                block = None
        elif line == "END_SPRINT":
            block = None
        elif block is not None and line.startswith("INDICATOR|"):
            parts = line.split("|")
            if len(parts) >= 4:
                name = "|".join(parts[1:-2]).strip()
                if not _ADVISOR_AS_TASK.search(name) and not _ANY_ADVISOR_ID.search(name):
                    used.setdefault(block, set()).add(_norm(name))

    changed = []
    block = None
    for idx, line in enumerate(lines):
        if line.startswith("BEGIN_SPRINT|"):
            try:
                block = _required_number(line.partition("|")[2].strip())
            except RoadmapError:
                block = None
            continue
        if line == "END_SPRINT":
            block = None
            continue
        if block not in outputs or not line.startswith("INDICATOR|"):
            continue
        replaced, did_replace = _recover_single_advisor_kpi_line(
            line, outputs[block], used.setdefault(block, set())
        )
        if did_replace:
            rep_name = replaced.split("|")[1]
            lines[idx] = replaced
            used[block].add(_norm(rep_name))
            changed.append(block)
    for number in sorted(set(changed)):
        print(f"[roadmap] sprint={number} grounded_advisor_kpi_recovery accepted", flush=True)
    return "\n".join(lines) if changed else raw


def _parse_batch(raw: str, numbers: list[int]) -> tuple[list[dict], str]:
    sprints, current, meta_message = [], None, ""
    for line in _lines(raw):
        if line.startswith("BEGIN_SPRINT|"):
            if current is not None:
                raise RoadmapError("Nested sprint block")
            current = {"number": _required_number(line.partition("|")[2]),
                       "tasks": [], "indicators": []}
            continue
        if line == "END_SPRINT":
            if current is None:
                raise RoadmapError("END_SPRINT without BEGIN_SPRINT")
            sprints.append(_validate_sprint(current, current["number"]))
            current = None
            continue
        if line.startswith("META_MESSAGE|"):
            message = _text(line.partition("|")[2], limit=1100, arabic=True)
            if message:
                meta_message = message
            continue
        if current is None:
            continue
        key, delim, val = line.partition("|")
        if not delim:
            raise RoadmapError("Unrecognized line in sprint block")
        if key == "TITLE":
            current["title"] = val
        elif key == "DESCRIPTION":
            current["description"] = val
        elif key == "TASK":
            current["tasks"].append(_parse_task_line(val))
        elif key == "INDICATOR":
            try:
                current["indicators"].append(_parse_indicator_line(line))
            except RoadmapError as exc:
                # Name the exact sprint and offending line in the *repair*
                # instruction. V6 only forwarded a generic validation error,
                # which caused the Meta model to repeat the same weak KPI.
                indicator_name = _text("|".join(line.split("|")[1:-2]), limit=160)
                raise RoadmapError(
                    f"Sprint {current['number']} indicator {indicator_name!r}: {exc}"
                ) from exc
        else:
            raise RoadmapError("Unknown sprint output field")
    if current is not None:
        raise RoadmapError("Unclosed sprint block")
    if [x["number"] for x in sprints] != numbers:
        raise RoadmapError(f"Sprint block numbers do not match: expected {numbers}")
    if not meta_message:
        raise RoadmapError("Meta Advisor message missing")
    return sprints, meta_message


def _parse_regeneration(raw: str, kind: str, existing: Any) -> tuple[dict, str]:
    tasks, indicator, message = [], None, ""
    for line in _lines(raw):
        if line.startswith("META_MESSAGE|"):
            message = _text(line.partition("|")[2], limit=1100, arabic=True)
        elif kind == "sprint" and line.startswith("TASK|"):
            tasks.append(_parse_task_line(line.partition("|")[2]))
        elif kind == "sprint_indicator" and line.startswith("INDICATOR|"):
            if indicator is not None:
                raise RoadmapError("Regeneration returned multiple indicators")
            indicator = _parse_indicator_line(line)
    if not message:
        raise RoadmapError("Meta Advisor message missing")
    if kind == "sprint":
        out = _validate_tasks(tasks)
        previous = [_norm(x.get("text") if isinstance(x, dict) else x) for x in existing]
        if previous == [_norm(x["text"]) for x in out]:
            raise RoadmapError("Regeneration returned unchanged task list")
        return {"tasks": out}, message
    if indicator is None:
        raise RoadmapError("Regeneration returned no indicator")
    if _norm(indicator["name"]) in {_norm(x) for x in existing}:
        raise RoadmapError("Regeneration repeated an existing indicator name")
    return indicator, message


def _task_advisory_insights(opinions: list[dict]) -> list[dict]:
    """Pass independent specialist advice to Meta without advisor handles.

    The transcript and advisor_reasonings still preserve the actual selected
    advisor IDs.  Those IDs and advisor titles have no operational reason to
    appear inside the task-list generation prompt, and encourage the model to
    generate steps like 'call AOS-FG-18' instead of NGO work.
    """
    result = []
    for opinion in opinions:
        item = {}
        for field in ("reasoning", "recommendation"):
            value = _text(opinion.get(field), limit=750, arabic=True)
            if value and not _ANY_ADVISOR_ID.search(value) and not _ADVISOR_AS_TASK.search(value):
                item[field] = value
        if item:
            result.append(item)
    return result


def _recover_valid_task_subset(raw: str, existing: list[Any]) -> tuple[dict, str]:
    """Keep only Meta's valid executable tasks, never author new model output.

    If at least 3 different new tasks remain, the response still matches the
    contract's single tasks[] rewrite. If fewer remain, reject and retry; no
    misleading success or invented deterministic fallback is allowed.
    """
    lines = _lines(raw)
    notes = [_text(line.partition("|")[2], limit=1100, arabic=True)
             for line in lines if line.startswith("META_MESSAGE|")]
    notes = [x for x in notes if x]
    if not notes:
        raise RoadmapError("Meta Advisor message missing")
    task_lines = [_parse_task_line(line.partition("|")[2]) for line in lines if line.startswith("TASK|")]
    if not task_lines:
        raise RoadmapError("No tasks to recover")
    valid, seen = [], set()
    for candidate in task_lines:
        try:
            task = _validate_tasks([candidate])[0]
        except RoadmapError:
            continue
        key = _norm(task["text"])
        if key not in seen:
            seen.add(key)
            valid.append(task)
    # The contract allows at least one, but 3-5 ensures a useful weekly list.
    if not 3 <= len(valid) <= 5:
        raise RoadmapError("Too few valid executable tasks after filtering")
    old_tasks = [_norm(x.get("text") if isinstance(x, dict) else x)
                 for x in existing]
    if old_tasks == [_norm(x["text"]) for x in valid]:
        raise RoadmapError("Regeneration returned unchanged task list")
    return {"tasks": valid}, notes[-1]


def _check_indicator_follows_reason(indicator: dict, reason: str) -> None:
    """On an explicit weekly-completion rewrite, block baseline/outcome ratios.

    The contract allows proposed numeric targets without benchmarks. This guard
    *only* checks that a completion-oriented user request receives a progress
    metric, not another measurement of the association's current finances.
    """
    if not _WEEKLY_COMPLETION_REASON.search(reason or ""):
        return
    if not _COMPLETION_WORDS.search(indicator["name"]):
        raise RoadmapError(
            "User requested a measurable sprint completion indicator, but the "
            "suggested name describes a baseline/outcome rather than completed work. "
            "Use a documented/approved/classified/completed deliverable."
        )


def _meta_context(advisors: list[dict], opinions: list[dict]) -> list[dict]:
    titles = {x["slug"]: x["title"] for x in advisors}
    return [{"slug": o["advisor_id"], "role": titles[o["advisor_id"]],
             "reasoning": o["reasoning"], "recommendation": o["recommendation"]} for o in opinions]


def _meta_system(persona: str) -> str:
    """V9 engine: change instructions only, never parsing/validation/retries."""
    return persona + "\n\n" + (
        "أنت تقود مجلس خارطة الطريق طبقًا لعقد Screen 5. المخرج الذي حدده Backend لكل سبرينت "
        "هو المرجع الملزم، وليس مثالًا يجب نسخه. لا تغيّر output أو phase أو results. "
        "مفاتيح بيانات JSON تقنية وللقراءة فقط؛ لا تحول أسماءها ولا مسارات الحقول "
        "إلى عناوين أو مهام أو مؤشرات أو رسائل للمجلس. "
        "إذا تكرر المخرج عبر أسابيع، تقدّم تدريجيًا بدل تكرار الأعمال. "
        "المهام موجهة لفريق الجمعية لا للمستشارين: لا تُدرج رموز AOS- أو كلمة مستشار/خبير "
        "داخل TITLE أو DESCRIPTION أو TASK أو INDICATOR. حوّل الرأي الاستشاري إلى عمل مؤسسي "
        "من نفس مجال المشروع. لا تنقل أعمالًا مالية إلى تدخل تعليمي أو صحي أو لقياس الأثر، "
        "ولا تنقل مثالًا من مشروع آخر؛ استمد كل عمل من المخرج المعين والهدف وبرامج الجمعية. "
        "اكتب لكل أسبوع 3-5 مهام بأفعال واضحة قابلة للتنفيذ في خمسة أيام عمل، مرتبة "
        "حسب اعتماد كل خطوة على التي قبلها، وكل مهمة تُنتج مستندًا أو سجلًا أو إجراءً يمكن التحقق منه. "
        "اكتب 3-5 مؤشرات تخص مخرج ذلك الأسبوع تحديدًا؛ اجعل أسماءها تذكر الشيء المَقيس "
        "مثل النموذج أو سجل المصادر أو ملاحظات الاختبار أو التقرير بحسب المخرج الحقيقي. "
        "لا تنسخ مؤشرات نموذجية ثابتة من التعليمات أو سبرينت آخر، ولا تعتمد مؤشرًا عامًا "
        "مثل عدد مخرجات العمل أو عدد العناصر المنجزة أو نسبة اكتمال المخرج دون تحديد ما هو المخرج. "
        "يمكن تكرار مؤشر فقط عندما يقيس فعلًا نفس المخرج المتدرج، وبمستهدف مناسب لكل أسبوع. "
        "اختر مستهدفات عددية أسبوعية معقولة بصفتها مقترحات، ولا تدّعِ أنها نتائج محققة "
        "أو تتوفر للجمعية سجلات غير معروفة. لا تستنتج علاقة سببية أو نسب أثر من دون أدلة. "
        "الوحدات المسموحة percent وnumber وmultiplier؛ اسم يبدأ بنسبة وحدته percent "
        "واسم يبدأ بعدد وحدته number؛ النسبة المئوية 90 تُكتب 90 لا 0.9. "
        "لا تستخدم مؤشرات غامضة مثل التوصيات المؤثرة أو التوصيات المؤجلة أو تغطية التمويل المؤقتة. "
        "اختصر أسماء المشاريع والمنهجيات الطويلة في الجملة الواحدة، ولا تكرر 'ضمن' "
        "أو اسم المنظومة أو اسم المنهجية مرتين في نفس المهمة. راجع سلامة الإملاء والتركيب العربي. "
        "META_MESSAGE هي توصية مستقبلية تشرح قرار ترتيب الأعمال؛ لا تكتب فيها أن الجمعية "
        "أنجزت أو اعتمدت الأعمال أو أثبتت النتائج قبل تنفيذ خارطة الطريق. "
        "لو المخرج يستلزم اعتمادًا، اكتب مهامًا ترفع مسودة للجهة المخولة بالمراجعة، "
        "دون الادعاء بحصول الاعتماد. "
        "لا تذكر أسماء مستشارين في محادثة المجلس إلا بالـslug المختار، "
        "واكتب رسالة الميتا بصوت meta_advisor. لا تخرج JSON. "
        "اكتب باللغة العربية الفصحى، والتزم ببروتوكول السطور المطلوب دون تفسيرات إضافية."
    )


def _indicator_examples_for_output(output: Any) -> list[str]:
    """V9 prompt hints, grounded in THIS output, never reusable copyable KPIs.

    The previous fixed 'INDICATOR|...|unit|target' examples were copied by Qwen
    into many unrelated sprints (12 different labels across 36 KPI rows).
    Return *measurement dimensions* only; Meta authors the real KPI wording.
    This changes no model-call count and no response processing.
    """
    title = _text((output or {}).get("text"), limit=1000) if isinstance(output, dict) else ""
    hints: list[str] = []
    cues = [
        (("خط أساس", "خط الأساس"), "قِس توثيق بيانات خط الأساس ومصادرها"),
        (("فجوات بيانات", "فجوات البيانات"), "قِس فجوات البيانات التي حُصرت ووُثقت"),
        (("قاموس مؤشرات", "تعريف كل مؤشر"), "قِس تعريفات المؤشرات المكتوبة وارتباطها بمصادر التحقق"),
        (("أسئلة تقييم", "سؤال التقييم"), "قِس أسئلة التقييم المكتوبة والمرتبطة بالنتائج المستهدفة"),
        (("نموذج جمع", "أداة جمع", "أدوات جمع"), "قِس حقول أداة جمع البيانات التي جُهزت أو اختُبرت بحسب المرحلة"),
        (("دليل تعبئة", "طريقة تسجيل", "دليل جمع"), "قِس تعليمات تعبئة الحقول والتحقق من صحتها"),
        (("اختبار نموذج", "اختبار أداة", "اختبارها", "السجلات المتاحة"), "قِس حالات الاختبار والملاحظات المسجلة أو المعالجة"),
        (("ملف بيانات أولي", "ملف البيانات الأولي"), "قِس القيم المدخلة في ملف البيانات الأولي"),
        (("سجل مصدر", "مصدر لكل قيمة", "توثيق المصادر"), "قِس القيم المربوطة بدليل مصدر قابل للتحقق"),
        (("جودة البيانات", "فحص جودة", "القيم الناقصة", "غير المتسقة"), "قِس مخالفات جودة البيانات التي فُحصت وسُجلت أو عولجت"),
        (("سجل معالجة", "ما تم تصحيحه"), "قِس سجلات المعالجة والتصحيحات الموثقة"),
        (("مصفوفة", "تربط كل برنامج"), "قِس الروابط الموثقة بين البرامج والمؤشرات والنتائج في المصفوفة"),
        (("مذكرة تحليل", "تحليل مساهمة"), "قِس الاستنتاجات التحليلية المدعومة بأدلة واضحة"),
        (("ملخص نتائج", "صياغة النتائج", "النتائج الأولية"), "قِس نتائج الملخص التي لها مؤشر ومصدر تحقق"),
        (("قائمة بالأدلة", "أدلة تدعم", "دليل متاح"), "قِس الأدلة المفهرسة أو المرتبطة بنتائج موثقة"),
        (("سجل مراجعة", "ملاحظات المراجعة", "تحديث النتائج"), "قِس ملاحظات المراجعة والتعديلات الموثقة"),
        (("سجل توصيات", "توصيات التحسين"), "قِس التوصيات الموثقة التي لها سبب أو دليل ومجال تطبيق"),
        (("جدول متابعة", "خطة متابعة", "قالب تقرير دوري"), "قِس بنود المتابعة المسندة لمُسؤول ومصدر تحقق"),
        (("تقرير MEAL", "تقرير ختامي", "التقرير النهائي"), "قِس أقسام التقرير النهائي ومراجعها المكتملة"),
        (("خطة تنويع", "مصادر الدخل"), "قِس مصادر الدخل البديلة التي وُثقت في الخطة وبنود مراجعتها"),
        (("خطة",), "قِس بنود الخطة المكتوبة والمرسلة للمراجعة حسب الصلاحية"),
    ]
    for keywords, hint in cues:
        if any(key in title for key in keywords) and hint not in hints:
            hints.append(hint)
        if len(hints) == 3:
            break
    if not hints:
        hints = ["حدد شيئًا معدودًا ومسمى في المخرج المعين وقِس ما أُنجز منه خلال الأسبوع"]
    if len(hints) < 3:
        hints.append("أضف مقياسًا لنسبة اكتمال جزء محدد بالاسم من المخرج، لا 'المخرج' بصفة عامة")
    if len(hints) < 3:
        hints.append("أضف مقياسًا لعدد عناصر المخرج التي استوفت شرط مراجعة أو توثيق واضح")
    return hints[:3]


def _execution_focus_for_output(output: Any) -> str:
    """Ground instructions without leaking source JSON keys to the model."""
    title = _text((output or {}).get("text"), limit=1000) if isinstance(output, dict) else ""
    if "ختامي" in title or "تقرير MEAL" in title or "التقرير النهائي" in title:
        return "اجمع الاستنتاجات الموثقة والتوصيات السابقة في التقرير الختامي؛ لا تعد جمع البيانات من البداية."
    if "جدول متابعة" in title or "خطة متابعة" in title or "قالب تقرير دوري" in title:
        return "حدد دورية المتابعة، ومسؤولية تحديث كل مؤشر، ومصدر تحقق قابل للاستخدام."
    if "سجل مراجعة" in title or "تحديث النتائج" in title:
        return "وثق ملاحظات المراجعة والتعديلات على النتائج، مع الإبقاء على روابط الأدلة."
    if "فحص جودة" in title or "سجل معالجة" in title:
        return "اكتشف مشكلات جودة البيانات وسجل تصحيحها أو تأجيلها مع المبررات."
    if "ملف بيانات أولي" in title:
        return "أنشئ الملف الأولي وسجل مصادر القيم؛ لا ترجع إلى إعداد قاموس المؤشرات من الصفر."
    if "اختبار" in title and ("نموذج" in title or "أداة" in title):
        return "اختبر أداة الجمع على البيانات المتاحة وسجل التعديلات المطلوبة؛ لا تصمم الأداة مجددًا."
    if "مذكرة تحليل" in title or "مصفوفة" in title:
        return "حلل البيانات المتاحة واربط الاستنتاجات بمصادرها، ولا تدّع أثرًا سببيًا غير مثبت."
    if "تقييم" in title or "دروس" in title or "نتائج" in title:
        return "حلل أدلة التنفيذ وصغ نتائج أسبوعية مدعومة بمؤشرات ومصادر واضحة."
    if "خطة" in title:
        return "حوّل المعطيات المتاحة إلى مسودة خطة قابلة للمراجعة وارفعها لصاحب الصلاحية عند الحاجة."
    if "تقرير" in title:
        return "أنجز التقرير المذكور في المخرج واربط فقراته بمصادر البيانات المتاحة."
    return "نفذ خطوات محددة تنتج المخرج المعين وتخدم نتائجه خلال أيام العمل الخمسة."


def _repair_colliding_tasks(
    *,
    council: Any,
    system: str,
    data: dict,
    sprint: dict,
    source: dict,
    prior_rows: list[dict],
    opinions: list[dict],
    collision: str,
    repair_budget: dict[int, int],
) -> tuple[dict, str]:
    """Ask the *actual Meta model* for only the offending task list.

    Do not expose the full earlier task wording to the model: feeding rejected
    tasks back as examples made it copy them in earlier builds.  We provide
    authoritative output/results and previous stage titles, not task text.
    This operates inside the same job, using the already loaded Meta adapter.
    No synthetic tasks are inserted, and failed repair cannot be published.
    """
    number = sprint["number"]
    request = {
        "task": (
            "أعد صياغة مهام السبرينت المحدد فقط؛ الموديل كرر مهام سبرينت أقدم. "
            "اكتب 3 إلى 5 مهام جديدة ملموسة، مميزة لهذا السبرينت ومخرجه المحدد من النظام، "
            "يمكن لفريق الجمعية إنجازها خلال خمسة أيام عمل. "
            "لا تكتب عنوانًا أو وصفًا أو مؤشرات أو تغيّر المخرج. "
            "إذا كان المخرج متعلقًا بالتقييم، أنجز تحليل الأدلة والتقييم نفسه. "
            "إذا كان المخرج تقريرًا ختاميًا، اجمع نتائج التقييم واكتب التقرير وخطة المتابعة. "
            "اجعل القائمة تنتج artifact ملموسًا مثل مستند أو مصفوفة أو خطة، لا مجرد إعادة جمع عامة. "
            "تجنب تكرار أعمال السبرينتات السابقة ولا تخترع سجلات أو نتائج غير مذكورة. "
            "لا تُعيّن مستشارًا للتنفيذ، ولا تستخدم أي أكواد مستشارين في المهام. "
            "الكتابة بالعربية الفصحى وببروتوكول السطور فقط."
        ),
        "collision_diagnostic": collision,
        "sprint_to_rewrite": {
            "number": number,
            "output": source.get("output"),
            "title": sprint["title"],
            "description": sprint["description"],
        },
        "output_execution_focus": _execution_focus_for_output(source.get("output")),
        "goal": data["payload"].get("goal"),
        "intervention": {"title": (data["payload"].get("intervention") or {}).get("title")}
        if isinstance(data["payload"].get("intervention"), dict) else None,
        "independent_advisor_insights": _task_advisory_insights(opinions),
        "prior_stage_headings": [
            {"number": x["number"], "title": x["title"]}
            for x in prior_rows
        ],
        "required_output_format": (
            "TASK|مهمة عملية خاصة بمخرج السبرينت\n"
            "TASK|مهمة لاحقة تكمل الأولى\n"
            "TASK|مهمة تنتج جزءًا قابلًا للتحقق من المخرج\n"
            "META_MESSAGE|تفسير عربي موجز للتعديل"
        ),
    }
    max_per_sprint = max(1, min(3, int(os.getenv("ROADMAP_COLLISION_REPAIR_ATTEMPTS", "2"))))
    remaining = repair_budget.get(number, max_per_sprint)
    if remaining <= 0:
        raise RoadmapError(f"Sprint {number} focused repair budget exhausted within this job")
    attempts = min(2, remaining)
    last_error = collision
    for attempt in range(attempts):
        repair_budget[number] = repair_budget.get(number, max_per_sprint) - 1
        payload = dict(request)
        if attempt:
            payload["repair_instruction"] = (
                "الصياغة السابقة لم تحقق شرط التميز: " + last_error + ". "
                "غيّر نوع الأعمال وأفعال التنفيذ واربط كل مهمة مباشرة بإنتاج المخرج، "
                "ولا تكرر مراحل جمع البيانات العامة من سبرينتات سابقة."
            )
        raw = _meta_generate(
            council, system, payload,
            int(os.getenv("ROADMAP_REPAIR_TASK_TOKENS", "850")),
            sample=True,
            block_non_arabic_scripts=True,
        )
        try:
            _require_generated_arabic_quality(raw)
            suggestion, note = _parse_regeneration(raw, "sprint", sprint["tasks"])
            tasks = suggestion["tasks"]
            if not 3 <= len(tasks) <= 5:
                raise RoadmapError("Focused repair must return 3-5 tasks")
            _check_council_message(note, {o["advisor_id"] for o in opinions})
            repaired = {**sprint, "tasks": tasks}
            _check_historical_lookback(repaired, {
                "output": source.get("output"),
                "organization": data["payload"].get("organization"),
                "goal": data["payload"].get("goal"),
            })
            _check_recent_history(repaired, prior_rows)
            print(
                f"[roadmap] focused task repair succeeded for sprint {number} "
                f"(attempt {attempt + 1}/{attempts})", flush=True,
            )
            return repaired, note
        except RoadmapError as exc:
            last_error = str(exc)
            print(
                f"[roadmap] focused task repair sprint={number} "
                f"attempt={attempt + 1}/{attempts} rejected: {last_error}",
                flush=True,
            )
    raise RoadmapError(
        f"Sprint {number} task collision could not be repaired: {last_error}"
    )


def _build_sprint_batch_task(
    *,
    data: dict,
    advisors: list[dict],
    opinions: list[dict],
    rows: list[dict],
    completed: list[dict],
    output_by_number: dict[int, Any],
) -> dict[str, Any]:
    return {
        "task": (
            "أنشئ سبرينت لكل رقم معتمد، اعتمادًا على نص المخرج ونتائجه في بيانات السبرينت. "
            "لكل سبرينت عنوان ووصف قصير و3-5 مهام متسلسلة ملموسة لفريق الجمعية و3-5 مؤشرات تقيس إنجاز المخرج. "
            "اعرض محتوى الإنتاج المطلوب فعليًا، وليس ما ينبغي على المستشارين فعله أو مجرد تلخيص آرائهم. "
            "لا تنشئ أسماء مستشارين ولا مهام للتواصل معهم. "
            "كل مؤشر لازم يقيس ملفًا أو جزءًا مسمّى وقابلًا للتوثيق خلال أيام العمل الخمسة. "
            "لا تكتب مؤشرات غامضة مثل التوصيات المؤثرة أو التوصيات المؤجلة أو التغطية المؤقتة للتمويل. "
            "المستهدفات أرقام تنفيذية مقترحة لهذا الأسبوع وليست نتائج مسجلة. "
            "اكتب مؤشرات تختلف باختلاف المخرج؛ لا تكرر الأسماء العامة عبر الأسابيع. "
            "لا تنقل تعليمات التعامل مع الحقول البرمجية إلى مهام الجمعية. "
            "لا تكرر اسم البرنامج أو المنهجية مرتين في الجملة الواحدة. "
            "حتى عندما تكون مخرجات السبرينتات مختلفة، ممنوع نسخ قائمة المهام نفسها أو تكرار ثلاث مهام منها. "
            "إذا اختلفت مراحل العمل، فلا تجعل مرحلة التحليل تعيد الجمع، "
            "ولا تجعل مرحلة المراجعة تعيد إعداد الوثيقة، ولا تجعل المرحلة الختامية "
            "تُنشئ العمل من البداية؛ التدرج يتحدد بحسب المخرج المعيّن فعلًا. "
            "إذا تكرر المخرج في أكثر من سبرينت، طوّر العمل تدريجيًا حسب output_occurrence. "
            "استعن بإرشادات التركيز الخاصة بكل أسبوع، لكن لا تنقل أسماء مفاتيح بيانات الطلب إلى الإجابة. "
            "لا ترجع حقول output/results/phase ولا تضف أو تحذف أرقام السبرينت."
        ),
        "context": _context(data),
        "advisors": _meta_context(advisors, opinions),
        # Prior tasks are used by _check_recent_history, but should NOT be
        # included verbatim in the prompt: Meta had copied their wording.
        "previous_sprints_summary": [
            {"number": x["number"], "title": x["title"],
             "output_text": _text(
                 (output_by_number.get(x["number"]) or {}).get("text"),
                 limit=260,
             )}
            for x in completed[-4:]
        ],
        "sprints_to_write": rows,
        "execution_focus_by_sprint": {
            str(row["number"]): _execution_focus_for_output(row["output"])
            for row in rows
        },
        "indicator_measurement_focus_by_sprint": {
            str(x["number"]): _indicator_examples_for_output(x["output"])
            for x in rows
        },
        "required_output_format": (
            f"BEGIN_SPRINT|{rows[0]['number']}\nTITLE|عنوان محدد للمخرج\nDESCRIPTION|جملة تصف العمل المستقبلي\n"
            "TASK|خطوة عمل محددة\nTASK|خطوة ثانية تتقدم في إعداد المخرج\nTASK|خطوة توثق جزءًا من المخرج\n"
            "INDICATOR|اسم مؤشر خاص بالمخرج|number|1\n"
            "INDICATOR|اسم آخر لمقياس مختلف من نفس المخرج|percent|90\n"
            "INDICATOR|اسم ثالث مرتبط بالمخرج|number|2\n"
            "END_SPRINT\nكرر البنية لكل رقم بمحتوى حقيقي مختلف؛ جميع عبارات القالب للتوضيح فقط ممنوع نسخها حرفيًا. "
            "واختم بسطر META_MESSAGE|توصية المجلس المستقبلية بشأن ترتيب العمل"
        ),
    }


def _meta_generate_stream(
    council: Any,
    system: str,
    task: dict,
    tokens: int,
    *,
    sample: bool = False,
    block_non_arabic_scripts: bool = False,
) -> Iterator[str]:
    kwargs = {"deterministic": not sample, "repetition_penalty": 1.08}
    if block_non_arabic_scripts:
        kwargs["forbidden_token_regex"] = _INVALID_SCRIPTS.pattern
    if hasattr(council, "_generate_stream"):
        yield from council._generate_stream("meta", system, _json(task), tokens, **kwargs)
        return
    yield council._generate("meta", system, _json(task), tokens, **kwargs)


def _make_stream_event(
    event_type: str,
    *,
    run_id: str,
    consultation_id: str,
    sequence: int,
    sprint_number: int | None = None,
    **fields: Any,
) -> dict[str, Any]:
    event: dict[str, Any] = {
        "schema_version": SCREEN5_STREAM_SCHEMA_VERSION,
        "event": event_type,
        "run_id": run_id,
        "consultation_id": consultation_id,
        "event_id": f"{run_id}:{sequence}",
        "sequence": sequence,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "sprint_number": sprint_number,
    }
    for key, value in fields.items():
        if value is not None or key in ("failure",):
            event[key] = value
    return event


class _IncrementalRoadmapParser:
    """Line-by-line incremental validator for streamed Screen 5 Meta output."""

    def __init__(
        self,
        numbers: list[int],
        row_by_number: dict[int, dict],
        context_meta: dict[str, Any],
    ) -> None:
        self._numbers = list(numbers)
        self._row_by_number = row_by_number
        self._context_meta = context_meta
        self._raw_buf = ""
        self._line_buf = ""
        self._in_think = False
        self._sprint_idx = 0
        self._current: dict[str, Any] | None = None
        self._sprints: list[dict] = []
        self._meta_message = ""
        self.last_sprint_number: int | None = numbers[0] if numbers else None

    def _sprint_context(self, number: int) -> dict[str, Any]:
        row = self._row_by_number.get(number) or {}
        return {
            "output": row.get("output"),
            "organization": self._context_meta.get("organization"),
            "goal": self._context_meta.get("goal"),
        }

    def _output_text(self, number: int) -> str | None:
        row = self._row_by_number.get(number) or {}
        output = row.get("output")
        if isinstance(output, dict):
            return _text(output.get("text"), limit=1600) or None
        return None

    def feed(self, chunk: str) -> list[tuple[str, int, dict[str, Any]]]:
        if chunk:
            self._raw_buf += str(chunk)
        while self._raw_buf:
            if self._in_think:
                close_match = re.search(r"</think>", self._raw_buf, re.I)
                if close_match:
                    self._raw_buf = self._raw_buf[close_match.end():]
                    self._in_think = False
                    continue
                if len(self._raw_buf) > 7:
                    self._raw_buf = self._raw_buf[-7:]
                break
            open_match = re.search(r"<think>", self._raw_buf, re.I)
            if open_match:
                self._line_buf += self._raw_buf[:open_match.start()]
                self._raw_buf = self._raw_buf[open_match.end():]
                self._in_think = True
                continue
            tail_start = max(0, len(self._raw_buf) - 7)
            lt_pos = self._raw_buf.rfind("<", tail_start)
            if lt_pos >= 0 and "<think>".startswith(self._raw_buf[lt_pos:].lower()):
                self._line_buf += self._raw_buf[:lt_pos]
                self._raw_buf = self._raw_buf[lt_pos:]
                break
            self._line_buf += self._raw_buf
            self._raw_buf = ""
            break

        if "\r" in self._line_buf:
            self._line_buf = self._line_buf.replace("\r\n", "\n").replace("\r", "\n")

        actions: list[tuple[str, int, dict[str, Any]]] = []
        while "\n" in self._line_buf:
            raw_line, self._line_buf = self._line_buf.split("\n", 1)
            actions.extend(self._process_raw_line(raw_line))
        return actions

    def finish(self) -> tuple[list[tuple[str, int, dict[str, Any]]], list[dict], str]:
        if self._raw_buf and not self._in_think:
            self._line_buf += self._raw_buf
        self._raw_buf = ""
        actions: list[tuple[str, int, dict[str, Any]]] = []
        if "\r" in self._line_buf:
            self._line_buf = self._line_buf.replace("\r\n", "\n").replace("\r", "\n")
        while "\n" in self._line_buf:
            raw_line, self._line_buf = self._line_buf.split("\n", 1)
            actions.extend(self._process_raw_line(raw_line))
        if self._line_buf:
            tail = self._line_buf
            self._line_buf = ""
            actions.extend(self._process_raw_line(tail))
        if self._current is not None:
            raise RoadmapError("Unclosed sprint block")
        if [x["number"] for x in self._sprints] != self._numbers:
            raise RoadmapError(f"Sprint block numbers do not match: expected {self._numbers}")
        if not self._meta_message:
            raise RoadmapError("Meta Advisor message missing")
        return actions, self._sprints, self._meta_message

    def _maybe_emit_header(self, cur: dict[str, Any]) -> list[tuple[str, int, dict[str, Any]]]:
        if cur["header_emitted"] or cur["title"] is None or cur["description"] is None:
            return []
        cur["header_emitted"] = True
        return [(
            "sprint_header_completed",
            cur["number"],
            {"title": cur["title"], "description": cur["description"]},
        )]

    def _process_raw_line(self, raw_line: str) -> list[tuple[str, int, dict[str, Any]]]:
        cleaned = re.sub(r"```(?:text|txt|json|markdown|md)?\s*|```", "", raw_line, flags=re.I)
        line = re.sub(r"^[*•-]\s+", "", cleaned.strip()).replace("｜", "|")
        if not line:
            return []

        if line.startswith("BEGIN_SPRINT|"):
            if self._current is not None:
                raise RoadmapError("Nested sprint block")
            number = _required_number(line.partition("|")[2])
            self.last_sprint_number = number
            if self._sprint_idx >= len(self._numbers) or number != self._numbers[self._sprint_idx]:
                raise RoadmapError(f"Sprint block numbers do not match: expected {self._numbers}")
            self._current = {
                "number": number,
                "title": None,
                "description": None,
                "header_emitted": False,
                "tasks": [],
                "indicators": [],
                "task_norms": set(),
                "indicator_norms": set(),
                "advisor_kpi_recovered": False,
            }
            return [("sprint_started", number, {"sprint": {"number": number}})]

        if line == "END_SPRINT":
            if self._current is None:
                raise RoadmapError("END_SPRINT without BEGIN_SPRINT")
            sprint_obj = _validate_sprint(self._current, self._current["number"])
            _check_historical_lookback(sprint_obj, self._sprint_context(sprint_obj["number"]))
            self._sprints.append(sprint_obj)
            self._sprint_idx += 1
            recovered_flag = self._current["advisor_kpi_recovered"]
            self._current = None
            return [(
                "sprint_parsed",
                sprint_obj["number"],
                {"sprint": sprint_obj, "advisor_kpi_recovered": recovered_flag},
            )]

        if line.startswith("META_MESSAGE|"):
            _require_generated_arabic_quality(line)
            message = _text(line.partition("|")[2], limit=1100, arabic=True)
            if message:
                self._meta_message = message
            return []

        if self._current is None:
            return []

        cur = self._current
        num = cur["number"]
        key, delim, val = line.partition("|")
        if not delim:
            raise RoadmapError("Unrecognized line in sprint block")

        _require_generated_arabic_quality(line)
        ctx = self._sprint_context(num)

        if key == "TITLE":
            title = _text(val, limit=130, arabic=True)
            if not title:
                raise RoadmapError(f"Sprint {num} missing Arabic title or description")
            if _ANY_ADVISOR_ID.search(title):
                raise RoadmapError(f"Sprint {num} title/description contains advisor ID")
            _check_historical_lookback({"title": title}, ctx)
            cur["title"] = title
            return self._maybe_emit_header(cur)

        if key == "DESCRIPTION":
            desc = _text(val, limit=650, arabic=True)
            if not desc:
                raise RoadmapError(f"Sprint {num} missing Arabic title or description")
            if _ANY_ADVISOR_ID.search(desc):
                raise RoadmapError(f"Sprint {num} title/description contains advisor ID")
            _check_historical_lookback({"description": desc}, ctx)
            cur["description"] = desc
            return self._maybe_emit_header(cur)

        if key == "TASK":
            if not cur["header_emitted"]:
                raise RoadmapError(f"Sprint {num} missing Arabic title or description")
            if len(cur["tasks"]) >= 5:
                raise RoadmapError(f"Sprint {num} should have 3-5 tasks")
            parsed = _parse_task_line(val)
            clean = _text(parsed.get("text"), limit=360, arabic=True)
            if not clean:
                raise RoadmapError("Empty/invalid task text")
            if _ANY_ADVISOR_ID.search(clean) or _ADVISOR_AS_TASK.search(clean):
                raise RoadmapError("Task is about calling an advisor, not an executable NGO action")
            normed = _norm(clean)
            if normed in cur["task_norms"]:
                raise RoadmapError("Duplicate tasks in sprint")
            task_obj = {
                "text": clean,
                "planned_percent": _planned_percent(parsed.get("planned_percent")),
            }
            _check_historical_lookback({"tasks": [task_obj]}, ctx)
            task_idx = len(cur["tasks"])
            cur["tasks"].append(task_obj)
            cur["task_norms"].add(normed)
            return [("task_completed", num, {"task_index": task_idx, "task": task_obj})]

        if key == "INDICATOR":
            if not cur["header_emitted"]:
                raise RoadmapError(f"Sprint {num} missing Arabic title or description")
            if len(cur["indicators"]) >= 5:
                raise RoadmapError(f"Sprint {num} should have 3-5 indicators")
            effective_line, recovered = _recover_single_advisor_kpi_line(
                line, self._output_text(num), cur["indicator_norms"]
            )
            if recovered:
                cur["advisor_kpi_recovered"] = True
                print(f"[roadmap] sprint={num} grounded_advisor_kpi_recovery accepted", flush=True)
            try:
                ind_obj = _parse_indicator_line(effective_line)
            except RoadmapError as exc:
                indicator_name = _text("|".join(line.split("|")[1:-2]), limit=160)
                raise RoadmapError(
                    f"Sprint {num} indicator {indicator_name!r}: {exc}"
                ) from exc
            normed = _norm(ind_obj["name"])
            if normed in cur["indicator_norms"]:
                raise RoadmapError(f"Sprint {num} has duplicate indicators")
            _check_historical_lookback({"indicators": [ind_obj]}, ctx)
            ind_idx = len(cur["indicators"])
            cur["indicators"].append(ind_obj)
            cur["indicator_norms"].add(normed)
            extra = {"indicator_index": ind_idx, "indicator": ind_obj}
            if recovered:
                extra["recovery_code"] = "ADVISOR_KPI_RECOVERED"
            return [("indicator_completed", num, extra)]

        raise RoadmapError("Unknown sprint output field")


def _write_sprint_batch(
    *,
    data: dict,
    council: Any,
    advisors: list[dict],
    system: str,
    opinions: list[dict],
    rows: list[dict],
    completed: list[dict],
    output_by_number: dict[int, Any],
    repair_budget: dict[int, int] | None = None,
) -> tuple[list[dict], list[str]]:
    """Generate a validated batch; isolate failures without returning partials.

    Multi-sprint batches get two attempts. If they still fail, split them and
    re-generate each failed portion independently. One-sprint batches receive
    up to three attempts with precise repair guidance. Earlier accepted
    sprints remain in-memory only until the *entire* request succeeds.
    """
    if repair_budget is None:
        repair_budget = {}
    numbers = [x["number"] for x in rows]
    payload = data["payload"]
    task = _build_sprint_batch_task(
        data=data, advisors=advisors, opinions=opinions,
        rows=rows, completed=completed, output_by_number=output_by_number,
    )
    attempts = (2 if len(rows) > 1 else max(
        1, min(4, int(os.getenv("ROADMAP_SINGLE_SPRINT_ATTEMPTS", "3")))
    ))
    error = None
    for attempt in range(attempts):
        candidate = dict(task)
        if error:
            candidate["repair_instruction"] = (
                f"المحاولة السابقة رُفضت: {error}. أعد السبرينتات المطلوبة كاملة بالأرقام نفسها، "
                "واستبدل المؤشر الضعيف بمؤشر يقيس مستندًا أو عنصرًا منجزًا من المخرج المخصص للسبرينت. "
                "إرشادات القياس الخاصة بكل سبرينت أفكار لتحديد ما يُقاس وليست نصوص مؤشرات تُنسخ حرفيًا. "
                "إذا سبب الرفض هو تكرار المهام مع سبرينت آخر، فأعد كتابة 3-5 مهام مختلفة مرتبطة "
                "بمخرج كل سبرينت وبخطوة تقدّم جديدة؛ لا تنسخ مهام previous_sprints_summary أو سبرينت آخر في الدفعة. "
                "أعد كتابة 3-5 مؤشرات سليمة لكل سبرينت ولا تكرر الأسماء داخل السبرينت."
            )
        raw = _meta_generate(
            council, system, candidate,
            int(os.getenv("ROADMAP_META_TOKENS", "1900")),
            sample=(attempt > 0),
            block_non_arabic_scripts=True,
        )
        try:
            _require_generated_arabic_quality(raw)
            # Retain the V9 parser/validator and its retry budget. Only a KPI
            # about advisor activity with a clear backend-assigned deliverable
            # receives a narrow, traceable replacement before strict parsing.
            raw = _recover_advisor_kpis_for_assigned_outputs(raw, rows)
            generated, note = _parse_batch(raw, numbers)
            _check_council_message(note, {a["slug"] for a in advisors})
            prior_rows = [
                {**p, "output_key": _output_key(output_by_number[p["number"]])}
                for p in completed
            ]
            repair_notes = []
            for index, (sprint, source) in enumerate(zip(generated, rows)):
                _check_historical_lookback(sprint, {
                    "output": source["output"],
                    "organization": payload.get("organization"),
                    "goal": payload.get("goal"),
                })
                current = {**sprint, "output_key": _output_key(source["output"])}
                try:
                    _check_recent_history(current, prior_rows)
                except RoadmapError as collision:
                    # Repair only task duplication. Invalid indicators, missing
                    # sprints etc. still follow the existing retry/isolation.
                    if "repeats" not in str(collision) or "sprint tasks" not in str(collision):
                        raise
                    repaired, repair_note = _repair_colliding_tasks(
                        council=council, system=system, data=data,
                        sprint=sprint, source=source, prior_rows=prior_rows,
                        opinions=opinions, collision=str(collision),
                        repair_budget=repair_budget,
                    )
                    _check_council_message(repair_note, {a["slug"] for a in advisors})
                    generated[index] = repaired
                    current = {**repaired, "output_key": _output_key(source["output"])}
                    repair_notes.append(repair_note)
                prior_rows.append(current)
            return generated, [note] + repair_notes
        except RoadmapError as exc:
            error = str(exc)
            print(
                f"[roadmap] generate batch={numbers} attempt={attempt + 1}/{attempts} "
                f"rejected: {error}", flush=True,
            )

    if len(rows) > 1:
        print(
            f"[roadmap] batch={numbers} exhausted retries; isolating sprints "
            "without accepting partial results", flush=True,
        )
        mid = len(rows) // 2
        left, left_notes = _write_sprint_batch(
            data=data, council=council, advisors=advisors, system=system,
            opinions=opinions, rows=rows[:mid], completed=completed,
            output_by_number=output_by_number, repair_budget=repair_budget,
        )
        right, right_notes = _write_sprint_batch(
            data=data, council=council, advisors=advisors, system=system,
            opinions=opinions, rows=rows[mid:], completed=completed + left,
            output_by_number=output_by_number, repair_budget=repair_budget,
        )
        return left + right, left_notes + right_notes
    raise RoadmapError(f"Failed sprint batch {numbers} after isolated retries: {error}")


def _complete(data: dict, council: Any, advisors: list[dict], persona: str) -> dict:
    payload = data["payload"]
    requested = _validate_generate_request(payload)
    if all(x["output"] is None for x in requested) and not payload.get("goal") and not payload.get("intervention"):
        raise RoadmapError("No outputs, intervention, or goal to ground roadmap")
    opinions, messages = _specialist_messages(council, data, advisors,
                                               _context(data, requested))
    system = _meta_system(persona)
    batch_size = max(1, min(3, int(os.getenv("ROADMAP_BATCH_SIZE", "2"))))
    completed, meta_messages = [], []
    encountered = Counter()
    output_by_number = {x["number"]: x["output"] for x in requested}
    all_keys = Counter(_output_key(x["output"]) for x in requested)
    repair_budget: dict[int, int] = {}
    for first in range(0, len(requested), batch_size):
        rows = requested[first:first + batch_size]
        payload_rows = []
        for row in rows:
            key = _output_key(row["output"])
            encountered[key] += 1
            payload_rows.append({**row,
                                 "output_occurrence": encountered[key],
                                 "output_total_sprints": all_keys[key]})
        new_sprints, notes = _write_sprint_batch(
            data=data, council=council, advisors=advisors, system=system,
            opinions=opinions, rows=payload_rows, completed=completed,
            output_by_number=output_by_number, repair_budget=repair_budget,
        )
        completed.extend(new_sprints)
        meta_messages.extend(notes)
    if [x["number"] for x in completed] != [x["number"] for x in requested]:
        raise RoadmapError("Incomplete roadmap: no partial successes allowed")
    for model_message in messages:
        _require_generated_arabic_quality(model_message["message"])
        _check_council_message(model_message["message"], {a["slug"] for a in advisors})
    return _envelope(opinions, messages, meta_messages, {"sprints": completed})


def _regenerate(data: dict, council: Any, advisors: list[dict], persona: str) -> dict:
    payload = data["payload"]
    kind = payload.get("target")
    if kind not in ("sprint", "sprint_indicator"):
        raise RoadmapError("Unknown regeneration target")
    sprint = payload.get("sprint")
    if not isinstance(sprint, dict):
        raise RoadmapError("Regeneration requires sprint context")
    _required_number(sprint.get("number"))
    if not _text(sprint.get("title"), limit=130, arabic=True) or not _text(sprint.get("description"), limit=650, arabic=True):
        raise RoadmapError("Regeneration requires sprint title and description")
    reason = _text(data.get("reason"), limit=1500)
    if kind == "sprint":
        old = payload.get("tasks", [])
        if not isinstance(old, list):
            raise RoadmapError("tasks must be a list")
        old_names = old
        output_rule = "TASK|مهمة عربية، سطر لكل مهمة؛ 3 إلى 5 مهام جديدة مختلفة ومحددة بالترتيب."
    else:
        old = payload.get("indicator")
        other = payload.get("other_indicators", [])
        if not isinstance(old, dict) or not isinstance(other, list):
            raise RoadmapError("Regeneration requires current indicator and other_indicators")
        previous_name = _text(old.get("name"))
        if not previous_name:
            raise RoadmapError("Current indicator name is required")
        old_names = [previous_name] + [x for x in other if isinstance(x, str)]
        output_rule = (
            "INDICATOR|اسم مؤشر جديد|unit|target؛ سطر واحد فقط. "
            "حدد في اسم المؤشر مكوّن المخرج الذي يقيسه، لا تكتب مؤشرًا عامًا، "
            "ولا تستخدم مثالًا جاهزًا من برنامج مختلف. "
            "الاسم الذي يبدأ بـ(نسبة) يلزمه percent، والذي يبدأ بـ(عدد) يلزمه number. "
            "إن طلبت الجمعية مؤشر إنجاز خلال السبرينت، اكتب مؤشر اكتمال أو عمل منجز "
            "وليس نسبة تكوين الإيرادات أو الوضع الحالي."
        )
    # Keep the old malformed tasks for semantic comparison, but do not feed
    # them into Specialist/Meta prompts where foreign text can be echoed.
    advisor_context = {"sprint": sprint, "reason": reason,
                       "other_indicators": payload.get("other_indicators")}
    if kind == "sprint_indicator":
        advisor_context["existing"] = old
    opinions, messages = _specialist_messages(council, data, advisors, advisor_context)
    for opinion in opinions:
        _require_generated_arabic_quality(opinion["reasoning"])
        _require_generated_arabic_quality(opinion["recommendation"])
    task = {
        "task": ("أعد توليد " + ("مهام هذا السبرينت فقط" if kind == "sprint" else "مؤشر واحد فقط")
                 + ". التزم بسبب المستخدم، والمخرج والعنوان والوصف. لا تعِد النص السابق ولا تغيّر أي حقل آخر. "
                 "يجب أن يكون البديل عملًا/مقياسًا تنفيذيًا لفريق الجمعية، لا توجيهًا للمستشارين ولا مؤشرًا غامضًا."),
        "reason": reason, "sprint": sprint, "previous": old,
        "other_indicators": payload.get("other_indicators", []),
        "advisors": _meta_context(advisors, opinions),
        "required_output_format": output_rule + "\nMETA_MESSAGE|سبب اختيار البديل بصوت الميتا بالعربية",
    }
    if kind == "sprint":
        # Specialist expertise still contributes, but Meta gets only the
        # substantive advice, not identity slugs or titles. This prevents
        # advisor orchestration directives from contaminating the task list.
        task.pop("advisors", None)
        # Do not feed the old bad task text back to Meta. Its prior references
        # to advisor slugs and unsupported lookbacks caused the model to echo
        # the very work items the user is asking to replace. We still compare
        # against the original old list after generation.
        task.pop("previous", None)
        task["previous_tasks_issue"] = (
            "لا تكرر المهام الحالية؛ المطلوب مهام مختلفة ومباشرة لفريق الجمعية."
        )
        task["advisory_insights"] = _task_advisory_insights(opinions)
        task["task"] = (
            "أعد كتابة قائمة مهام تنفيذية لفريق الجمعية فقط، وفق reason ومخرج "
            "السبرينت الحالي. اكتب 3 إلى 5 أفعال واضحة، قابلة للإنجاز خلال "
            "خمسة أيام، مختلفة عن النص القديم. لا تضف أسماء أدوار استشارية أو "
            "دعوات لاجتماعات مع خبراء. استعمل أفعالًا مثل جمع وتصنيف وتحليل "
            "وتوثيق ومراجعة، كلما كانت مناسبة للمخرج. لا تُدخل أسماء حقول JSON "
            "في المهام، ولا تكرر اسم المنهجية في كل خطوة؛ لا تؤلف حقائق."
        )
    attempts = 2 if kind == "sprint_indicator" else max(
        1, min(4, int(os.getenv("ROADMAP_REGEN_TASK_ATTEMPTS", "3")))
    )
    error = None
    for attempt in range(attempts):
        candidate = dict(task)
        if error:
            candidate["repair_instruction"] = (
                "المحاولة السابقة لم تُقبل: " + error + ". "
                "ابدأ من جديد تمامًا؛ اكتب 4 مهام جديدة ملموسة يقوم بها موظفو "
                "الجمعية، كل واحدة فعل يمكن توثيق إنجازه قبل نهاية السبرينت، "
                "بلا توجيهات للخبراء أو رموز أو مسميات استشارية. "
                "اكتب بالعربية الفصحى السليمة فقط، بلا أحرف كورية أو صينية أو ألفاظ مشوهة، "
                "وراجع صياغة رسالة META_MESSAGE أيضًا. "
                "اتبع البروتوكول TASK|... لكل مهمة وMETA_MESSAGE|... في النهاية."
                if kind == "sprint" else
                f"ردك السابق رُفض: {error}. أعِد الرد بالبروتوكول المطلوب."
            )
        raw = _meta_generate(
            council, _meta_system(persona), candidate,
            int(os.getenv("ROADMAP_REGEN_TOKENS", "850")),
            sample=(attempt > 0),
            block_non_arabic_scripts=True,
        )
        try:
            _require_generated_arabic_quality(raw)
            try:
                suggestion, note = _parse_regeneration(raw, kind, old_names)
            except RoadmapError as first_error:
                if kind != "sprint":
                    raise
                # Preserve only genuine executable tasks from Meta's response;
                # do not fabricate a replacement for failed model generations.
                try:
                    suggestion, note = _recover_valid_task_subset(raw, old_names)
                except RoadmapError:
                    raise first_error
            if kind == "sprint":
                _check_historical_lookback({"tasks": suggestion["tasks"]}, sprint)
            else:
                _check_indicator_follows_reason(suggestion, reason)
            _check_council_message(note, {a["slug"] for a in advisors})
            break
        except RoadmapError as exc:
            error = str(exc)
            print(f"[roadmap] regenerate target={kind} attempt={attempt + 1}/{attempts} rejected: {error}", flush=True)
    else:
        raise RoadmapError(f"Failed regeneration after {attempts} attempts: {error}")
    for model_message in messages:
        _require_generated_arabic_quality(model_message["message"])
        _check_council_message(model_message["message"], {a["slug"] for a in advisors})
    return _envelope(opinions, messages, [note], suggestion)


def _check_council_message(message: str, selected: set[str]) -> None:
    unselected = set(_ANY_ADVISOR_ID.findall(message)) - selected
    if unselected:
        raise RoadmapError("Council message mentions advisor not selected for this request: "
                           + ", ".join(sorted(unselected)))


def _check_historical_lookback(sprint: dict, context: Any) -> None:
    """Avoid inventing years of past financial records absent in backend data."""
    delivered = " ".join([
        sprint.get("title", ""), sprint.get("description", ""),
        *(task.get("text", "") for task in sprint.get("tasks", [])),
        *(indicator.get("name", "") for indicator in sprint.get("indicators", [])),
    ])
    if _HISTORICAL_LOOKBACK.search(delivered) and not _HISTORICAL_LOOKBACK.search(_json(context)):
        raise RoadmapError("Unsupported historical lookback period; use available records")


def _check_recent_history(sprint: dict, previous_sprints: list[dict]) -> None:
    """Prevent copied task lists across ANY sprint, regardless of output.

    Contract: each five-day sprint must advance its assigned output. V7 only
    compared sprints with the same output_key, so two distinct outputs could
    receive the same three tasks and falsely pass as COMPLETED. We reject exact
    copied task sets throughout the job. A high 3+-task overlap with a recent
    sprint is likewise not acceptable. A single shared housekeeping action is
    allowed, because that can legitimately recur across work packages.
    """
    if not previous_sprints:
        return
    current = {_norm(task["text"]) for task in sprint["tasks"]}
    for prior in previous_sprints:
        before = {_norm(task["text"]) for task in prior["tasks"]}
        shared = current & before
        same = current == before
        near_identical = len(shared) >= 3 and (
            len(shared) / max(1, min(len(current), len(before))) >= 0.80
        )
        if same or near_identical:
            sid = sprint.get("number", "?")
            pid = prior.get("number", "?")
            kind = "identical sprint tasks" if same else "near-duplicate sprint tasks"
            raise RoadmapError(
                f"Sprint {sid} repeats {kind} from sprint {pid} "
                f"({len(shared)} common tasks). Write distinct executable tasks "
                "for this sprint's own output rather than recycling another sprint."
            )


def _envelope(opinions: list[dict], messages: list[dict], meta_messages: list[str], suggestion: dict) -> dict:
    """Old model-generated council messages, with new contract metadata only.

    All message and reasoning text still originates from the original Specialist
    and Meta adapters. I2 is a conservative inference (never an observed fact).
    """
    transcript = []
    selected = {opinion["advisor_id"] for opinion in opinions}
    for message in messages:
        sender = message.get("from")
        if sender not in selected:
            continue
        transcript.append({
            "sequence": len(transcript) + 1,
            "from": sender,
            "message": message["message"],
            "evidence": {
                "class": "I2",
                "description": "رأي مهني أولي يحتاج إلى التحقق من الأدلة أثناء التنفيذ."
            },
        })
    for index, note in enumerate(meta_messages):
        row = {"sequence": len(transcript) + 1, "from": "meta_advisor", "message": note}
        if index == len(meta_messages) - 1:
            # Legacy V9 does not ask Qwen to classify the group discussion.
            # This remains a conservative presentation label, not a factual
            # claim of agreement or a board decision.
            row["synthesis"] = "COMPLEMENTARY" if len(opinions) > 1 else "CONSENSUS"
        transcript.append(row)
    for opinion in opinions:
        _require_generated_arabic_quality(opinion["reasoning"])
    return {"involved_advisor_ids": [x["advisor_id"] for x in opinions],
            "advisor_reasonings": [{"advisor_id": x["advisor_id"], "reasoning": x["reasoning"]} for x in opinions],
            "transcript": transcript,
            "suggestion": suggestion}


def consult_roadmap(council: Any, request: dict) -> dict:
    """Public API. Always returns full contract JSON or FAILED; never partial data."""
    print(f"[roadmap] code_version={ROADMAP_CODE_VERSION}", flush=True)
    try:
        data = _input(request)
        advisors = _advisor_roster(data["payload"], council)
        persona = _meta_prompt(council, data.get("meta_advisor"))
        if data["kind"] == "generate":
            return _complete(data, council, advisors, persona)
        return _regenerate(data, council, advisors, persona)
    except RoadmapError as exc:
        return {"status": "FAILED", "error": str(exc)}
    except Exception as exc:
        # Do not accidentally tell backend a completed roadmap has been saved.
        print(f"[roadmap] ERROR: {type(exc).__name__}: {exc}", flush=True)
        return {"status": "FAILED", "error": "Roadmap inference failed; inspect RunPod logs."}


def _emit_action_as_stream_events(
    action_type: str,
    sprint_num: int,
    extra: dict[str, Any],
    stream_state: dict[str, Any],
) -> list[dict[str, Any]]:
    run_id = stream_state["run_id"]
    consultation_id = stream_state["consultation_id"]
    next_seq = stream_state["next_seq"]
    events: list[dict[str, Any]] = []

    if action_type == "sprint_started":
        if sprint_num not in stream_state["started_sprints"]:
            stream_state["started_sprints"].add(sprint_num)
            events.append(_make_stream_event(
                "sprint_started",
                run_id=run_id,
                consultation_id=consultation_id,
                sequence=next_seq(),
                sprint_number=sprint_num,
                sprint=extra["sprint"],
            ))
        return events

    if action_type == "sprint_header_completed":
        header_pair = (extra["title"], extra["description"])
        if stream_state["emitted_headers"].get(sprint_num) != header_pair:
            stream_state["emitted_headers"][sprint_num] = header_pair
            events.append(_make_stream_event(
                "sprint_header_completed",
                run_id=run_id,
                consultation_id=consultation_id,
                sequence=next_seq(),
                sprint_number=sprint_num,
                title=extra["title"],
                description=extra["description"],
            ))
        return events

    if action_type == "task_completed":
        idx = extra["task_index"]
        task_obj = extra["task"]
        emitted = stream_state["emitted_tasks"].setdefault(sprint_num, [])
        if idx < len(emitted):
            if emitted[idx] != task_obj:
                emitted[idx] = task_obj
                events.append(_make_stream_event(
                    "task_replaced",
                    run_id=run_id,
                    consultation_id=consultation_id,
                    sequence=next_seq(),
                    sprint_number=sprint_num,
                    task_index=idx,
                    task=task_obj,
                    reason="retry_update",
                ))
        else:
            emitted.append(task_obj)
            events.append(_make_stream_event(
                "task_completed",
                run_id=run_id,
                consultation_id=consultation_id,
                sequence=next_seq(),
                sprint_number=sprint_num,
                task_index=idx,
                task=task_obj,
            ))
        return events

    if action_type == "indicator_completed":
        idx = extra["indicator_index"]
        ind_obj = extra["indicator"]
        emitted = stream_state["emitted_indicators"].setdefault(sprint_num, [])
        optional_extra: dict[str, Any] = {}
        if extra.get("recovery_code"):
            optional_extra["recovery_code"] = extra["recovery_code"]
        if idx < len(emitted):
            if emitted[idx] != ind_obj:
                emitted[idx] = ind_obj
                events.append(_make_stream_event(
                    "indicator_replaced",
                    run_id=run_id,
                    consultation_id=consultation_id,
                    sequence=next_seq(),
                    sprint_number=sprint_num,
                    indicator_index=idx,
                    indicator=ind_obj,
                    reason="retry_update",
                    **optional_extra,
                ))
        else:
            emitted.append(ind_obj)
            events.append(_make_stream_event(
                "indicator_completed",
                run_id=run_id,
                consultation_id=consultation_id,
                sequence=next_seq(),
                sprint_number=sprint_num,
                indicator_index=idx,
                indicator=ind_obj,
                **optional_extra,
            ))
        return events

    return events


def _emit_sprint_completion_events(
    sprint_num: int,
    sprint_obj: dict[str, Any],
    stream_state: dict[str, Any],
    *,
    reason: str | None = None,
) -> list[dict[str, Any]]:
    run_id = stream_state["run_id"]
    consultation_id = stream_state["consultation_id"]
    next_seq = stream_state["next_seq"]
    if sprint_num in stream_state["completed_sprints"]:
        if stream_state["completed_sprints"][sprint_num] != sprint_obj:
            stream_state["completed_sprints"][sprint_num] = sprint_obj
            return [_make_stream_event(
                "sprint_replaced",
                run_id=run_id,
                consultation_id=consultation_id,
                sequence=next_seq(),
                sprint_number=sprint_num,
                sprint=sprint_obj,
                reason=reason or "retry_update",
            )]
        return []
    stream_state["completed_sprints"][sprint_num] = sprint_obj
    return [_make_stream_event(
        "sprint_completed",
        run_id=run_id,
        consultation_id=consultation_id,
        sequence=next_seq(),
        sprint_number=sprint_num,
        sprint=sprint_obj,
    )]


def _write_sprint_batch_stream(
    *,
    data: dict,
    council: Any,
    advisors: list[dict],
    system: str,
    opinions: list[dict],
    rows: list[dict],
    completed: list[dict],
    output_by_number: dict[int, Any],
    stream_state: dict[str, Any],
    repair_budget: dict[int, int] | None = None,
):
    """Streaming counterpart of _write_sprint_batch with live line-by-line emission."""
    if repair_budget is None:
        repair_budget = {}
    numbers = [x["number"] for x in rows]
    row_by_number = {x["number"]: x for x in rows}
    payload = data["payload"]
    task = _build_sprint_batch_task(
        data=data,
        advisors=advisors,
        opinions=opinions,
        rows=rows,
        completed=completed,
        output_by_number=output_by_number,
    )
    attempts = 2 if len(rows) > 1 else max(
        1, min(4, int(os.getenv("ROADMAP_SINGLE_SPRINT_ATTEMPTS", "3")))
    )
    error: str | None = None
    advisor_slugs = {a["slug"] for a in advisors}
    run_id = stream_state["run_id"]
    consultation_id = stream_state["consultation_id"]
    next_seq = stream_state["next_seq"]

    for attempt in range(attempts):
        candidate = dict(task)
        if error:
            candidate["repair_instruction"] = (
                f"المحاولة السابقة رُفضت: {error}. أعد السبرينتات المطلوبة كاملة بالأرقام نفسها، "
                "واستبدل المؤشر الضعيف بمؤشر يقيس مستندًا أو عنصرًا منجزًا من المخرج المخصص للسبرينت. "
                "إرشادات القياس الخاصة بكل سبرينت أفكار لتحديد ما يُقاس وليست نصوص مؤشرات تُنسخ حرفيًا. "
                "إذا سبب الرفض هو تكرار المهام مع سبرينت آخر، فأعد كتابة 3-5 مهام مختلفة مرتبطة "
                "بمخرج كل سبرينت وبخطوة تقدّم جديدة؛ لا تنسخ مهام previous_sprints_summary أو سبرينت آخر في الدفعة. "
                "أعد كتابة 3-5 مؤشرات سليمة لكل سبرينت ولا تكرر الأسماء داخل السبرينت."
            )

        parser = _IncrementalRoadmapParser(
            numbers,
            row_by_number,
            {"organization": payload.get("organization"), "goal": payload.get("goal")},
        )
        prior_rows_live = [
            {**p, "output_key": _output_key(output_by_number[p["number"]])}
            for p in completed
        ]
        parsed_entries: list[dict[str, Any]] = []

        def _handle_actions(actions: list[tuple[str, int, dict[str, Any]]]):
            for action_type, sprint_num, extra in actions:
                if action_type == "sprint_parsed":
                    sprint_obj = extra["sprint"]
                    source_row = row_by_number[sprint_num]
                    current = {**sprint_obj, "output_key": _output_key(source_row["output"])}
                    collision_msg: str | None = None
                    try:
                        _check_recent_history(current, prior_rows_live)
                    except RoadmapError as collision:
                        if "repeats" not in str(collision) or "sprint tasks" not in str(collision):
                            raise
                        collision_msg = str(collision)
                    prior_rows_live.append(current)
                    parsed_entries.append({
                        "sprint": sprint_obj,
                        "source": source_row,
                        "collision": collision_msg,
                    })
                    if collision_msg is None:
                        for evt in _emit_sprint_completion_events(sprint_num, sprint_obj, stream_state):
                            yield evt
                else:
                    for evt in _emit_action_as_stream_events(action_type, sprint_num, extra, stream_state):
                        yield evt

        try:
            for chunk in _meta_generate_stream(
                council,
                system,
                candidate,
                int(os.getenv("ROADMAP_META_TOKENS", "1900")),
                sample=(attempt > 0),
                block_non_arabic_scripts=True,
            ):
                yield from _handle_actions(parser.feed(chunk))

            trailing_actions, _, note = parser.finish()
            yield from _handle_actions(trailing_actions)
            _check_council_message(note, advisor_slugs)

            # Now the token stream has ended and council.model_lock is released,
            # so any deferred collision repairs can safely invoke _repair_colliding_tasks.
            prior_rows_repair = [
                {**p, "output_key": _output_key(output_by_number[p["number"]])}
                for p in completed
            ]
            final_sprints: list[dict[str, Any]] = []
            repair_notes: list[str] = []

            for entry in parsed_entries:
                sprint_obj = entry["sprint"]
                source_row = entry["source"]
                sprint_num = sprint_obj["number"]
                collision_msg = entry["collision"]
                if collision_msg is None:
                    # Re-check in case an earlier sprint in the same batch was repaired.
                    current = {**sprint_obj, "output_key": _output_key(source_row["output"])}
                    try:
                        _check_recent_history(current, prior_rows_repair)
                    except RoadmapError as late_collision:
                        if "repeats" not in str(late_collision) or "sprint tasks" not in str(late_collision):
                            raise
                        collision_msg = str(late_collision)

                if collision_msg is not None:
                    repaired, repair_note = _repair_colliding_tasks(
                        council=council,
                        system=system,
                        data=data,
                        sprint=sprint_obj,
                        source=source_row,
                        prior_rows=prior_rows_repair,
                        opinions=opinions,
                        collision=collision_msg,
                        repair_budget=repair_budget,
                    )
                    _check_council_message(repair_note, advisor_slugs)
                    repair_notes.append(repair_note)
                    prev_tasks = stream_state["emitted_tasks"].get(sprint_num, [])
                    for idx, new_task in enumerate(repaired["tasks"]):
                        if idx < len(prev_tasks):
                            if prev_tasks[idx] != new_task:
                                prev_tasks[idx] = new_task
                                yield _make_stream_event(
                                    "task_replaced",
                                    run_id=run_id,
                                    consultation_id=consultation_id,
                                    sequence=next_seq(),
                                    sprint_number=sprint_num,
                                    task_index=idx,
                                    task=new_task,
                                    reason="collision_repair",
                                )
                        else:
                            prev_tasks.append(new_task)
                            yield _make_stream_event(
                                "task_completed",
                                run_id=run_id,
                                consultation_id=consultation_id,
                                sequence=next_seq(),
                                sprint_number=sprint_num,
                                task_index=idx,
                                task=new_task,
                            )
                    stream_state["emitted_tasks"][sprint_num] = list(repaired["tasks"])
                    for evt in _emit_sprint_completion_events(
                        sprint_num, repaired, stream_state, reason="collision_repair"
                    ):
                        yield evt
                    sprint_obj = repaired

                final_sprints.append(sprint_obj)
                prior_rows_repair.append({
                    **sprint_obj,
                    "output_key": _output_key(source_row["output"]),
                })

            return final_sprints, [note] + repair_notes

        except RoadmapError as exc:
            error = str(exc)
            print(
                f"[roadmap] generate_stream batch={numbers} attempt={attempt + 1}/{attempts} "
                f"rejected: {error}",
                flush=True,
            )
            will_retry_or_split = (attempt + 1 < attempts) or (len(rows) > 1)
            if will_retry_or_split:
                yield _make_stream_event(
                    "non_fatal_error",
                    run_id=run_id,
                    consultation_id=consultation_id,
                    sequence=next_seq(),
                    sprint_number=parser.last_sprint_number,
                    failure={
                        "code": "STREAM_ATTEMPT_RETRY",
                        "message": error,
                        "retryable": True,
                    },
                )

    if len(rows) > 1:
        print(
            f"[roadmap] stream batch={numbers} exhausted retries; isolating sprints "
            "without accepting partial results",
            flush=True,
        )
        mid = len(rows) // 2
        left, left_notes = yield from _write_sprint_batch_stream(
            data=data,
            council=council,
            advisors=advisors,
            system=system,
            opinions=opinions,
            rows=rows[:mid],
            completed=completed,
            output_by_number=output_by_number,
            stream_state=stream_state,
            repair_budget=repair_budget,
        )
        right, right_notes = yield from _write_sprint_batch_stream(
            data=data,
            council=council,
            advisors=advisors,
            system=system,
            opinions=opinions,
            rows=rows[mid:],
            completed=completed + left,
            output_by_number=output_by_number,
            stream_state=stream_state,
            repair_budget=repair_budget,
        )
        return left + right, left_notes + right_notes

    raise RoadmapError(f"Failed sprint batch {numbers} after isolated retries: {error}")


def _complete_stream(
    request: dict,
    data: dict,
    council: Any,
    advisors: list[dict],
    persona: str,
    *,
    run_id: str,
    consultation_id: str,
    stream_state: dict[str, Any],
):
    payload = data["payload"]
    requested = _validate_generate_request(payload)
    if all(x["output"] is None for x in requested) and not payload.get("goal") and not payload.get("intervention"):
        raise RoadmapError("No outputs, intervention, or goal to ground roadmap")

    next_seq = stream_state["next_seq"]
    yield _make_stream_event(
        "progress",
        run_id=run_id,
        consultation_id=consultation_id,
        sequence=next_seq(),
        sprint_number=None,
        stage="specialists",
        progress_percent=5,
        message="Analyzing request with selected specialists.",
        total_sprints=len(requested),
    )

    opinions, messages = _specialist_messages(council, data, advisors, _context(data, requested))
    for model_message in messages:
        _require_generated_arabic_quality(model_message["message"])
        _check_council_message(model_message["message"], {a["slug"] for a in advisors})
    for opinion in opinions:
        _require_generated_arabic_quality(opinion["reasoning"])

    yield _make_stream_event(
        "progress",
        run_id=run_id,
        consultation_id=consultation_id,
        sequence=next_seq(),
        sprint_number=None,
        stage="meta_preparing",
        progress_percent=15,
        message="Specialists analysis complete; starting progressive sprint generation.",
        advisors_count=len(opinions),
        total_sprints=len(requested),
    )

    system = _meta_system(persona)
    batch_size = max(1, min(3, int(os.getenv("ROADMAP_BATCH_SIZE", "2"))))
    completed: list[dict[str, Any]] = []
    meta_messages: list[str] = []
    encountered = Counter()
    output_by_number = {x["number"]: x["output"] for x in requested}
    all_keys = Counter(_output_key(x["output"]) for x in requested)
    repair_budget: dict[int, int] = {}

    for first in range(0, len(requested), batch_size):
        rows = requested[first:first + batch_size]
        payload_rows = []
        for row in rows:
            key = _output_key(row["output"])
            encountered[key] += 1
            payload_rows.append({
                **row,
                "output_occurrence": encountered[key],
                "output_total_sprints": all_keys[key],
            })
        new_sprints, notes = yield from _write_sprint_batch_stream(
            data=data,
            council=council,
            advisors=advisors,
            system=system,
            opinions=opinions,
            rows=payload_rows,
            completed=completed,
            output_by_number=output_by_number,
            stream_state=stream_state,
            repair_budget=repair_budget,
        )
        completed.extend(new_sprints)
        meta_messages.extend(notes)
        pct = min(95, 15 + int(80 * len(completed) / max(1, len(requested))))
        yield _make_stream_event(
            "progress",
            run_id=run_id,
            consultation_id=consultation_id,
            sequence=next_seq(),
            sprint_number=completed[-1]["number"] if completed else None,
            stage="sprints_progress",
            progress_percent=pct,
            completed_sprints=len(completed),
            total_sprints=len(requested),
        )

    if [x["number"] for x in completed] != [x["number"] for x in requested]:
        raise RoadmapError("Incomplete roadmap: no partial successes allowed")

    final_result = _envelope(opinions, messages, meta_messages, {"sprints": completed})
    yield _make_stream_event(
        "completed",
        run_id=run_id,
        consultation_id=consultation_id,
        sequence=next_seq(),
        sprint_number=None,
        progress_percent=100,
        result=final_result,
    )


def consult_roadmap_stream(council: Any, request: dict) -> Iterator[dict[str, Any]]:
    """Progressive streaming generator for Screen 5 roadmap generation."""
    print(f"[roadmap] code_version={ROADMAP_CODE_VERSION} stream=true", flush=True)
    raw_req = request if isinstance(request, dict) else {}
    raw_payload = raw_req.get("payload") if isinstance(raw_req.get("payload"), dict) else {}
    run_id = str(raw_req.get("run_id") or "").strip() or f"run5-{uuid.uuid4().hex[:12]}"
    consultation_id = str(
        raw_req.get("consultation_id")
        or raw_payload.get("consultation_id")
        or raw_req.get("id")
        or run_id
    ).strip()
    seq_counter = [0]

    def _next_seq() -> int:
        seq_counter[0] += 1
        return seq_counter[0]

    stream_state: dict[str, Any] = {
        "run_id": run_id,
        "consultation_id": consultation_id,
        "next_seq": _next_seq,
        "started_sprints": set(),
        "emitted_headers": {},
        "emitted_tasks": {},
        "emitted_indicators": {},
        "completed_sprints": {},
    }

    try:
        data = _input(request)
        advisors = _advisor_roster(data["payload"], council)
        persona = _meta_prompt(council, data.get("meta_advisor"))
        if data["kind"] == "generate":
            yield from _complete_stream(
                request,
                data,
                council,
                advisors,
                persona,
                run_id=run_id,
                consultation_id=consultation_id,
                stream_state=stream_state,
            )
            return
        legacy_regen = _regenerate(data, council, advisors, persona)
        yield _make_stream_event(
            "completed",
            run_id=run_id,
            consultation_id=consultation_id,
            sequence=_next_seq(),
            sprint_number=None,
            progress_percent=100,
            result=legacy_regen,
        )
    except RoadmapError as exc:
        last_sprint = (
            max(stream_state["started_sprints"])
            if stream_state["started_sprints"]
            else None
        )
        yield _make_stream_event(
            "failed",
            run_id=run_id,
            consultation_id=consultation_id,
            sequence=_next_seq(),
            sprint_number=last_sprint,
            status="FAILED",
            failure={
                "code": "ROADMAP_VALIDATION_FAILED",
                "message": str(exc),
                "retryable": False,
                "partial_discarded": True,
            },
        )
    except Exception as exc:
        print(f"[roadmap] STREAM ERROR: {type(exc).__name__}: {exc}", flush=True)
        last_sprint = (
            max(stream_state["started_sprints"])
            if stream_state["started_sprints"]
            else None
        )
        yield _make_stream_event(
            "failed",
            run_id=run_id,
            consultation_id=consultation_id,
            sequence=_next_seq(),
            sprint_number=last_sprint,
            status="FAILED",
            failure={
                "code": "ROADMAP_STREAM_ERROR",
                "message": "Roadmap streaming inference failed; inspect RunPod logs.",
                "retryable": True,
                "partial_discarded": True,
            },
        )
