"""Evaluate one prompt/answer pair against a saved checkpoint."""
from __future__ import annotations

import gc
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence

from .intent import parse_intent

__all__ = [
    "apply_margin_gate", "evaluate_fact", "check_checkpoint", "check_facts",
    "min_checked_margin", "session_dtype", "session_quantize",
]


def apply_margin_gate(
    payload: Dict[str, Any], required: Optional[float] = None
) -> Dict[str, Any]:
    """Attach the margin gate shared by the CLI, MCP server and Web console.

    ``required=None`` keeps the accuracy verdict as the overall result. A
    required margin must be present on every fact; a missing margin fails
    closed instead of passing by default.
    """
    passed = bool(payload.get("passed"))
    if required is None:
        payload.setdefault("status", "pass" if passed else "fail")
        payload["overall_passed"] = passed
        return payload
    required = float(required)
    values = []
    facts = payload.get("facts")
    if isinstance(facts, list):
        expected = len(facts)
        for item in facts:
            if isinstance(item, dict):
                value = (item.get("metrics") or {}).get("min_margin")
                item["margin_passed"] = (
                    value is not None and float(value) >= required
                )
                item["overall_passed"] = (
                    bool(item.get("passed")) and item["margin_passed"]
                )
                if item.get("passed") and not item["margin_passed"]:
                    item["status"] = "margin_failed"
                elif "status" not in item:
                    item["status"] = "pass" if item.get("passed") else "fail"
                if value is not None:
                    values.append(float(value))
    else:
        expected = 1
        value = (payload.get("metrics") or {}).get("min_margin")
        if value is not None:
            values.append(float(value))
    gate = bool(values) and len(values) == expected and all(
        value >= required for value in values
    )
    payload["min_margin"] = required
    payload["observed_min_margin"] = min(values) if values else None
    payload["margin_passed"] = gate
    payload["overall_passed"] = passed and gate
    if passed and not gate:
        payload["status"] = "margin_failed"
    elif "status" not in payload:
        payload["status"] = "pass" if passed else "fail"
    return payload


def min_checked_margin(payload: Dict[str, Any]) -> Optional[float]:
    """Smallest target-logit margin among one result or a fact list."""
    values = []
    facts = payload.get("facts")
    if isinstance(facts, list):
        for item in facts:
            if isinstance(item, dict):
                value = (item.get("metrics") or {}).get("min_margin")
                if value is not None:
                    values.append(float(value))
    else:
        value = (payload.get("metrics") or {}).get("min_margin")
        if value is not None:
            values.append(float(value))
    return min(values) if values else None


def _session_state_field(session: Any, name: str) -> Optional[str]:
    state = getattr(session, "state", None)
    if not callable(state):
        return None
    try:
        value = getattr(state(), name, None)
    except Exception:
        return None
    return value if isinstance(value, str) and value else None


def session_dtype(session: Any) -> Optional[str]:
    """The resolved runtime dtype when the session can report it."""
    return _session_state_field(session, "dtype")


def session_quantize(session: Any) -> Optional[str]:
    """The resolved quantization when the session can report it."""
    return _session_state_field(session, "quantize")


def evaluate_fact(session: Any, prompt: str, answer: str) -> Dict[str, Any]:
    """Evaluate both continuation-space variants on an already loaded session."""
    candidates: Sequence[str] = [answer]
    if not prompt.endswith((" ", "\n", "\t")) and not answer.startswith(" "):
        candidates = [answer, " " + answer]
    best = None
    for candidate in candidates:
        metrics = session.evaluate([prompt], [candidate])
        accuracy = float(metrics.get("accuracy", 0.0))
        if (best is None or accuracy > best[1]
                or (accuracy == best[1] and candidate.startswith(" ")
                    and not best[0].startswith(" "))):
            best = (candidate, accuracy, dict(metrics))
    assert best is not None
    return {
        "status": "pass" if best[1] >= 1.0 else "fail",
        "passed": best[1] >= 1.0,
        "prompt": prompt,
        "answer": answer,
        "answer_text": best[0],
        "accuracy": best[1],
        "metrics": best[2],
    }


def check_checkpoint(
    model: str | Path,
    sentence: Optional[str] = None,
    prompt: Optional[str] = None,
    answer: Optional[str] = None,
    *,
    dtype: str = "auto",
    device: Optional[str] = None,
    quantize: Optional[str] = None,
    min_margin: Optional[float] = None,
    session_factory: Optional[Callable[[str], Any]] = None,
) -> Dict[str, Any]:
    """Load a saved checkpoint, evaluate one fact, and release the session.

    ``min_margin`` adds the same saved-byte gate as the Web console; when it is
    omitted the result reports accuracy only.
    """
    if sentence:
        intent = parse_intent(sentence)
        prompt, answer = intent.prompt, intent.answer
    elif not prompt or answer is None or answer == "":
        raise ValueError("check needs a sentence, or both prompt and answer")
    if quantize is not None and dtype != "auto":
        raise ValueError("quantize requires dtype='auto'")

    model_path = str(Path(model).expanduser())

    def default_factory(path: str):
        from .session import Session

        return Session.open(
            path,
            dtype=dtype,
            device=device,
            quantize=quantize,
        )

    factory = session_factory or default_factory
    session = factory(model_path)
    try:
        result = evaluate_fact(session, prompt, answer)
        runtime = getattr(session, "runtime", None)
        device_name = getattr(runtime, "device", None)
        dtype_name = session_dtype(session)
        quantize_name = session_quantize(session)
    finally:
        session = None
        gc.collect()
    result["model"] = model_path
    if device_name is not None:
        result["device"] = str(device_name)
    if dtype_name is not None:
        result["dtype"] = dtype_name
    if quantize_name is not None:
        result["quantize"] = quantize_name
    return apply_margin_gate(result, min_margin)


def check_facts(
    model: str | Path,
    facts: str | Path | Sequence[Any],
    *,
    dtype: str = "auto",
    device: Optional[str] = None,
    quantize: Optional[str] = None,
    min_margin: Optional[float] = None,
    session_factory: Optional[Callable[[str], Any]] = None,
) -> Dict[str, Any]:
    """Load one checkpoint and evaluate a fact list against it.

    ``min_margin`` requires every fact to keep that target-logit margin; a
    missing margin fails the gate.
    """
    from .teach_many import load_facts

    if isinstance(facts, (str, Path)):
        normalized = load_facts(facts)
    else:
        normalized = []
        for index, item in enumerate(facts, 1):
            if isinstance(item, str):
                intent = parse_intent(item)
                normalized.append((intent.prompt, intent.answer))
            elif isinstance(item, (list, tuple)) and len(item) == 2:
                normalized.append((str(item[0]), str(item[1])))
            else:
                raise ValueError("fact %d must be a sentence or prompt/answer pair" % index)
    if quantize is not None and dtype != "auto":
        raise ValueError("quantize requires dtype='auto'")
    model_path = str(Path(model).expanduser())

    def default_factory(path: str):
        from .session import Session

        return Session.open(
            path,
            dtype=dtype,
            device=device,
            quantize=quantize,
        )

    factory = session_factory or default_factory
    session = factory(model_path)
    results = []
    device_name = None
    dtype_name = None
    quantize_name = None
    try:
        runtime = getattr(session, "runtime", None)
        device_name = getattr(runtime, "device", None)
        dtype_name = session_dtype(session)
        quantize_name = session_quantize(session)
        for index, (prompt, answer) in enumerate(normalized, 1):
            result = evaluate_fact(session, prompt, answer)
            result["index"] = index
            result["model"] = model_path
            results.append(result)
    finally:
        session = None
        gc.collect()
    payload = {
        "passed": all(item["passed"] for item in results),
        "model": model_path,
        "facts": results,
    }
    if device_name is not None:
        payload["device"] = str(device_name)
    if dtype_name is not None:
        payload["dtype"] = dtype_name
    if quantize_name is not None:
        payload["quantize"] = quantize_name
    return apply_margin_gate(payload, min_margin)
