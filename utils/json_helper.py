"""
Utility to safely extract a JSON object from raw LLM response text.
Local LLMs sometimes wrap JSON in markdown code fences or add extra prose.
This module handles all those edge cases.
"""

import json
import re
from utils.logger import get_logger
from typing import Any

logger = get_logger("JSONHelper")

def _strip_markdown(text: str) -> str:
    """Remove ```json ... ``` or ``` ... ``` fences the model sometimes adds."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _parse_json(raw: str) -> dict[str, Any]:
    cleaned = _strip_markdown(raw)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid JSON from model — {exc} | snippet: {cleaned[:400]}"
        ) from exc

def _safe_list(value: Any) -> list[str]:
    """Coerce a value to a clean list of non-empty strings."""
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    return []


def _safe_float(value: Any, *, lo: float = 0.0, hi: float = 100.0) -> float:
    """Coerce to float and clamp to [lo, hi]."""
    try:
        return max(lo, min(hi, float(value)))
    except (TypeError, ValueError):
        return lo

def safe_int(value, default: int = 0) -> int:
    """Safely cast a value to int."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return default

def _extract_json_robust(text: str) -> dict:
    """
    Extract the first valid JSON object from raw LLM output.
    Handles:
      - ```json ... ``` fences
      - ``` ... ``` fences without language tag
      - Preamble text before the first {
      - Trailing text after the closing }
    Returns {} if nothing parseable is found.
    """
    if not text:
        return {}

    # 1. Strip markdown fences
    text = re.sub(r"```(?:json)?", "", text).strip()

    # 2. Find the outermost { ... } block
    start = text.find("{")
    if start == -1:
        logger.warning("No '{' found in LLM output")
        return {}

    depth   = 0
    end_idx = -1
    for i, ch in enumerate(text[start:], start=start):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end_idx = i
                break

    candidate = text[start : end_idx + 1] if end_idx != -1 else text[start:]

    try:
        return json.loads(candidate)
    except json.JSONDecodeError as e:
        logger.warning(f"JSON parse error: {e}")
        try:
            return json.loads(candidate.replace("'", '"'))
        except Exception:
            return {}
