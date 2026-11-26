"""Vietnamese answer scoring for PolyBookRAG evaluation (spec §6.1)."""
import ast
import random
import re
import unicodedata
from collections import Counter
from typing import Any, List, Optional, Sequence, Tuple

from Eval.utils.eval_score import eval_score

NOT_ANSWERABLE = "Not answerable"
NOT_ANSWERABLE_PHRASES = (
    "not answerable",
    "không tìm thấy",
    "không có thông tin",
    "tài liệu không đề cập",
    "không được nhắc đến",
    "không được đề cập",
    "không thể trả lời",
    "không đủ thông tin",
)


def normalize_vi(text: Any) -> str:
    """NFC, lowercase, punctuation -> space, collapse spaces. Tone marks are kept."""
    text = unicodedata.normalize("NFC", "" if text is None else str(text)).lower()
    text = "".join(" " if unicodedata.category(ch).startswith("P") else ch for ch in text)
    return re.sub(r"\s+", " ", text).strip()


_NA_NORMALIZED = tuple(normalize_vi(p) for p in NOT_ANSWERABLE_PHRASES)


_CONTRAST_MARKERS = frozenset({"nhưng", "tuy", "however", "but"})


def is_not_answerable(text: Any, max_words: int = 15) -> bool:
    normalized = normalize_vi(text)
    if not normalized:
        return False
    words = normalized.split()
    if len(words) > max_words or _CONTRAST_MARKERS.intersection(words):
        return False
    return any(normalized.startswith(phrase) for phrase in _NA_NORMALIZED)


def _as_list(value: Any) -> List[str]:
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value]
    text = str(value).strip()
    if text.startswith("["):
        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, (list, tuple)):
                return [str(v) for v in parsed]
        except (ValueError, SyntaxError):
            pass
    return [part for part in re.split(r"\s*[;,\n]\s*", text) if part]


def _to_int(value: Any) -> Optional[int]:
    match = re.search(r"-?\d[\d.,]*", str(value))
    if not match:
        return None
    digits = re.sub(r"[.,]", "", match.group(0))
    try:
        return int(digits)
    except ValueError:
        return None


def _to_float(value: Any) -> Optional[float]:
    match = re.search(r"-?\d+(?:[.,]\d+)?", str(value))
    if not match:
        return None
    return float(match.group(0).replace(",", "."))


def score_answer(gold: Any, pred: Any, answer_format: str) -> float:
    """MMLongBench-style accuracy with Vietnamese normalization."""
    gold_na = answer_format == "None" or normalize_vi(gold) == normalize_vi(NOT_ANSWERABLE)
    pred_na = is_not_answerable(pred)
    if gold_na:
        return float(pred_na)
    if pred_na:
        return 0.0
    if answer_format == "Int":
        g, p = _to_int(gold), _to_int(pred)
        return float(g is not None and g == p)
    if answer_format == "Float":
        g, p = _to_float(gold), _to_float(pred)
        if g is None or p is None:
            return 0.0
        return float(eval_score(g, p, "Float"))
    if answer_format == "List":
        gold_list = [normalize_vi(x) for x in _as_list(gold)]
        pred_list = [normalize_vi(x) for x in _as_list(pred)]
        return float(eval_score(gold_list, pred_list, "List"))
    return float(eval_score(normalize_vi(gold), normalize_vi(pred), "Str"))


def _flatten_answer(value: Any) -> str:
    if isinstance(value, (list, tuple)) or str(value).strip().startswith("["):
        return " ".join(_as_list(value))
    return "" if value is None else str(value)


def token_f1(pred: Any, gold: Any) -> float:
    p = normalize_vi(_flatten_answer(pred)).split()
    g = normalize_vi(_flatten_answer(gold)).split()
    if not p and not g:
        return 1.0
    if not p or not g:
        return 0.0
    common = sum((Counter(p) & Counter(g)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(p), common / len(g)
    return 2 * precision * recall / (precision + recall)


def paired_bootstrap_ci(
    a: Sequence[float], b: Sequence[float], n_resamples: int = 1000, seed: int = 0, alpha: float = 0.05
) -> Tuple[float, float, float]:
    """Point estimate and (1-alpha) CI of mean(a - b) via paired bootstrap."""
    if len(a) != len(b) or not a:
        raise ValueError("a and b must be non-empty and of equal length")
    rng = random.Random(seed)
    n = len(a)
    diffs = [float(x) - float(y) for x, y in zip(a, b)]
    point = sum(diffs) / n
    stats = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_resamples))
    lo = stats[int((alpha / 2) * n_resamples)]
    hi = stats[int((1 - alpha / 2) * n_resamples) - 1]
    return point, lo, hi


def evaluate_items(items: List[dict], judge) -> List[dict]:
    """Judge + score every RAG result item (dataset fields + 'output')."""
    records = []
    for item in items:
        output = str(item.get("output") or "")
        if not output.strip():
            records.append({
                **item, "pred": "", "judge_correct": False, "judge_reason": "empty output",
                "em": 0.0, "f1": 0.0, "not_found": False, "has_output": False,
            })
            continue
        verdict = judge.judge(item["question"], item["answer"], output, item["answer_format"])
        pred = verdict.extracted
        records.append({
            **item,
            "pred": pred,
            "judge_correct": bool(verdict.correct),
            "judge_reason": verdict.reason,
            "em": score_answer(item["answer"], pred, item["answer_format"]),
            "f1": token_f1(pred, item["answer"]),
            "not_found": is_not_answerable(pred),
            "has_output": True,
        })
    return records
