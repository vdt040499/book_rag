"""Groq LLM-judge: extract a short answer and decide correctness (spec §6.1)."""
import hashlib
import json
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel

from Eval.utils.openai_json import chat_json

DEFAULT_JUDGE_MODEL = "llama-3.3-70b-versatile"

JUDGE_PROMPT = """Bạn là giám khảo chấm câu trả lời cho hệ thống hỏi đáp trên sách tiếng Việt.
Cho câu hỏi, đáp án chuẩn và câu trả lời của mô hình, hãy:
1. Rút gọn câu trả lời của mô hình thành đáp án ngắn nhất (một số, một tên, một cụm từ, hoặc danh sách dạng ['a', 'b']). Nếu mô hình nói không tìm thấy hoặc không có thông tin, ghi "Not answerable".
2. Quyết định câu trả lời có đúng về ngữ nghĩa so với đáp án chuẩn không. Đồng nghĩa hoặc diễn đạt khác vẫn là đúng; sai số liệu hoặc thiếu ý chính là sai. Nếu đáp án chuẩn là "Not answerable" thì chỉ đúng khi mô hình nói không tìm thấy thông tin.
Chỉ trả về JSON: {{"extracted": "...", "correct": true, "reason": "..."}}

Câu hỏi: {question}
Định dạng đáp án: {answer_format}
Đáp án chuẩn: {gold}
Câu trả lời của mô hình: {prediction}
"""


class JudgeResult(BaseModel):
    extracted: str = ""
    correct: bool = False
    reason: str = ""


def _to_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in ("true", "yes", "1", "đúng")
    return bool(value)


class VietnameseJudge:
    def __init__(self, client, model: str, cache_path, chat: Callable = chat_json):
        self.client = client
        self.model = model
        self.cache_path = Path(cache_path)
        self._chat = chat
        self.cache = (
            json.loads(self.cache_path.read_text(encoding="utf-8")) if self.cache_path.exists() else {}
        )

    @staticmethod
    def cache_key(question: str, gold: Any, prediction: str) -> str:
        return hashlib.sha256(f"{question}|{gold}|{prediction}".encode("utf-8")).hexdigest()

    def judge(self, question: str, gold: Any, prediction: str, answer_format: str) -> JudgeResult:
        key = self.cache_key(question, gold, prediction)
        if key in self.cache:
            return JudgeResult(**self.cache[key])
        prompt = JUDGE_PROMPT.format(
            question=question, answer_format=answer_format, gold=gold, prediction=prediction
        )
        raw = self._chat(self.client, self.model, prompt)
        result = JudgeResult(
            extracted=str(raw.get("extracted", "")),
            correct=_to_bool(raw.get("correct", False)),
            reason=str(raw.get("reason", "")),
        )
        self.cache[key] = result.model_dump()
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(self.cache, ensure_ascii=False, indent=2), encoding="utf-8")
        return result
