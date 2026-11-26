import json
from types import SimpleNamespace

import pytest

from Eval.utils.openai_json import chat_json, parse_json_object
from Eval.utils.vi_judge import JudgeResult, VietnameseJudge


class _FakeCompletions:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0

    def create(self, **kwargs):
        self.calls += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=outcome))])


def _client(outcomes):
    completions = _FakeCompletions(outcomes)
    return SimpleNamespace(chat=SimpleNamespace(completions=completions)), completions


def test_parse_json_object_handles_wrapped_text():
    assert parse_json_object('```json\n{"a": 1}\n```') == {"a": 1}
    with pytest.raises(ValueError):
        parse_json_object("no json here")


def test_chat_json_retries_on_rate_limit():
    client, completions = _client([Exception("Error 429: Please try again in 7.5s"), '{"ok": true}'])
    waits = []
    assert chat_json(client, "m", "p", sleep=waits.append) == {"ok": True}
    assert completions.calls == 2
    assert waits == [7.5]


def test_chat_json_gives_up():
    client, _ = _client([Exception("boom")] * 3)
    with pytest.raises(RuntimeError):
        chat_json(client, "m", "p", max_retries=3, sleep=lambda s: None)


def test_judge_caches_and_parses_string_booleans(tmp_path):
    calls = []

    def fake_chat(client, model, prompt):
        calls.append(prompt)
        return {"extracted": "12", "correct": "false", "reason": "sai số"}

    cache = tmp_path / "judge_cache.json"
    judge = VietnameseJudge(client=None, model="m", cache_path=cache, chat=fake_chat)
    first = judge.judge("Bao nhiêu?", "13", "Có 12", "Int")
    second = judge.judge("Bao nhiêu?", "13", "Có 12", "Int")
    assert first == second == JudgeResult(extracted="12", correct=False, reason="sai số")
    assert len(calls) == 1
    assert "Đáp án chuẩn: 13" in calls[0]
    reloaded = VietnameseJudge(client=None, model="m", cache_path=cache, chat=fake_chat)
    reloaded.judge("Bao nhiêu?", "13", "Có 12", "Int")
    assert len(calls) == 1
    assert json.loads(cache.read_text(encoding="utf-8"))


def test_evaluate_variant_writes_eval_vi(tmp_path):
    from Scripts.vi_eval.evaluate import evaluate_variant

    res_dir = tmp_path / "full" / "book-a" / "eval_sach_vi_qa_gbc_standard"
    res_dir.mkdir(parents=True)
    (res_dir / "final_results.json").write_text(json.dumps([
        {"question": "q", "answer": "12", "answer_format": "Int", "question_type": "single",
         "doc_uuid": "book-a", "output": "12"},
    ]), encoding="utf-8")
    judge = SimpleNamespace(judge=lambda *a: JudgeResult(extracted="12", correct=True, reason=""))
    out = evaluate_variant(tmp_path / "full", "sach_vi_qa", judge)
    recs = json.loads(out.read_text(encoding="utf-8"))
    assert out.name == "eval_vi.json" and recs[0]["em"] == 1.0


def test_evaluate_variant_raises_when_no_results(tmp_path):
    from Scripts.vi_eval.evaluate import collect_results, evaluate_variant

    (tmp_path / "full").mkdir()
    with pytest.raises(FileNotFoundError):
        collect_results(tmp_path / "full", "sach_vi_qa")
    with pytest.raises(FileNotFoundError):
        evaluate_variant(tmp_path / "full", "sach_vi_qa", SimpleNamespace(judge=None))


def test_cache_key_includes_model(tmp_path):
    calls = []

    def fake_chat(client, model, prompt):
        calls.append(model)
        return {"extracted": "12", "correct": True, "reason": ""}

    cache = tmp_path / "judge_cache.json"
    a = VietnameseJudge(client=None, model="m1", cache_path=cache, chat=fake_chat)
    a.judge("q", "g", "p", "Str")
    b = VietnameseJudge(client=None, model="m2", cache_path=cache, chat=fake_chat)
    b.judge("q", "g", "p", "Str")
    assert calls == ["m1", "m2"]
    c = VietnameseJudge(client=None, model="m1", cache_path=cache, chat=fake_chat)
    c.judge("q", "g", "p", "Str")
    assert calls == ["m1", "m2"]


def test_corrupted_cache_does_not_crash(tmp_path):
    cache = tmp_path / "judge_cache.json"
    cache.write_text("{not json", encoding="utf-8")
    judge = VietnameseJudge(client=None, model="m", cache_path=cache, chat=lambda *a: {})
    assert judge.cache == {}
