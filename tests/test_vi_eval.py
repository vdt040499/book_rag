import unicodedata
from types import SimpleNamespace

from Eval.utils.vi_eval import (
    NOT_ANSWERABLE,
    evaluate_items,
    is_not_answerable,
    normalize_vi,
    paired_bootstrap_ci,
    score_answer,
    token_f1,
)


def test_normalize_vi_keeps_tones_and_drops_punctuation():
    assert normalize_vi("  Tìm KIẾM khách-hàng! ") == "tìm kiếm khách hàng"
    nfd = unicodedata.normalize("NFD", "Khách hàng")
    assert normalize_vi(nfd) == "khách hàng"
    assert normalize_vi("bán") != normalize_vi("bàn")


def test_not_answerable_synonyms():
    assert is_not_answerable("Tài liệu không đề cập đến điều này.")
    assert is_not_answerable("Không tìm thấy thông tin trong sách")
    assert is_not_answerable("Not answerable")
    assert not is_not_answerable("Tìm kiếm khách hàng tiềm năng")


def test_score_answer_by_format():
    assert score_answer(NOT_ANSWERABLE, "Không tìm thấy thông tin", "None") == 1.0
    assert score_answer(NOT_ANSWERABLE, "12", "None") == 0.0
    assert score_answer("Tìm kiếm khách hàng tiềm năng", "tìm kiếm khách hàng tiềm năng.", "Str") == 1.0
    assert score_answer("12", "12 kỹ thuật", "Int") == 1.0
    assert score_answer("1.000", "1000", "Int") == 1.0
    assert score_answer("12", "Không tìm thấy", "Int") == 0.0
    assert score_answer("2,5", "2.5", "Float") == 1.0
    assert score_answer("['Lắng nghe', 'Đặt câu hỏi']", ["đặt câu hỏi", "lắng nghe"], "List") == 1.0


def test_token_f1():
    assert token_f1("tìm khách hàng mới", "tìm kiếm khách hàng") == 0.75
    assert token_f1("", "") == 1.0
    assert token_f1("abc", "") == 0.0


def test_paired_bootstrap_ci():
    assert paired_bootstrap_ci([1, 0, 1], [1, 0, 1]) == (0.0, 0.0, 0.0)
    assert paired_bootstrap_ci([1.0] * 5, [0.0] * 5) == (1.0, 1.0, 1.0)
    a, b = [1, 0, 1, 1, 0, 1, 0, 1], [0, 0, 1, 0, 0, 1, 0, 0]
    assert paired_bootstrap_ci(a, b) == paired_bootstrap_ci(a, b)
    point, lo, hi = paired_bootstrap_ci(a, b)
    assert lo <= point <= hi


class _FakeJudge:
    def __init__(self):
        self.calls = 0

    def judge(self, question, gold, prediction, answer_format):
        self.calls += 1
        return SimpleNamespace(extracted="12", correct=True, reason="ok")


def test_evaluate_items():
    judge = _FakeJudge()
    items = [
        {"question": "q1", "answer": "12", "answer_format": "Int", "question_type": "single", "output": "Có 12 kỹ thuật."},
        {"question": "q2", "answer": "12", "answer_format": "Int", "question_type": "single", "output": "  "},
    ]
    recs = evaluate_items(items, judge)
    assert judge.calls == 1
    assert recs[0]["em"] == 1.0 and recs[0]["judge_correct"] is True and recs[0]["has_output"] is True
    assert recs[1]["em"] == 0.0 and recs[1]["judge_correct"] is False and recs[1]["has_output"] is False
    assert recs[1]["not_found"] is False


def test_not_answerable_prediction_rules():
    assert is_not_answerable("Không tìm thấy thông tin")
    assert is_not_answerable("Tài liệu không đề cập đến điều này.")
    assert is_not_answerable("Not answerable")
    assert not is_not_answerable("Không tìm thấy ở chương 2, nhưng theo chương 5 là 12")
    assert not is_not_answerable("Cuốn sách nói: không có thông tin nào là vô giá")
    long_text = "Không tìm thấy thông tin " + " ".join(["từ"] * 20)
    assert not is_not_answerable(long_text)


def test_gold_containing_phrase_is_not_na():
    text = "Cuốn sách nói: không có thông tin nào là vô giá"
    assert score_answer(text, text, "Str") == 1.0
    assert score_answer(NOT_ANSWERABLE, "Not answerable", "Str") == 1.0
