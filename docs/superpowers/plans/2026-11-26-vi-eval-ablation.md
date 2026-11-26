# PolyBookRAG: Bộ đánh giá tiếng Việt và Ablation C1–C3 — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Thêm cờ bật/tắt C1/C2/C3, bộ QA tiếng Việt, runner chạy 5 biến thể và evaluator/report để đo PolyBookRAG so với baseline trên sách tiếng Việt.

**Architecture:** Cờ nằm trong block `polybook:` của system config và được đọc qua một helper duy nhất (`polybook_flags`). Code hiện có được rẽ nhánh theo cờ tại các điểm đã liệt kê trong spec §4.2. Các script mới nằm trong `Scripts/vi_eval/` (sinh/duyệt QA, runner, evaluate, report). Evaluator tiếng Việt nằm trong `Eval/utils/` và dùng lại `eval_score` của MMLongBench. Runner gọi `main.py` qua subprocess, đồng thời tái sử dụng index giữa các biến thể theo cây phụ thuộc trong spec §5.2.

**Tech Stack:** Python 3, pydantic v2, PyYAML, pytest, `openai` SDK (client OpenAI-compatible cho Gemini và Groq), pipeline sẵn có (MinerU, Ollama gemma4, Qwen3 embedding/reranker).

**Spec:** `docs/superpowers/specs/2026-11-26-vi-eval-ablation-design.md`

## Global Constraints

- Chạy mọi lệnh từ **gốc repo**, dùng **cùng môi trường Python với `main.py`** (test có import module nặng như `Core.rag.gbc_rag` và `Core.pipelines.kg_extractor`).
- Mặc định cờ: `c1_enrich_context: true`, `c2_language_sync: true`, `c3_robust_retrieval: true`. Nghĩa là mặc định chạy PolyBookRAG.
- Nếu YAML có `rag.enrich_context` mà không có `polybook.c1_enrich_context` thì map sang cờ mới kèm log cảnh báo. Nếu có cả hai, `polybook` được ưu tiên.
- C4 **luôn bật**: bỏ qua kết quả VDB thiếu metadata, mặc định filter/`SUMMARIZE` khi plan global thiếu trường, `_clean_kg_text` giữ dấu Unicode, skyline fallback top-5.
- Biến thể có tên `full`, `no_c1`, `no_c2`, `no_c3`, `baseline`. Thư mục làm việc là `outputs/vi_ablation/<variant>/`.
- Mọi lệnh `main.py` do runner gọi **phải** có `--num 1 --nsplit 1`, vì mặc định của `main.py` là `--num 2 --nsplit 2` và khi đó chỉ chạy nửa sau dataset. Stage `vdb` phải chạy với `--no-resume`.
- Phân bố QA mỗi sách: single 9, multi 5, global 4 (chỉ COUNT/LIST), unanswerable 2. Đáp án ngắn. `evidence_pages` đánh số từ 1.
- Model sinh QA là Gemini (`gemini-2.5-flash`, env `GEMINI_API_KEY`). Model trả lời là `gemma4:e4b` (Ollama). Judge là Groq (`llama-3.3-70b-versatile`, env `GROQ_API_KEY`).
- Chuẩn hoá tiếng Việt: Unicode NFC, lowercase, bỏ dấu câu, gộp khoảng trắng. **Không bỏ dấu thanh.**
- Bootstrap: 1000 lần lấy mẫu, `seed=0`, khoảng tin cậy 95%.
- Không commit secret. Config sinh ra trong `outputs/` (đã có trong `.gitignore`).
- Commit message kết thúc bằng dòng `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## File Structure

| File | Trách nhiệm |
|---|---|
| `pytest.ini`, `requirements-dev.txt` | Cấu hình test (`pythonpath = .`), khai báo pytest |
| `Core/configs/polybook_config.py` | `PolyBookConfig` (3 cờ) |
| `Core/configs/system_config.py` | gắn `polybook` vào `SystemConfig`, map key cũ |
| `Core/utils/polybook_flags.py` | `polybook_flags()`, `get_language_name()`, `summary_language()` |
| `Core/prompts/language_rule.py` | Biến đổi prompt khi C2 tắt: `kg_language_rule()`, `strip_answer_language_rule()`, `answer_language_instruction()` |
| `Core/pipelines/vdb_index.py` | C1: `_resolve_enrich_context` đọc cờ mới |
| `Core/pipelines/tree_node_summary.py` | C2: ngôn ngữ tóm tắt |
| `Core/pipelines/kg_extractor.py`, `Core/pipelines/kg_builder.py` | C2: ngôn ngữ KG và ép mô tả tiêu đề sang tiếng Việt. C3: lọc nhiễu và chuẩn hoá quan hệ |
| `Core/rag/gbc_answer.py` | C2: yêu cầu ngôn ngữ câu trả lời |
| `Core/rag/gbc_rag.py` | C1 (rerank) và C3 (fallback mapping, section, root) |
| `Eval/utils/vi_eval.py` | Chuẩn hoá, `score_answer`, `token_f1`, bootstrap, `evaluate_items` |
| `Eval/utils/openai_json.py` | Client OpenAI-compatible và `chat_json` có retry |
| `Eval/utils/vi_judge.py` | `VietnameseJudge` (rút gọn câu trả lời + chấm đúng/sai, có cache) |
| `Scripts/vi_eval/qa_common.py` | `flatten_tree`, sampler, `tree_stats` (thuần, test được) |
| `Scripts/vi_eval/book_stats.py` | CLI thống kê sách |
| `Scripts/vi_eval/generate_qa.py` | Prompt, `make_record`, `generate_for_doc`, CLI sinh draft |
| `Scripts/vi_eval/finalize_qa.py` | Validate draft đã duyệt và xuất dataset |
| `Scripts/vi_eval/evaluate.py` | Chấm một biến thể, ghi ra `eval_vi.json` |
| `Scripts/vi_eval/run_ablation.py` | Runner 5 biến thể |
| `Scripts/vi_eval/report.py` | `report.md` / `report.csv` |
| `tests/test_polybook_flags.py`, `tests/test_vi_eval.py`, `tests/test_vi_judge.py`, `tests/test_vi_qa.py`, `tests/test_run_ablation.py`, `tests/test_vi_report.py` | Test |

---

### Task 1: Hạ tầng test và `PolyBookConfig`

**Files:**
- Create: `pytest.ini`, `requirements-dev.txt`, `tests/__init__.py`, `Core/configs/polybook_config.py`, `Core/utils/polybook_flags.py`, `tests/test_polybook_flags.py`
- Modify: `Core/configs/system_config.py`

**Interfaces:**
- Produces:
  - `PolyBookConfig(c1_enrich_context: bool = True, c2_language_sync: bool = True, c3_robust_retrieval: bool = True)`
  - `SystemConfig.polybook: PolyBookConfig`
  - `polybook_flags(cfg: Any) -> PolyBookConfig` (trả về cấu hình mặc định khi `cfg` là `None` hoặc không có `polybook`)
  - `get_language_name(lang_code: str) -> str`
  - `summary_language(cfg: Any) -> str`

- [ ] **Step 1: Tạo cấu hình test**

`pytest.ini`:
```ini
[pytest]
pythonpath = .
testpaths = tests
```

`requirements-dev.txt`:
```
pytest>=7.0
```

`tests/__init__.py`: file rỗng.

Run: `python -m pip install -r requirements-dev.txt`

- [ ] **Step 2: Viết test thất bại**

`tests/test_polybook_flags.py`:
```python
import textwrap
from types import SimpleNamespace

from Core.configs.polybook_config import PolyBookConfig


def _write_yaml(tmp_path, text):
    path = tmp_path / "cfg.yaml"
    path.write_text(textwrap.dedent(text), encoding="utf-8")
    return str(path)


def test_defaults_all_on():
    flags = PolyBookConfig()
    assert flags.c1_enrich_context and flags.c2_language_sync and flags.c3_robust_retrieval


def test_load_polybook_block(tmp_path):
    from Core.configs.system_config import load_system_config

    cfg = load_system_config(_write_yaml(tmp_path, """
        polybook:
          c2_language_sync: false
        rag:
          strategy: gbc
    """))
    assert cfg.polybook.c2_language_sync is False
    assert cfg.polybook.c1_enrich_context is True


def test_legacy_enrich_context_maps_to_c1(tmp_path):
    from Core.configs.system_config import load_system_config

    cfg = load_system_config(_write_yaml(tmp_path, """
        rag:
          strategy: gbc
          enrich_context: false
    """))
    assert cfg.polybook.c1_enrich_context is False


def test_polybook_block_wins_over_legacy(tmp_path):
    from Core.configs.system_config import load_system_config

    cfg = load_system_config(_write_yaml(tmp_path, """
        polybook:
          c1_enrich_context: true
        rag:
          strategy: gbc
          enrich_context: false
    """))
    assert cfg.polybook.c1_enrich_context is True


def test_polybook_flags_defaults_when_missing():
    from Core.utils.polybook_flags import polybook_flags

    assert polybook_flags(None) == PolyBookConfig()
    assert polybook_flags(SimpleNamespace()) == PolyBookConfig()


def test_summary_language():
    from Core.utils.polybook_flags import summary_language

    on = SimpleNamespace(polybook=PolyBookConfig(), mineru=SimpleNamespace(lang="vi"))
    off = SimpleNamespace(polybook=PolyBookConfig(c2_language_sync=False), mineru=SimpleNamespace(lang="vi"))
    assert summary_language(on) == "Vietnamese"
    assert summary_language(off) == "English"
```

- [ ] **Step 3: Chạy test để xác nhận thất bại**

Run: `python -m pytest tests/test_polybook_flags.py -v`
Expected: FAIL với lỗi `ModuleNotFoundError: No module named 'Core.configs.polybook_config'`.

- [ ] **Step 4: Viết code**

`Core/configs/polybook_config.py`:
```python
from pydantic import BaseModel, Field


class PolyBookConfig(BaseModel):
    """Feature flags for PolyBookRAG improvements.

    See docs/superpowers/specs/2026-11-26-vi-eval-ablation-design.md §4.
    All flags on = PolyBookRAG; all off = BookRAG baseline (C4 stays on).
    """

    c1_enrich_context: bool = Field(
        default=True, description="C1: breadcrumbs + parent summary before embed/rerank."
    )
    c2_language_sync: bool = Field(
        default=True,
        description="C2: summaries, KG descriptions and answers follow the document/question language.",
    )
    c3_robust_retrieval: bool = Field(
        default=True, description="C3: retrieval fallbacks and KG noise filtering."
    )
```

`Core/utils/polybook_flags.py`:
```python
from typing import Any

from Core.configs.polybook_config import PolyBookConfig

LANGUAGE_NAMES = {
    "vi": "Vietnamese",
    "en": "English",
    "zh": "Chinese",
    "ja": "Japanese",
    "ko": "Korean",
}


def polybook_flags(cfg: Any) -> PolyBookConfig:
    """Single access point for PolyBookRAG flags. Defaults to all-on."""
    flags = getattr(cfg, "polybook", None) if cfg is not None else None
    return flags if isinstance(flags, PolyBookConfig) else PolyBookConfig()


def get_language_name(lang_code: str) -> str:
    return LANGUAGE_NAMES.get((lang_code or "").lower(), "the same as the document")


def summary_language(cfg: Any) -> str:
    """Language for tree-node summaries: document language with C2, English without."""
    if not polybook_flags(cfg).c2_language_sync:
        return "English"
    mineru = getattr(cfg, "mineru", None)
    return get_language_name(getattr(mineru, "lang", None) or "vi")
```

Sửa `Core/configs/system_config.py`:

(a) Thêm import ở đầu file, ngay sau `from typing import Optional`:
```python
import logging

from Core.configs.polybook_config import PolyBookConfig

log = logging.getLogger(__name__)
```

(b) Trong `class SystemConfig`, ngay trước dòng `# Paths`, thêm:
```python
    # PolyBookRAG feature flags (C1–C3)
    polybook: PolyBookConfig = Field(default_factory=PolyBookConfig)
```

(c) Thay toàn bộ hàm `load_system_config` bằng:
```python
def _apply_legacy_polybook_keys(raw_config: dict) -> dict:
    """Map deprecated rag.enrich_context to polybook.c1_enrich_context."""
    rag_data = raw_config.get("rag") or {}
    polybook = dict(raw_config.get("polybook") or {})
    if "enrich_context" in rag_data and "c1_enrich_context" not in polybook:
        log.warning(
            "rag.enrich_context is deprecated; use polybook.c1_enrich_context instead."
        )
        polybook["c1_enrich_context"] = bool(rag_data["enrich_context"])
    raw_config["polybook"] = polybook
    return raw_config


def load_system_config(path: str = "../configs/default.yaml") -> SystemConfig:
    with open(path, "r") as f:
        raw_config = yaml.safe_load(f) or {}

    raw_config = _apply_legacy_polybook_keys(raw_config)

    if "rag" in raw_config:
        rag_data = raw_config["rag"]
        raw_config["rag"] = {"strategy_config": rag_data}

    cfg = SystemConfig(**raw_config)
    return cfg
```

- [ ] **Step 5: Chạy test để xác nhận thành công**

Run: `python -m pytest tests/test_polybook_flags.py -v`
Expected: 6 passed.

Run: `python -c "from Core.configs.system_config import load_system_config as l; print(l('config/gbc.yaml').polybook)"`
Expected: `c1_enrich_context=True c2_language_sync=True c3_robust_retrieval=True`

- [ ] **Step 6: Commit**

```bash
git add pytest.ini requirements-dev.txt tests/__init__.py tests/test_polybook_flags.py Core/configs/polybook_config.py Core/configs/system_config.py Core/utils/polybook_flags.py
git commit -m "Add PolyBookConfig feature flags with legacy enrich_context mapping

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 2: Nối cờ C1 (enrich_context)

**Files:**
- Modify: `Core/pipelines/vdb_index.py:27-35` (`_resolve_enrich_context`)
- Modify: `Core/rag/gbc_rag.py` (`__init__` và `get_GBC_info`)
- Test: `tests/test_polybook_flags.py`

**Interfaces:**
- Consumes: `polybook_flags(cfg)` (Task 1)
- Produces:
  - `GBCRAG.flags: PolyBookConfig`, gán trong `__init__` từ `gbc_index.config`. Task 3 và Task 5 dùng thuộc tính này.
  - `_resolve_enrich_context(tree) -> bool` đọc `tree.cfg.polybook.c1_enrich_context`.

- [ ] **Step 1: Viết test thất bại** (thêm vào cuối `tests/test_polybook_flags.py`)

```python
def test_resolve_enrich_context_reads_polybook():
    from Core.pipelines.vdb_index import _resolve_enrich_context

    on = SimpleNamespace(cfg=SimpleNamespace(polybook=PolyBookConfig()))
    off = SimpleNamespace(cfg=SimpleNamespace(polybook=PolyBookConfig(c1_enrich_context=False)))
    assert _resolve_enrich_context(on) is True
    assert _resolve_enrich_context(off) is False
    assert _resolve_enrich_context(SimpleNamespace(cfg=None)) is True
```

- [ ] **Step 2: Chạy test để xác nhận thất bại**

Run: `python -m pytest tests/test_polybook_flags.py::test_resolve_enrich_context_reads_polybook -v`
Expected: FAIL ở dòng `assert _resolve_enrich_context(off) is False` (code cũ đọc `tree.cfg.rag...`, không tìm thấy nên trả về `True`).

- [ ] **Step 3: Viết code**

`Core/pipelines/vdb_index.py`: thêm import cạnh các import khác ở đầu file:
```python
from Core.utils.polybook_flags import polybook_flags
```
rồi thay hàm `_resolve_enrich_context` bằng:
```python
def _resolve_enrich_context(tree: DocumentTree, default: bool = True) -> bool:
    """Resolve C1 flag (polybook.c1_enrich_context) from the tree's runtime SystemConfig."""
    tree_cfg = getattr(tree, "cfg", None)
    if tree_cfg is None:
        return default
    return polybook_flags(tree_cfg).c1_enrich_context
```

`Core/rag/gbc_rag.py`:
- Thêm import: `from Core.utils.polybook_flags import polybook_flags`
- Trong `__init__`, ngay sau dòng `self.gbc_index = gbc_index`, thêm:
```python
        # PolyBookRAG feature flags (C1–C3), read from the index's SystemConfig.
        self.flags = polybook_flags(getattr(gbc_index, "config", None))
```
- Trong `get_GBC_info`, đổi đối số `enrich_context=self.cfg.enrich_context,` thành:
```python
            enrich_context=self.flags.c1_enrich_context,
```

- [ ] **Step 4: Chạy test để xác nhận thành công**

Run: `python -m pytest tests/test_polybook_flags.py -v`
Expected: 7 passed.

Run: `grep -n "cfg.enrich_context" Core/rag/gbc_rag.py`
Expected: không có kết quả.

- [ ] **Step 5: Commit**

```bash
git add Core/pipelines/vdb_index.py Core/rag/gbc_rag.py tests/test_polybook_flags.py
git commit -m "Wire C1 enrich_context through polybook flags

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 3: C2, ngôn ngữ tóm tắt và câu trả lời

**Files:**
- Create: `Core/prompts/language_rule.py`
- Modify: `Core/pipelines/tree_node_summary.py:14-22` (xoá `get_language_name` cục bộ) và `:216-217`
- Modify: `Core/rag/gbc_answer.py` (`AnswerAgent`)
- Modify: `Core/rag/gbc_rag.py` (khởi tạo `AnswerAgent`)
- Test: `tests/test_polybook_flags.py`

**Interfaces:**
- Consumes: `summary_language`, `get_language_name` (Task 1); `GBCRAG.flags` (Task 2)
- Produces:
  - `strip_answer_language_rule(prompt: str) -> str`
  - `answer_language_instruction(language_sync: bool) -> str`
  - `kg_language_rule(prompt: str, language_sync: bool) -> str` (Task 4 dùng)
  - `AnswerAgent(llm, vlm, variant=None, language_sync: bool = True)` với các thuộc tính `iter_sys_prompt` và `synthesis_sys_prompt`

- [ ] **Step 1: Viết test thất bại** (thêm vào cuối `tests/test_polybook_flags.py`)

```python
def test_strip_answer_language_rule_on_real_prompts():
    from Core.prompts.gbc_prompt import ITER_GENERATION_SYS_PROMPT, SYNTHESIS_SYS_PROMPT
    from Core.prompts.language_rule import strip_answer_language_rule

    for prompt in (ITER_GENERATION_SYS_PROMPT, SYNTHESIS_SYS_PROMPT):
        assert "same language" in prompt.lower()
        stripped = strip_answer_language_rule(prompt)
        assert "same language" not in stripped.lower()
        assert "vietnamese" not in stripped.lower()
        assert stripped.strip()


def test_answer_language_instruction():
    from Core.prompts.language_rule import answer_language_instruction

    assert "Vietnamese" in answer_language_instruction(True)
    assert answer_language_instruction(False) == ""


def test_answer_agent_language_sync_flag():
    from Core.rag.gbc_answer import AnswerAgent

    on = AnswerAgent(llm=None, vlm=None)
    off = AnswerAgent(llm=None, vlm=None, language_sync=False)
    assert "Vietnamese" in on._language_instruction("Câu hỏi?")
    assert off._language_instruction("Câu hỏi?") == ""
    assert "same language" in on.iter_sys_prompt.lower()
    assert "same language" not in off.iter_sys_prompt.lower()
    assert "same language" not in off.synthesis_sys_prompt.lower()


def test_tree_node_summary_uses_shared_language_helpers():
    import Core.pipelines.tree_node_summary as tns
    from Core.utils import polybook_flags as pf

    assert tns.get_language_name is pf.get_language_name
    assert tns.summary_language is pf.summary_language
```

- [ ] **Step 2: Chạy test để xác nhận thất bại**

Run: `python -m pytest tests/test_polybook_flags.py -v -k "language"`
Expected: FAIL với lỗi `ModuleNotFoundError: No module named 'Core.prompts.language_rule'`.

- [ ] **Step 3: Tạo `Core/prompts/language_rule.py`**

```python
"""Prompt transforms for PolyBookRAG C2 (language sync) ablation.

When c2_language_sync is OFF we emulate the original BookRAG behaviour:
KG descriptions are produced in English and answers get no language instruction.
"""
import re

_ANSWER_LANGUAGE_LINE = re.compile(
    r"^[^\n]*(?:respond in the same language as the user's question"
    r"|If the user asks in Vietnamese, answer in Vietnamese)[^\n]*\n?",
    re.IGNORECASE | re.MULTILINE,
)

_KG_LANGUAGE_RULES = [
    (
        re.compile(r"Return output in the same language as the provided text"),
        "Return output in English",
    ),
    (
        re.compile(
            r"(?:MUST|must) (?:match the language of|use the same language as"
            r"|be written in the same language as)[^.\n]*\."
        ),
        "MUST be written in English.",
    ),
]


def strip_answer_language_rule(prompt: str) -> str:
    """Remove answer-language lines from a system prompt (C2 off)."""
    return _ANSWER_LANGUAGE_LINE.sub("", prompt)


def answer_language_instruction(language_sync: bool) -> str:
    if not language_sync:
        return ""
    return (
        "Important: Respond in the same language as the user's question. "
        "If the user asks in Vietnamese, answer in Vietnamese."
    )


def kg_language_rule(prompt: str, language_sync: bool) -> str:
    """With C2 on, keep 'same language' rules; with C2 off, force English output."""
    if language_sync:
        return prompt
    for pattern, replacement in _KG_LANGUAGE_RULES:
        prompt = pattern.sub(replacement, prompt)
    return prompt
```

- [ ] **Step 4: Sửa `Core/pipelines/tree_node_summary.py`**

- Xoá toàn bộ hàm `get_language_name` (các dòng 14–22).
- Thêm import (sau dòng `from Core.utils.utils import num_tokens, TextProcessor`):
```python
from Core.utils.polybook_flags import get_language_name, summary_language  # noqa: F401
```
- Thay hai dòng
```python
            lang_code = tree_index.cfg.mineru.lang if hasattr(tree_index.cfg, 'mineru') else "vi"
            lang_name = get_language_name(lang_code)
```
bằng
```python
            # C2: document language when language sync is on, English otherwise.
            lang_name = summary_language(tree_index.cfg)
```

- [ ] **Step 5: Sửa `Core/rag/gbc_answer.py`**

Đổi các tham chiếu prompt bên trong class (chỉ phần từ `class AnswerAgent:` trở đi, để giữ nguyên dòng import):
```bash
python - <<'EOF'
from pathlib import Path
p = Path("Core/rag/gbc_answer.py")
text = p.read_text(encoding="utf-8")
head, sep, body = text.partition("class AnswerAgent:")
body = body.replace("ITER_GENERATION_SYS_PROMPT", "self.iter_sys_prompt")
body = body.replace("SYNTHESIS_SYS_PROMPT", "self.synthesis_sys_prompt")
p.write_text(head + sep + body, encoding="utf-8")
EOF
```

Thêm import ở đầu file:
```python
from Core.prompts.language_rule import answer_language_instruction, strip_answer_language_rule
```

Thay `__init__` và `_language_instruction` của `AnswerAgent` bằng:
```python
    def __init__(self, llm: LLM, vlm: VLM, variant: str = None, language_sync: bool = True):
        self.llm = llm
        self.vlm = vlm
        self.variant = variant
        # C2: keep answer-language instructions only when language sync is on.
        self.language_sync = language_sync
        if language_sync:
            self.iter_sys_prompt = ITER_GENERATION_SYS_PROMPT
            self.synthesis_sys_prompt = SYNTHESIS_SYS_PROMPT
        else:
            self.iter_sys_prompt = strip_answer_language_rule(ITER_GENERATION_SYS_PROMPT)
            self.synthesis_sys_prompt = strip_answer_language_rule(SYNTHESIS_SYS_PROMPT)

    def _language_instruction(self, query: str) -> str:
        """Return a strict language instruction aligned with the user's query (C2)."""
        return answer_language_instruction(self.language_sync)
```

Run: `grep -n "ITER_GENERATION_SYS_PROMPT\|SYNTHESIS_SYS_PROMPT" Core/rag/gbc_answer.py`
Expected: chỉ còn dòng import và 4 dòng trong `__init__` mới viết.

- [ ] **Step 6: Truyền cờ vào `AnswerAgent` trong `Core/rag/gbc_rag.py`**

```python
        self.answer = AnswerAgent(
            llm=self.llm,
            vlm=self.vlm,
            variant=self.variant,
            language_sync=self.flags.c2_language_sync,
        )
```

- [ ] **Step 7: Chạy test để xác nhận thành công**

Run: `python -m pytest tests/test_polybook_flags.py -v`
Expected: 11 passed.

- [ ] **Step 8: Commit**

```bash
git add Core/prompts/language_rule.py Core/pipelines/tree_node_summary.py Core/rag/gbc_answer.py Core/rag/gbc_rag.py tests/test_polybook_flags.py
git commit -m "Gate summary and answer language sync behind C2 flag

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 4: C2 và C3 phía offline trong KG extractor

**Files:**
- Modify: `Core/pipelines/kg_extractor.py`: `LLMExtractor.__init__`, 6 chỗ `.format(` (khoảng dòng 329, 466, 602, 717, 797, 895), `KGExtractor.__init__`, `res_repair`, `extract_title`
- Modify: `Core/pipelines/kg_builder.py:104-110`
- Test: `tests/test_polybook_flags.py`

**Interfaces:**
- Consumes: `kg_language_rule` (Task 3), `PolyBookConfig` (Task 1)
- Produces:
  - `KGExtractor(cfg_graph, llm=None, vlm=None, save_path=None, force_rebuild=False, polybook: Optional[PolyBookConfig] = None)` với thuộc tính `self.flags`
  - `LLMExtractor(graph_config, llm, vlm=None, language_sync: bool = True)`

- [ ] **Step 1: Viết test thất bại** (thêm vào cuối `tests/test_polybook_flags.py`)

```python
KG_TEMPLATE_NAMES = [
    "ENTITY_EXTRACTION",
    "TABLE_ENTITY_EXTRACTION",
    "TABLE_DESCRIPTION_EXTRACTION",
    "TABLE_BODY_EXTRACTION",
    "IMAGE_ENTITY_EXTRACTION",
    "EQUATION_ENTITY_EXTRACTION",
    "SECTION_ENTITY_EXTRACTION",
]


def test_kg_language_rule_forces_english_without_touching_placeholders():
    import re
    import Core.prompts.kg_prompt as kp
    from Core.prompts.language_rule import kg_language_rule

    for name in KG_TEMPLATE_NAMES:
        template = getattr(kp, name)
        assert kg_language_rule(template, True) == template
        english = kg_language_rule(template, False)
        assert not re.search(r"same language|match the language", english, re.IGNORECASE), name
        assert english.count("{") == template.count("{"), name


def _make_kg_extractor(flags):
    from Core.pipelines.kg_extractor import KGExtractor

    ext = KGExtractor.__new__(KGExtractor)
    ext.flags = flags
    ext.cfg_graph = SimpleNamespace(max_entity_name_words=4, max_entity_name_chars=120)
    return ext


def _kg_res():
    from Core.Index.Graph import Entity, Relationship

    return {
        "entities": [
            Entity(entity_name="Chốt sale", entity_type="concept", description="x"),
            Entity(entity_name="một tên thực thể rất dài quá mức cho phép", entity_type="concept", description="y"),
            Entity(entity_name="Khách hàng", entity_type="person", description="z"),
        ],
        "relations": [
            Relationship(src_entity_name="Chốt sale", tgt_entity_name="Khách hàng",
                         relation_name="Tác Động Đến!!", description="d"),
        ],
    }


def test_res_repair_noise_filter_and_relation_normalization_follow_c3():
    on = _make_kg_extractor(PolyBookConfig()).res_repair(_kg_res())
    off = _make_kg_extractor(PolyBookConfig(c3_robust_retrieval=False)).res_repair(_kg_res())

    on_names = {e.entity_name for e in on["entities"]}
    off_names = {e.entity_name for e in off["entities"]}
    assert "một tên thực thể rất dài quá mức cho phép" not in on_names
    assert "một tên thực thể rất dài quá mức cho phép" in off_names
    assert on["relations"][0].relation_name == "tác_động_đến"
    assert off["relations"][0].relation_name == "Tác Động Đến!!"


def test_kg_extractor_default_flags_and_llm_extractor_language():
    from Core.pipelines.kg_extractor import LLMExtractor

    graph_cfg = SimpleNamespace(max_gleaning=0, image_description_force=False)
    assert LLMExtractor(graph_config=graph_cfg, llm=None).language_sync is True
    assert LLMExtractor(graph_config=graph_cfg, llm=None, language_sync=False).language_sync is False
```

- [ ] **Step 2: Chạy test để xác nhận thất bại**

Run: `python -m pytest tests/test_polybook_flags.py -v -k "kg or res_repair"`
Expected: `test_kg_language_rule_...` PASS (đã có từ Task 3). Hai test còn lại FAIL: `res_repair` vẫn lọc thực thể khi C3 tắt, và `LLMExtractor` chưa có tham số `language_sync`.

Nếu `test_kg_language_rule_...` FAIL ở một template nào đó, nghĩa là template đó có cách viết "same language" khác. Khi đó bổ sung một cặp `(pattern, replacement)` vào `_KG_LANGUAGE_RULES` trong `Core/prompts/language_rule.py` cho đến khi test pass.

- [ ] **Step 3: Sửa `Core/pipelines/kg_extractor.py`**

Import (thêm vào nhóm import đầu file):
```python
from typing import Optional

from Core.configs.polybook_config import PolyBookConfig
from Core.prompts.language_rule import kg_language_rule
```

`LLMExtractor.__init__`:
```python
    def __init__(
        self,
        graph_config: GraphConfig,
        llm: LLM,
        vlm: VLM = None,
        language_sync: bool = True,
    ):
        self.llm = llm
        self.max_gleaning = graph_config.max_gleaning
        self.graph_config: GraphConfig = graph_config
        # C2: keep "same language" rules when on; force English output when off.
        self.language_sync = language_sync
        if self.graph_config.image_description_force:
            self.vlm = vlm
        else:
            self.vlm = None
```

Ở cả 6 câu lệnh có dạng `prompt = <TEMPLATE>.format(...)` trong `LLMExtractor` (các template `ENTITY_EXTRACTION`, `TABLE_DESCRIPTION_EXTRACTION`, `TABLE_BODY_EXTRACTION`, `IMAGE_ENTITY_EXTRACTION`, `EQUATION_ENTITY_EXTRACTION`, `SECTION_ENTITY_EXTRACTION`), thêm **ngay sau câu lệnh, cùng mức thụt lề**:
```python
        prompt = kg_language_rule(prompt, self.language_sync)
```
Run: `grep -c "kg_language_rule(prompt, self.language_sync)" Core/pipelines/kg_extractor.py`
Expected: `6`

`KGExtractor.__init__`: thêm tham số và truyền cờ xuống:
```python
    def __init__(
        self,
        cfg_graph: GraphConfig,
        llm: LLM = None,
        vlm: VLM = None,
        save_path: str = None,
        # force_rebuild: bool = True,
        force_rebuild: bool = False,
        polybook: Optional[PolyBookConfig] = None,
    ):
        self.cfg_graph = cfg_graph
        self.flags = polybook or PolyBookConfig()
        extractor_type = cfg_graph.extractor_type
        if extractor_type == "local":
            self.extractor = LocalExtractor(cfg_graph.local_model_name)
        elif extractor_type == "llm":
            self.extractor = LLMExtractor(
                graph_config=cfg_graph,
                llm=llm,
                vlm=vlm,
                language_sync=self.flags.c2_language_sync,
            )
```
(phần còn lại của `__init__` giữ nguyên)

Trong `res_repair`, thay
```python
            if self._is_noisy_entity(entity):
                continue
```
bằng
```python
            # C3: drop noisy entities (overlong names, sentence-like titles).
            if self.flags.c3_robust_retrieval and self._is_noisy_entity(entity):
                continue
```
và thay
```python
            relation.relation_name = _normalize_relation_name(relation.relation_name)
```
bằng
```python
            # C3: normalize relation names (snake_case, unicode-safe, <=60 chars).
            if self.flags.c3_robust_retrieval:
                relation.relation_name = _normalize_relation_name(relation.relation_name)
```

Trong `extract_title`, thay
```python
        if _contains_vietnamese(node.meta_info.content):
```
bằng
```python
        if self.flags.c2_language_sync and _contains_vietnamese(node.meta_info.content):
```

- [ ] **Step 4: Truyền cờ trong `Core/pipelines/kg_builder.py`**

```python
    kg_extractor = KGExtractor(
        cfg_graph=cfg.graph,
        llm=llm,
        vlm=vlm,
        save_path=cfg.save_path,
        force_rebuild=cfg.graph.force_reextract_kg,
        polybook=cfg.polybook,
    )
```

- [ ] **Step 5: Chạy test để xác nhận thành công**

Run: `python -m pytest tests/test_polybook_flags.py -v`
Expected: 14 passed.

- [ ] **Step 6: Commit**

```bash
git add Core/pipelines/kg_extractor.py Core/pipelines/kg_builder.py Core/prompts/language_rule.py tests/test_polybook_flags.py
git commit -m "Gate KG language rules (C2) and noise filtering (C3) behind flags

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 5: C3 phía online trong GBCRAG

**Files:**
- Modify: `Core/rag/gbc_rag.py`: `_entity_map`, `_get_query_entity`, `llm_section_selection`, `_retrieve`
- Test: `tests/test_polybook_flags.py`

**Interfaces:**
- Consumes: `GBCRAG.flags` (Task 2)
- Produces: khi `c3_robust_retrieval=False`:
  - không truy vấn lại VDB bằng tên thực thể thô;
  - không seed top-3 thực thể khi mapping rỗng;
  - không fallback về nút gốc: `_retrieve` trả về với `retrieval_sec_ids == []` và **không** gọi `get_GBC_info`.

- [ ] **Step 1: Viết test thất bại** (thêm vào cuối `tests/test_polybook_flags.py`)

```python
class _FakeVDB:
    def __init__(self, by_query):
        self.by_query = by_query

    def search(self, query_text, top_k):
        return self.by_query.get(query_text, [])


def _fake_gbcrag(flags, vdb, llm_entities=None):
    from Core.rag.gbc_rag import GBCRAG

    graph = SimpleNamespace(
        get_node_name_from_str=lambda name, typ: f"{name}|{typ}",
        get_node_name_from_entity=lambda e: f"{e.entity_name}|{e.entity_type}",
    )
    fake = SimpleNamespace(
        flags=flags,
        threshold_e=0.3,
        gbc_index=SimpleNamespace(entity_vdb=vdb, GraphIndex=graph),
        llm=SimpleNamespace(
            get_json_completion=lambda prompt, schema: SimpleNamespace(entities=llm_entities or [])
        ),
    )
    fake._entity_map = lambda ents, force_one=False: GBCRAG._entity_map(fake, ents, force_one)
    return fake


def test_entity_map_raw_name_retry_only_with_c3():
    from Core.rag.gbc_rag import GBCRAG

    hit = [{"metadata": {"entity_name": "chốt sale", "entity_type": "CONCEPT"}, "distance": 0.1}]
    ent = SimpleNamespace(entity_name="Chốt Sale", entity_type="concept")
    on = _fake_gbcrag(PolyBookConfig(), _FakeVDB({"chốt sale": hit}))
    off = _fake_gbcrag(PolyBookConfig(c3_robust_retrieval=False), _FakeVDB({"chốt sale": hit}))
    assert dict(GBCRAG._entity_map(on, [ent])) == {"Name: chốt sale\\nType: CONCEPT": ["chốt sale|CONCEPT"]}
    assert dict(GBCRAG._entity_map(off, [ent])) == {}


def test_query_entity_top3_fallback_only_with_c3():
    from Core.Index.Graph import Entity
    from Core.rag.gbc_rag import GBCRAG

    query = "Doanh số tăng bao nhiêu?"
    retrieved = [
        {"metadata": {"entity_name": f"e{i}", "entity_type": "CONCEPT"}, "distance": 0.5}
        for i in range(5)
    ]
    llm_ents = [Entity(entity_name="không khớp", entity_type="concept")]
    on = _fake_gbcrag(PolyBookConfig(), _FakeVDB({query: retrieved}), llm_ents)
    off = _fake_gbcrag(PolyBookConfig(c3_robust_retrieval=False), _FakeVDB({query: retrieved}),
                       [Entity(entity_name="không khớp", entity_type="concept")])
    assert len(GBCRAG._get_query_entity(on, query)) == 3
    assert len(GBCRAG._get_query_entity(off, query)) == 0


def test_retrieve_root_fallback_only_with_c3():
    from Core.rag.gbc_rag import GBCRAG
    from Core.rag.gbc_utils import SubStep

    calls = []

    def build(flags):
        fake = SimpleNamespace(
            flags=flags,
            variant="standard",
            gbc_index=SimpleNamespace(TreeIndex=SimpleNamespace(root_node=SimpleNamespace(index_id=0))),
        )
        fake._get_query_entity = lambda q: {}
        fake.link_tree_node = lambda m: []
        fake.get_GBC_info = lambda ctx: calls.append(list(ctx.retrieval_sec_ids))
        return fake

    ctx_on = SubStep(sub_query="q", sub_number=0)
    GBCRAG._retrieve(build(PolyBookConfig()), "q", ctx_on)
    assert calls == [[0]]

    calls.clear()
    ctx_off = SubStep(sub_query="q", sub_number=0)
    GBCRAG._retrieve(build(PolyBookConfig(c3_robust_retrieval=False)), "q", ctx_off)
    assert calls == []
    assert ctx_off.retrieval_sec_ids == []
```

- [ ] **Step 2: Chạy test để xác nhận thất bại**

Run: `python -m pytest tests/test_polybook_flags.py -v -k "entity_map or query_entity or retrieve_root"`
Expected: cả 3 FAIL ở các assertion của nhánh `off` (code hiện tại vẫn luôn dùng fallback).

- [ ] **Step 3: Viết code trong `Core/rag/gbc_rag.py`**

`_entity_map`: thay
```python
            if not query_res and ent_name:
```
bằng
```python
            # C3: retry the VDB with the raw entity name when the structured query misses.
            if not query_res and ent_name and self.flags.c3_robust_retrieval:
```

`_get_query_entity`: thay
```python
        if len(Qent_GBCent_map) == 0 and retrieval_node_names:
```
bằng
```python
        # C3: seed mapping from the top query-retrieved entities when mapping is empty.
        if self.flags.c3_robust_retrieval and len(Qent_GBCent_map) == 0 and retrieval_node_names:
```

`llm_section_selection`: thay
```python
        if not retrieval_sec_ids:
            log.warning(
                "Section selection returned no candidate sections. Falling back to root section."
            )
            retrieval_sec_ids = [self.gbc_index.TreeIndex.root_node.index_id]
```
bằng
```python
        # C3: fall back to the root section when no section was selected.
        if not retrieval_sec_ids and self.flags.c3_robust_retrieval:
            log.warning(
                "Section selection returned no candidate sections. Falling back to root section."
            )
            retrieval_sec_ids = [self.gbc_index.TreeIndex.root_node.index_id]
```

`_retrieve`: thay khối
```python
        if not tree_nodes:
            log.warning(
                "No linked tree nodes from entities. Falling back to root section retrieval."
            )
            iter_context.retrieval_sec_ids = [self.gbc_index.TreeIndex.root_node.index_id]
            self.get_GBC_info(iter_context)
            return
```
bằng
```python
        if not tree_nodes:
            if not self.flags.c3_robust_retrieval:
                log.warning("No linked tree nodes and C3 disabled: retrieval context is empty.")
                return
            log.warning(
                "No linked tree nodes from entities. Falling back to root section retrieval."
            )
            iter_context.retrieval_sec_ids = [self.gbc_index.TreeIndex.root_node.index_id]
            self.get_GBC_info(iter_context)
            return
```
và ngay trước dòng `# 4. Graph-based retrieval on subgraph projected by the subtree (Select Section)` thêm:
```python
        if not iter_context.retrieval_sec_ids:
            # Only reachable with C3 disabled (no root fallback).
            log.warning("No section selected and C3 disabled: retrieval context is empty.")
            return
```

- [ ] **Step 4: Chạy test để xác nhận thành công**

Run: `python -m pytest tests/test_polybook_flags.py -v`
Expected: 17 passed.

- [ ] **Step 5: Commit**

```bash
git add Core/rag/gbc_rag.py tests/test_polybook_flags.py
git commit -m "Gate online retrieval fallbacks behind C3 flag

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 6: Chấm điểm tiếng Việt (`vi_eval`)

**Files:**
- Create: `Eval/utils/vi_eval.py`, `tests/test_vi_eval.py`

**Interfaces:**
- Consumes: `Eval.utils.eval_score.eval_score(gt, pred, answer_type)` (đã có sẵn)
- Produces:
  - `NOT_ANSWERABLE = "Not answerable"`
  - `normalize_vi(text) -> str`
  - `is_not_answerable(text) -> bool`
  - `score_answer(gold, pred, answer_format) -> float`
  - `token_f1(pred, gold) -> float`
  - `paired_bootstrap_ci(a, b, n_resamples=1000, seed=0, alpha=0.05) -> tuple[float, float, float]`
  - `evaluate_items(items: list[dict], judge) -> list[dict]`. `judge` phải có `judge(question, gold, prediction, answer_format)` trả về object có `.extracted`, `.correct`, `.reason`. Mỗi record đầu ra có thêm các key `pred, judge_correct, judge_reason, em, f1, not_found, has_output`.

- [ ] **Step 1: Viết test thất bại**

`tests/test_vi_eval.py`:
```python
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
```

- [ ] **Step 2: Chạy test để xác nhận thất bại**

Run: `python -m pytest tests/test_vi_eval.py -v`
Expected: FAIL với lỗi `ModuleNotFoundError: No module named 'Eval.utils.vi_eval'`.

- [ ] **Step 3: Viết `Eval/utils/vi_eval.py`**

```python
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


def is_not_answerable(text: Any) -> bool:
    normalized = normalize_vi(text)
    return any(phrase in normalized for phrase in _NA_NORMALIZED)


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
    gold_na = answer_format == "None" or is_not_answerable(gold)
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
```

- [ ] **Step 4: Chạy test để xác nhận thành công**

Run: `python -m pytest tests/test_vi_eval.py -v`
Expected: 6 passed. Nếu `test_score_answer_by_format` fail ở dòng `Str`, hãy in `eval_score("tìm kiếm khách hàng tiềm năng", "tìm kiếm khách hàng tiềm năng", "Str")` để kiểm tra. Kết quả phải là 1.0; đó là hàm ANLS sẵn có, không sửa nó.

- [ ] **Step 5: Commit**

```bash
git add Eval/utils/vi_eval.py tests/test_vi_eval.py
git commit -m "Add Vietnamese answer scoring, token F1 and paired bootstrap

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 7: Client JSON (Gemini/Groq) và LLM-judge

> **Ghi chú (sau review):** code của `evaluate.py`/`vi_judge.py` bên dưới đã được sửa trong repo (glob `eval_{dataset_name}_gbc*`, `DEFAULT_DATASET_NAME`, cache key có model, ghi cache atomic). Repo là nguồn đúng; đoạn code trong plan chỉ là bản gốc.

**Files:**
- Create: `Eval/utils/openai_json.py`, `Eval/utils/vi_judge.py`, `Scripts/vi_eval/__init__.py`, `Scripts/vi_eval/evaluate.py`, `tests/test_vi_judge.py`

**Interfaces:**
- Consumes: `evaluate_items` (Task 6)
- Produces:
  - `GEMINI_BASE_URL`, `GROQ_BASE_URL`
  - `make_client(base_url: str, api_key_env: str)`
  - `parse_json_object(text: str) -> dict`
  - `chat_json(client, model, prompt, max_retries=5, sleep=time.sleep) -> dict`
  - `JudgeResult(extracted: str, correct: bool, reason: str)`
  - `VietnameseJudge(client, model, cache_path, chat=chat_json)` với method `.judge(question, gold, prediction, answer_format) -> JudgeResult`
  - `DEFAULT_JUDGE_MODEL = "llama-3.3-70b-versatile"`
  - `DEFAULT_DATASET_NAME = "sach_vi_qa"`
  - `collect_results(variant_dir: Path, dataset_name: str) -> list[dict]` (glob `*/eval_{dataset_name}_gbc*/final_results.json`; raise `FileNotFoundError` if nothing matches)
  - `evaluate_variant(variant_dir: Path, dataset_name: str, judge) -> Path` (ghi ra `<variant_dir>/eval_vi.json`)

- [ ] **Step 1: Viết test thất bại**

`tests/test_vi_judge.py`:
```python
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

    res_dir = tmp_path / "full" / "book-a" / "eval_sach_vi_qa_dataset_gbc"
    res_dir.mkdir(parents=True)
    (res_dir / "final_results.json").write_text(json.dumps([
        {"question": "q", "answer": "12", "answer_format": "Int", "question_type": "single",
         "doc_uuid": "book-a", "output": "12"},
    ]), encoding="utf-8")
    judge = SimpleNamespace(judge=lambda *a: JudgeResult(extracted="12", correct=True, reason=""))
    out = evaluate_variant(tmp_path / "full", "sach_vi_qa_dataset", judge)
    recs = json.loads(out.read_text(encoding="utf-8"))
    assert out.name == "eval_vi.json" and recs[0]["em"] == 1.0
```

- [ ] **Step 2: Chạy test để xác nhận thất bại**

Run: `python -m pytest tests/test_vi_judge.py -v`
Expected: FAIL với lỗi `ModuleNotFoundError: No module named 'Eval.utils.openai_json'`.

- [ ] **Step 3: Viết `Eval/utils/openai_json.py`**

```python
"""OpenAI-compatible JSON chat helper with rate-limit retry (Gemini, Groq)."""
import json
import os
import re
import time
from typing import Any, Callable, Dict, Optional

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"


def make_client(base_url: str, api_key_env: str):
    from openai import OpenAI

    api_key = os.environ.get(api_key_env)
    if not api_key:
        raise RuntimeError(f"Missing environment variable {api_key_env}")
    return OpenAI(api_key=api_key, base_url=base_url)


def _is_rate_limit(exc: Exception) -> bool:
    text = str(exc).lower()
    return any(m in text for m in ("429", "rate limit", "rate_limit", "resource_exhausted"))


def _retry_seconds(exc: Exception) -> Optional[float]:
    match = re.search(r"(?:retry|try again) in (\d+(?:\.\d+)?)s", str(exc), re.IGNORECASE)
    return float(match.group(1)) if match else None


def parse_json_object(text: str) -> Dict[str, Any]:
    text = (text or "").strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            raise ValueError(f"No JSON object in response: {text[:200]}")
        obj = json.loads(match.group(0))
    if not isinstance(obj, dict):
        raise ValueError(f"Expected a JSON object, got: {type(obj).__name__}")
    return obj


def chat_json(
    client,
    model: str,
    prompt: str,
    max_retries: int = 5,
    sleep: Callable[[float], None] = time.sleep,
) -> Dict[str, Any]:
    last_exc: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                response_format={"type": "json_object"},
            )
            return parse_json_object(response.choices[0].message.content)
        except Exception as exc:  # network, 429, malformed JSON
            last_exc = exc
            wait = (_retry_seconds(exc) or 30.0) if _is_rate_limit(exc) else float(2 ** attempt)
            sleep(min(wait, 120.0))
    raise RuntimeError(f"chat_json failed after {max_retries} attempts: {last_exc}")
```

- [ ] **Step 4: Viết `Eval/utils/vi_judge.py`**

```python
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
```

- [ ] **Step 5: Viết `Scripts/vi_eval/__init__.py` (rỗng) và `Scripts/vi_eval/evaluate.py`**

```python
"""Judge + score one ablation variant.

Usage (from repo root):
  GROQ_API_KEY=... python -m Scripts.vi_eval.evaluate --variant-dir outputs/vi_ablation/full
"""
import argparse
import json
from pathlib import Path
from typing import List

from Eval.utils.vi_eval import evaluate_items

DEFAULT_DATASET_STEM = "sach_vi_qa_dataset"


def collect_results(variant_dir: Path, dataset_stem: str) -> List[dict]:
    items: List[dict] = []
    for path in sorted(Path(variant_dir).glob(f"*/eval_{dataset_stem}_gbc/final_results.json")):
        items.extend(json.loads(path.read_text(encoding="utf-8")))
    return items


def evaluate_variant(variant_dir: Path, dataset_stem: str, judge) -> Path:
    records = evaluate_items(collect_results(variant_dir, dataset_stem), judge)
    out = Path(variant_dir) / "eval_vi.json"
    out.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def main():
    from Eval.utils.openai_json import GROQ_BASE_URL, make_client
    from Eval.utils.vi_judge import DEFAULT_JUDGE_MODEL, VietnameseJudge

    parser = argparse.ArgumentParser()
    parser.add_argument("--variant-dir", required=True)
    parser.add_argument("--dataset-stem", default=DEFAULT_DATASET_STEM)
    parser.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL)
    args = parser.parse_args()

    variant_dir = Path(args.variant_dir)
    judge = VietnameseJudge(
        client=make_client(GROQ_BASE_URL, "GROQ_API_KEY"),
        model=args.judge_model,
        cache_path=variant_dir.parent / "judge_cache.json",
    )
    print(evaluate_variant(variant_dir, args.dataset_stem, judge))


if __name__ == "__main__":
    main()
```

- [ ] **Step 6: Chạy test để xác nhận thành công**

Run: `python -m pytest tests/test_vi_judge.py -v`
Expected: 5 passed.

- [ ] **Step 7: Commit**

```bash
git add Eval/utils/openai_json.py Eval/utils/vi_judge.py Scripts/vi_eval/__init__.py Scripts/vi_eval/evaluate.py tests/test_vi_judge.py
git commit -m "Add Groq LLM-judge with cache and per-variant evaluation

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 8: QA Builder (thống kê sách, sinh draft, finalize)

**Files:**
- Create: `Scripts/vi_eval/qa_common.py`, `Scripts/vi_eval/book_stats.py`, `Scripts/vi_eval/generate_qa.py`, `Scripts/vi_eval/finalize_qa.py`, `tests/test_vi_qa.py`

**Interfaces:**
- Consumes: `chat_json`, `make_client`, `GEMINI_BASE_URL` (Task 7); `NodeType`, `DocumentTree` (code sẵn có)
- Produces:
  - `TARGET = {"single": 9, "multi": 5, "global": 4, "unanswerable": 2}`
  - `flatten_tree(tree) -> list[dict]`. Mỗi dict có các key `node_id, type, text, page, section_path, section_id, is_title, children`.
  - `sample_single(nodes, k, rng)`, `sample_multi(nodes, k, rng)`, `sample_global(nodes, k, rng)`
  - `tree_stats(nodes) -> dict`
  - `make_record(doc_uuid, doc_path, qtype, resp, nodes) -> Optional[dict]`
  - `generate_for_doc(tree, doc_uuid, doc_path, ask, rng) -> list[dict]`
  - `finalize(drafts: list[dict], repo_root: Path) -> tuple[list[dict], list[str]]` (raise `ValueError` nếu có câu đã `verified` nhưng không hợp lệ)

- [ ] **Step 1: Viết test thất bại**

`tests/test_vi_qa.py`:
```python
import random
from pathlib import Path
from types import SimpleNamespace

import pytest

from Core.Index.Tree import NodeType

LONG = "Nội dung dài về kỹ thuật bán hàng. " * 10


class _N:
    def __init__(self, idx, ntype, content="", page=0, parent=None, caption=None, table_body=None):
        self.index_id = idx
        self.type = ntype
        self.meta_info = SimpleNamespace(content=content, page_idx=page, caption=caption,
                                         table_body=table_body, footnote=None)
        self.children = []
        self.parent = parent
        self.summary = ""
        if parent is not None:
            parent.children.append(self)


class _Tree:
    def __init__(self, nodes):
        self.nodes = nodes
        self.root_node = nodes[0]

    def get_nodes(self, hasRoot=False):
        return self.nodes if hasRoot else self.nodes[1:]

    def get_path_from_root(self, node_id):
        node, path = self.nodes[node_id], []
        while node.parent is not None:
            path.append(node)
            node = node.parent
        return list(reversed(path))


def _book():
    root = _N(0, "root")
    c1 = _N(1, NodeType.TITLE, "Chương 1", 0, root)
    nodes = [root, c1]
    nodes.append(_N(2, NodeType.TEXT, LONG, 1, c1))
    nodes.append(_N(3, NodeType.TEXT, LONG, 2, c1))
    nodes.append(_N(4, NodeType.TABLE, "", 2, c1, caption="Bảng doanh số", table_body="<table>" + "x" * 80 + "</table>"))
    c2 = _N(5, NodeType.TITLE, "Chương 2", 4, root)
    nodes.append(c2)
    nodes.append(_N(6, NodeType.TEXT, LONG, 5, c2))
    nodes.append(_N(7, NodeType.TEXT, LONG, 6, c2))
    nodes.append(_N(8, NodeType.TEXT, "ngắn", 6, c2))
    return _Tree(nodes)


def test_flatten_tree():
    from Scripts.vi_eval.qa_common import flatten_tree

    nodes = {n["node_id"]: n for n in flatten_tree(_book())}
    assert nodes[2]["section_path"] == ["Chương 1"]
    assert nodes[2]["section_id"] == 1 and nodes[2]["page"] == 2
    assert nodes[4]["type"] == "table" and "Bảng doanh số" in nodes[4]["text"]
    assert nodes[1]["is_title"] and nodes[1]["children"] == [2, 3, 4]


def test_samplers():
    from Scripts.vi_eval.qa_common import flatten_tree, sample_global, sample_multi, sample_single

    nodes, rng = flatten_tree(_book()), random.Random(0)
    singles = sample_single(nodes, 10, rng)
    assert {n["node_id"] for n in singles} == {2, 3, 4, 6, 7}
    for a, b in sample_multi(nodes, 3, rng):
        assert a["section_id"] != b["section_id"]
    groups = sample_global(nodes, 5, rng)
    # Chương 2 chỉ có 2 nút lá đủ dài (node 8 quá ngắn) nên không đạt min_leaves=3.
    assert {g["section"]["node_id"] for g in groups} == {1}


def test_tree_stats():
    from Scripts.vi_eval.qa_common import flatten_tree, tree_stats

    stats = tree_stats(flatten_tree(_book()))
    assert stats == {"pages": 7, "sections": 2, "tables": 1, "images": 0,
                     "text_nodes": 5, "empty_text_ratio": 0.2}


def test_make_record():
    from Scripts.vi_eval.generate_qa import make_record
    from Scripts.vi_eval.qa_common import flatten_tree

    nodes = {n["node_id"]: n for n in flatten_tree(_book())}
    rec = make_record("book", "data/sach/book.pdf", "global",
                      {"question": "Chương 1 liệt kê gì?", "answer": ["A", "B"], "answer_format": "List"},
                      [nodes[2], nodes[4]])
    assert rec["answer"] == "['A', 'B']" and rec["evidence_pages"] == "[2, 3]"
    assert rec["evidence_sources"] == "['Pure-text', 'Table']" and rec["verified"] is False
    na = make_record("book", "p.pdf", "unanswerable", {"question": "Tác giả sinh năm nào?"}, [])
    assert na["answer"] == "Not answerable" and na["answer_format"] == "None" and na["evidence_pages"] == "[]"
    assert make_record("book", "p.pdf", "single", {"skip": True}, [nodes[2]]) is None
    assert make_record("book", "p.pdf", "single", {"question": "q", "answer": "x", "answer_format": "Bad"}, [nodes[2]]) is None


def test_generate_for_doc_survives_failures():
    from Scripts.vi_eval.generate_qa import generate_for_doc

    calls = {"n": 0}

    def ask(prompt):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("quota")
        return {"question": "Câu hỏi?", "answer": "12", "answer_format": "Int"}

    recs = generate_for_doc(_book(), "book", "data/sach/book.pdf", ask, random.Random(0))
    assert recs and all(r["doc_uuid"] == "book" for r in recs)
    assert {r["question_type"] for r in recs} == {"single", "multi", "global", "unanswerable"}


def _draft(qtype="single", **kw):
    base = {"question": "q?", "answer": "12", "answer_format": "Int", "question_type": qtype,
            "evidence_pages": "[3]", "evidence_sources": "['Pure-text']", "doc_uuid": "book",
            "doc_path": "/abs/repo/data/sach/book.pdf", "source_node_ids": [2],
            "verified": True, "reviewer_note": ""}
    base.update(kw)
    return base


def test_finalize_filters_and_relativizes():
    from Scripts.vi_eval.finalize_qa import finalize

    drafts = [_draft(), _draft(verified=False)]
    records, warnings = finalize(drafts, repo_root=Path("/abs/repo"))
    assert len(records) == 1
    assert records[0]["doc_path"] == "data/sach/book.pdf"
    assert "verified" not in records[0] and "reviewer_note" not in records[0]
    assert any("book" in w and "multi" in w for w in warnings)


def test_finalize_rejects_invalid_verified():
    from Scripts.vi_eval.finalize_qa import finalize

    with pytest.raises(ValueError, match="unanswerable"):
        finalize([_draft("unanswerable")], repo_root=Path("/abs/repo"))
```

- [ ] **Step 2: Chạy test để xác nhận thất bại**

Run: `python -m pytest tests/test_vi_qa.py -v`
Expected: FAIL với lỗi `ModuleNotFoundError: No module named 'Scripts.vi_eval.qa_common'`.

- [ ] **Step 3: Viết `Scripts/vi_eval/qa_common.py`**

```python
"""Pure helpers over a DocumentTree for QA generation and book statistics."""
import random
from collections import defaultdict
from typing import Dict, List, Tuple

from Core.Index.Tree import NodeType

TARGET = {"single": 9, "multi": 5, "global": 4, "unanswerable": 2}
SOURCE_BY_TYPE = {"text": "Pure-text", "table": "Table", "image": "Figure", "equation": "Pure-text"}
MIN_TEXT_CHARS = 200
MIN_OTHER_CHARS = 50
EMPTY_TEXT_CHARS = 20


def _type_name(node_type) -> str:
    return node_type.value if hasattr(node_type, "value") else str(node_type)


def node_text(node) -> str:
    mi = node.meta_info
    if node.type == NodeType.TABLE:
        parts = [mi.caption, mi.table_body, mi.footnote]
    elif node.type == NodeType.IMAGE:
        parts = [mi.caption, mi.footnote, getattr(node, "summary", "")]
    else:
        parts = [mi.content]
    return "\n".join(p for p in parts if p).strip()


def flatten_tree(tree) -> List[dict]:
    out = []
    for node in tree.get_nodes(hasRoot=False):
        path = [p for p in tree.get_path_from_root(node.index_id) if p.index_id != node.index_id]
        titles = [p for p in path if p.type == NodeType.TITLE]
        out.append({
            "node_id": node.index_id,
            "type": _type_name(node.type),
            "text": node_text(node),
            "page": (node.meta_info.page_idx or 0) + 1,
            "section_path": [t.meta_info.content.strip() for t in titles if t.meta_info.content],
            "section_id": titles[-1].index_id if titles else 0,
            "is_title": node.type == NodeType.TITLE,
            "children": [c.index_id for c in node.children],
        })
    return out


def leaf_candidates(nodes: List[dict]) -> List[dict]:
    result = []
    for n in nodes:
        if n["is_title"] or n["children"] or n["type"] not in SOURCE_BY_TYPE:
            continue
        min_chars = MIN_TEXT_CHARS if n["type"] == "text" else MIN_OTHER_CHARS
        if len(n["text"]) >= min_chars:
            result.append(n)
    return result


def sample_single(nodes: List[dict], k: int, rng: random.Random) -> List[dict]:
    candidates = leaf_candidates(nodes)
    return rng.sample(candidates, min(k, len(candidates)))


def sample_multi(nodes: List[dict], k: int, rng: random.Random) -> List[Tuple[dict, dict]]:
    candidates = leaf_candidates(nodes)
    pairs, seen, tries = [], set(), 0
    while len(pairs) < k and tries < 50 * max(k, 1) and len(candidates) >= 2:
        tries += 1
        a, b = rng.sample(candidates, 2)
        key = tuple(sorted((a["node_id"], b["node_id"])))
        if a["section_id"] != b["section_id"] and key not in seen:
            seen.add(key)
            pairs.append((a, b))
    return pairs


def section_groups(nodes: List[dict], min_leaves: int = 3) -> List[Dict]:
    sections = {n["node_id"]: n for n in nodes if n["is_title"]}
    leaves = defaultdict(list)
    for n in leaf_candidates(nodes):
        leaves[n["section_id"]].append(n)
    return [
        {"section": sections[sid], "leaves": group}
        for sid, group in sorted(leaves.items())
        if sid in sections and len(group) >= min_leaves
    ]


def sample_global(nodes: List[dict], k: int, rng: random.Random) -> List[Dict]:
    groups = section_groups(nodes)
    return rng.sample(groups, min(k, len(groups)))


def tree_stats(nodes: List[dict]) -> dict:
    text_nodes = [n for n in nodes if n["type"] == "text"]
    empty = [n for n in text_nodes if len(n["text"].strip()) < EMPTY_TEXT_CHARS]
    return {
        "pages": max((n["page"] for n in nodes), default=0),
        "sections": sum(1 for n in nodes if n["is_title"]),
        "tables": sum(1 for n in nodes if n["type"] == "table"),
        "images": sum(1 for n in nodes if n["type"] == "image"),
        "text_nodes": len(text_nodes),
        "empty_text_ratio": round(len(empty) / len(text_nodes), 3) if text_nodes else 0.0,
    }
```

- [ ] **Step 4: Viết `Scripts/vi_eval/generate_qa.py`**

```python
"""Generate draft Vietnamese QA (2x over-generation) for review.

Usage (from repo root):
  GEMINI_API_KEY=... python -m Scripts.vi_eval.generate_qa \
      --working-dir outputs/vi_ablation/full --dataset cfg/sach_dataset.json --docs <uuid1,uuid2>
"""
import argparse
import json
import logging
import random
from pathlib import Path
from typing import Callable, List, Optional

from Scripts.vi_eval.qa_common import (
    SOURCE_BY_TYPE,
    TARGET,
    flatten_tree,
    sample_global,
    sample_multi,
    sample_single,
)

log = logging.getLogger(__name__)

OVERGEN = 2
DEFAULT_GEN_MODEL = "gemini-2.5-flash"
VALID_FORMATS = {"Str", "Int", "Float", "List"}

COMMON_RULES = (
    "Yêu cầu chung:\n"
    "- Viết bằng tiếng Việt tự nhiên; câu hỏi phải đứng độc lập (không dùng 'đoạn văn trên', 'văn bản này').\n"
    "- Đáp án NGẮN: một số, một tên, một cụm từ ngắn, hoặc danh sách tối đa 5 mục.\n"
    '- answer_format là một trong "Str", "Int", "Float", "List". Với "List", answer là mảng JSON các chuỗi.\n'
    '- Nếu không thể đặt câu hỏi đạt yêu cầu, trả về {"skip": true}.\n'
    'Chỉ trả về một đối tượng JSON: {"question": "...", "answer": ..., "answer_format": "...", "skip": false}'
)


def _passage(node: dict, limit: int = 4000) -> str:
    path = " > ".join(node["section_path"]) or "(không có mục)"
    return f"[Mục: {path} | Trang {node['page']}]\n{node['text'][:limit]}"


def single_prompt(book: str, node: dict) -> str:
    return (
        f"Sách: {book}\n\n{_passage(node)}\n\n"
        "Hãy đặt MỘT câu hỏi chỉ trả lời được bằng nội dung đoạn trên.\n" + COMMON_RULES
    )


def multi_prompt(book: str, a: dict, b: dict) -> str:
    return (
        f"Sách: {book}\n\nĐOẠN 1:\n{_passage(a, 3000)}\n\nĐOẠN 2:\n{_passage(b, 3000)}\n\n"
        "Hãy đặt MỘT câu hỏi bắt buộc phải kết hợp thông tin từ CẢ HAI đoạn mới trả lời được "
        "(không trả lời được nếu chỉ đọc một đoạn).\n" + COMMON_RULES
    )


def global_prompt(book: str, group: dict) -> str:
    body = "\n\n".join(_passage(n, 1500) for n in group["leaves"])[:6000]
    title = group["section"]["text"]
    return (
        f"Sách: {book}\nMục: {title}\n\n{body}\n\n"
        f"Hãy đặt MỘT câu hỏi dạng ĐẾM (answer_format \"Int\") hoặc LIỆT KÊ (answer_format \"List\") "
        f"về toàn bộ mục '{title}'. Câu hỏi phải nêu rõ tên mục.\n" + COMMON_RULES
    )


def unanswerable_prompt(book: str, section_titles: List[str]) -> str:
    toc = "\n".join(f"- {t}" for t in section_titles[:40])
    return (
        f"Sách: {book}\nMục lục:\n{toc}\n\n"
        "Hãy đặt MỘT câu hỏi bằng tiếng Việt, nghe hợp lý với chủ đề của sách nhưng sách KHÔNG chứa "
        "thông tin để trả lời (ví dụ: chi tiết ngoài phạm vi các mục trên).\n"
        'Chỉ trả về JSON: {"question": "...", "skip": false}'
    )


def make_record(doc_uuid: str, doc_path: str, qtype: str, resp: dict, nodes: List[dict]) -> Optional[dict]:
    if resp.get("skip") or not str(resp.get("question", "")).strip():
        return None
    if qtype == "unanswerable":
        answer, fmt, pages, sources, ids = "Not answerable", "None", [], [], []
    else:
        fmt = resp.get("answer_format")
        answer = resp.get("answer")
        if fmt not in VALID_FORMATS or answer in (None, "", []):
            return None
        if fmt == "List":
            if not isinstance(answer, list):
                return None
            answer = str([str(a) for a in answer])
        else:
            answer = str(answer)
        pages = sorted({n["page"] for n in nodes})
        sources = sorted({SOURCE_BY_TYPE[n["type"]] for n in nodes})
        ids = [n["node_id"] for n in nodes]
    return {
        "question": str(resp["question"]).strip(),
        "answer": answer,
        "answer_format": fmt,
        "question_type": qtype,
        "evidence_pages": str(pages),
        "evidence_sources": str(sources),
        "doc_uuid": doc_uuid,
        "doc_path": doc_path,
        "source_node_ids": ids,
        "verified": False,
        "reviewer_note": "",
    }


def generate_for_doc(tree, doc_uuid: str, doc_path: str, ask: Callable[[str], dict], rng: random.Random) -> List[dict]:
    nodes = flatten_tree(tree)
    book = doc_uuid
    jobs = []
    for node in sample_single(nodes, TARGET["single"] * OVERGEN, rng):
        jobs.append(("single", single_prompt(book, node), [node]))
    for a, b in sample_multi(nodes, TARGET["multi"] * OVERGEN, rng):
        jobs.append(("multi", multi_prompt(book, a, b), [a, b]))
    for group in sample_global(nodes, TARGET["global"] * OVERGEN, rng):
        jobs.append(("global", global_prompt(book, group), group["leaves"]))
    titles = [n["text"] for n in nodes if n["is_title"] and n["text"]]
    for _ in range(TARGET["unanswerable"] * OVERGEN):
        jobs.append(("unanswerable", unanswerable_prompt(book, titles), []))

    records = []
    for qtype, prompt, used_nodes in jobs:
        try:
            resp = ask(prompt)
        except Exception as exc:
            log.warning(f"[{doc_uuid}] {qtype} generation failed: {exc}")
            continue
        record = make_record(doc_uuid, doc_path, qtype, resp, used_nodes)
        if record is not None:
            records.append(record)
    return records


def main():
    from Core.Index.Tree import DocumentTree
    from Eval.utils.openai_json import GEMINI_BASE_URL, chat_json, make_client

    parser = argparse.ArgumentParser()
    parser.add_argument("--working-dir", default="outputs/vi_ablation/full")
    parser.add_argument("--dataset", default="cfg/sach_dataset.json")
    parser.add_argument("--docs", required=True, help="Comma-separated doc_uuid list")
    parser.add_argument("--out", default="outputs/vi_qa/drafts")
    parser.add_argument("--model", default=DEFAULT_GEN_MODEL)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--force", action="store_true", help="Overwrite existing drafts (loses review edits!)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    doc_paths = {d["doc_uuid"]: d["doc_path"] for d in json.loads(Path(args.dataset).read_text(encoding="utf-8"))}
    client = make_client(GEMINI_BASE_URL, "GEMINI_API_KEY")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    for doc_uuid in [d.strip() for d in args.docs.split(",") if d.strip()]:
        out_file = out_dir / f"{doc_uuid}.json"
        if out_file.exists() and not args.force:
            print(f"SKIP {doc_uuid}: {out_file} exists (use --force to overwrite)")
            continue
        tree = DocumentTree.load_from_file(str(Path(args.working_dir) / doc_uuid / "tree.pkl"))
        records = generate_for_doc(
            tree, doc_uuid, doc_paths[doc_uuid],
            ask=lambda prompt: chat_json(client, args.model, prompt),
            rng=random.Random(args.seed),
        )
        out_file.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{doc_uuid}: {len(records)} drafts -> {out_file}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 5: Viết `Scripts/vi_eval/book_stats.py`**

```python
"""Print per-book statistics from built trees to choose the 5 evaluation books.

Usage: python -m Scripts.vi_eval.book_stats --working-dir outputs/vi_ablation/full
"""
import argparse
from pathlib import Path

from Scripts.vi_eval.qa_common import flatten_tree, tree_stats

COLUMNS = ["pages", "sections", "tables", "images", "text_nodes", "empty_text_ratio"]


def main():
    from Core.Index.Tree import DocumentTree

    parser = argparse.ArgumentParser()
    parser.add_argument("--working-dir", default="outputs/vi_ablation/full")
    args = parser.parse_args()

    print("| doc_uuid | " + " | ".join(COLUMNS) + " |")
    print("|---" * (len(COLUMNS) + 1) + "|")
    for tree_path in sorted(Path(args.working_dir).glob("*/tree.pkl")):
        stats = tree_stats(flatten_tree(DocumentTree.load_from_file(str(tree_path))))
        print(f"| {tree_path.parent.name} | " + " | ".join(str(stats[c]) for c in COLUMNS) + " |")


if __name__ == "__main__":
    main()
```

- [ ] **Step 6: Viết `Scripts/vi_eval/finalize_qa.py`**

```python
"""Validate reviewed drafts and export the evaluation dataset.

Usage: python -m Scripts.vi_eval.finalize_qa --drafts outputs/vi_qa/drafts
"""
import argparse
import ast
import json
import os
from collections import Counter
from pathlib import Path
from typing import List, Tuple

import yaml

from Scripts.vi_eval.qa_common import TARGET

FORMATS = {"Str", "Int", "Float", "List", "None"}
SOURCES = {"Pure-text", "Table", "Figure", "Layout"}
REVIEW_FIELDS = ("verified", "reviewer_note")


def _validate(rec: dict) -> List[str]:
    errors = []
    for key in ("question", "answer", "doc_uuid", "doc_path"):
        if not str(rec.get(key, "")).strip():
            errors.append(f"missing {key}")
    if rec.get("answer_format") not in FORMATS:
        errors.append(f"bad answer_format {rec.get('answer_format')!r}")
    if rec.get("question_type") not in TARGET:
        errors.append(f"bad question_type {rec.get('question_type')!r}")
    is_na = rec.get("question_type") == "unanswerable"
    if is_na != (rec.get("answer") == "Not answerable" and rec.get("answer_format") == "None"):
        errors.append("unanswerable must have answer 'Not answerable' and format 'None'")
    try:
        pages = ast.literal_eval(rec.get("evidence_pages", ""))
        sources = ast.literal_eval(rec.get("evidence_sources", ""))
        if not isinstance(pages, list) or not all(isinstance(p, int) and p >= 1 for p in pages):
            errors.append("evidence_pages must be a list of 1-based ints")
        if not isinstance(sources, list) or not set(sources) <= SOURCES:
            errors.append("evidence_sources has unknown values")
        if not is_na and not pages:
            errors.append("answerable question needs evidence_pages")
    except (ValueError, SyntaxError):
        errors.append("evidence_pages/evidence_sources not parseable")
    return errors


def finalize(drafts: List[dict], repo_root: Path) -> Tuple[List[dict], List[str]]:
    records, problems = [], []
    for i, rec in enumerate(d for d in drafts if d.get("verified") is True):
        errors = _validate(rec)
        if errors:
            problems.append(f"#{i} [{rec.get('doc_uuid')}] {rec.get('question', '')[:60]!r}: {'; '.join(errors)}")
            continue
        clean = {k: v for k, v in rec.items() if k not in REVIEW_FIELDS}
        if os.path.isabs(clean["doc_path"]):
            clean["doc_path"] = os.path.relpath(clean["doc_path"], repo_root)
        records.append(clean)
    if problems:
        raise ValueError("Invalid verified records:\n" + "\n".join(problems))

    warnings = []
    counts = Counter((r["doc_uuid"], r["question_type"]) for r in records)
    for doc in sorted({r["doc_uuid"] for r in records}):
        for qtype, target in TARGET.items():
            got = counts.get((doc, qtype), 0)
            if abs(got - target) > 1:
                warnings.append(f"{doc}: {qtype} has {got}, target {target}")
    return records, warnings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--drafts", default="outputs/vi_qa/drafts")
    parser.add_argument("--out-json", default="cfg/sach_vi_qa_dataset.json")
    parser.add_argument("--out-yaml", default="cfg/sach_vi_qa.yaml")
    args = parser.parse_args()

    drafts = []
    for path in sorted(Path(args.drafts).glob("*.json")):
        drafts.extend(json.loads(path.read_text(encoding="utf-8")))
    records, warnings = finalize(drafts, repo_root=Path.cwd())
    for w in warnings:
        print(f"WARNING: {w}")

    Path(args.out_json).write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    Path(args.out_yaml).write_text(yaml.safe_dump({
        "dataset_path": args.out_json,
        "working_dir": "outputs/vi_ablation/full",
        "dataset_name": "sach_vi_qa",
    }, allow_unicode=True), encoding="utf-8")
    print(f"{len(records)} records -> {args.out_json}, {args.out_yaml}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 7: Chạy test để xác nhận thành công**

Run: `python -m pytest tests/test_vi_qa.py -v`
Expected: 7 passed.

- [ ] **Step 8: Commit**

```bash
git add Scripts/vi_eval/qa_common.py Scripts/vi_eval/book_stats.py Scripts/vi_eval/generate_qa.py Scripts/vi_eval/finalize_qa.py tests/test_vi_qa.py
git commit -m "Add Vietnamese QA builder: book stats, draft generation, finalize

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 9: Ablation Runner

**Files:**
- Create: `Scripts/vi_eval/run_ablation.py`, `tests/test_run_ablation.py`

**Interfaces:**
- Consumes: `PolyBookConfig` (Task 1); `evaluate_variant` (Task 7); `VietnameseJudge`, `make_client`, `GROQ_BASE_URL`, `DEFAULT_JUDGE_MODEL` (Task 7)
- Produces:
  - `VARIANT_FLAGS: dict[str, PolyBookConfig]`
  - `BuildStep(variant, parent, rebuild: tuple, index_stage)`
  - `BUILD_ORDER: list[BuildStep]`
  - `artifact_patterns(group, vdb_dir_name) -> list[str]`
  - `clean_artifacts(doc_dir, groups, vdb_dir_name) -> list[str]`
  - `index_complete(doc_dir, vdb_dir_name) -> bool`
  - `seed_from_parent(parent_doc, child_doc, groups, vdb_dir_name) -> str` (trả về `"seeded"` hoặc `"exists"`)
  - `variant_system_config(base: dict, flags) -> dict`
  - `filter_dataset(items, docs, max_q) -> list`
  - `main_cmd(cfg_path, ds_path, *tail) -> list[str]`
  - `index_args(stage) -> list[str]`
  - `Runner(base_cfg_path, dataset_path, out_root, variants, docs, max_q, dry_run, judge_factory=None, executor=subprocess.run)` với các method `.prepare()` và `.run(stages: list[str])`
  - File trạng thái `<out>/run_status.json` và `<out>/configs/active_dataset.txt` (tên file dataset đang dùng). Task 10 đọc cả hai file này.

- [ ] **Step 1: Viết test thất bại**

`tests/test_run_ablation.py`:
```python
import json
from pathlib import Path
from types import SimpleNamespace

import yaml

from Scripts.vi_eval.run_ablation import (
    BUILD_ORDER,
    VARIANT_FLAGS,
    Runner,
    clean_artifacts,
    filter_dataset,
    index_args,
    index_complete,
    seed_from_parent,
    variant_system_config,
)


def test_build_order_parents_first_and_flags_cover_all():
    seen = set()
    for step in BUILD_ORDER:
        assert step.parent is None or step.parent in seen
        seen.add(step.variant)
    assert seen == set(VARIANT_FLAGS)
    assert VARIANT_FLAGS["baseline"].model_dump() == {
        "c1_enrich_context": False, "c2_language_sync": False, "c3_robust_retrieval": False}


def _make_doc(root: Path) -> Path:
    doc = root / "book"
    (doc / "text").mkdir(parents=True)
    (doc / "text" / "book_merged_content.json").write_text("{}")
    for name in ["tree.pkl", "tree.json", "graph_data.json", "indexing_stats.json",
                 "run_config.yaml", "vdb_processing_status.json"]:
        (doc / name).write_text("x")
    for name in ["kg_extractor_res", "kg_vdb", "Tree_vdb", "eval_sach_vi_qa_gbc_standard", "logs"]:
        (doc / name).mkdir()
    return doc


def test_clean_artifacts_keeps_mineru_and_tree(tmp_path):
    doc = _make_doc(tmp_path)
    clean_artifacts(doc, ("graph", "vdb"), "Tree_vdb")
    assert sorted(p.name for p in doc.iterdir()) == ["text", "tree.json", "tree.pkl"]


def test_clean_artifacts_tree_group(tmp_path):
    doc = _make_doc(tmp_path)
    clean_artifacts(doc, ("tree", "graph", "vdb"), "Tree_vdb")
    assert sorted(p.name for p in doc.iterdir()) == ["text"]


def test_seed_from_parent_and_index_complete(tmp_path):
    parent = _make_doc(tmp_path / "full")
    assert index_complete(parent, "Tree_vdb")
    child = tmp_path / "no_c1" / "book"
    child.parent.mkdir()
    assert seed_from_parent(parent, child, ("vdb",), "Tree_vdb") == "seeded"
    assert (child / "graph_data.json").exists() and not (child / "Tree_vdb").exists()
    assert not index_complete(child, "Tree_vdb")
    assert seed_from_parent(parent, child, ("vdb",), "Tree_vdb") == "exists"
    assert (parent / "Tree_vdb").exists()


def test_variant_system_config_does_not_mutate_base():
    base = {"rag": {"strategy": "gbc", "enrich_context": True}, "llm": {"model_name": "x"}}
    out = variant_system_config(base, VARIANT_FLAGS["no_c2"])
    assert out["polybook"] == {"c1_enrich_context": True, "c2_language_sync": False, "c3_robust_retrieval": True}
    assert "enrich_context" not in out["rag"]
    assert base["rag"]["enrich_context"] is True


def test_filter_dataset():
    items = [{"doc_uuid": d, "q": i} for d in ("a", "b") for i in range(4)]
    assert len(filter_dataset(items, None, None)) == 8
    assert [x["q"] for x in filter_dataset(items, ["b"], 2)] == [0, 1]


def test_index_args():
    assert index_args("all") == ["index", "--stage", "all"]
    assert index_args("vdb") == ["index", "--stage", "vdb", "--no-resume"]


def test_runner_dry_run(tmp_path):
    cfg = tmp_path / "gbc.yaml"
    cfg.write_text(yaml.safe_dump({"vdb": {"vdb_dir_name": "Tree_vdb"}, "rag": {"strategy": "gbc"}}))
    ds = tmp_path / "sach_vi_qa_dataset.json"
    ds.write_text(json.dumps([{"doc_uuid": "book", "doc_path": "data/sach/book.pdf", "question": "q"}]))
    executed = []
    runner = Runner(cfg, ds, tmp_path / "out", variants=list(VARIANT_FLAGS), docs=None, max_q=None,
                    dry_run=True, executor=lambda cmd: executed.append(cmd))
    runner.prepare()
    runner.run(["index", "rag"])
    assert executed == []
    log = "\n".join(runner.lines)
    assert "--num 1 --nsplit 1" in log
    assert "index --stage vdb --no-resume" in log
    assert "seed no_c1/book from full" in log
    assert "seed baseline/book from no_c2" in log
    written = yaml.safe_load((tmp_path / "out" / "configs" / "baseline.yaml").read_text())
    assert written["polybook"]["c2_language_sync"] is False
    ds_yaml = yaml.safe_load((tmp_path / "out" / "configs" / "baseline_dataset.yaml").read_text())
    assert ds_yaml["working_dir"].endswith("baseline")
    assert Path(ds_yaml["dataset_path"]).name == "sach_vi_qa_dataset.json"
    status = json.loads((tmp_path / "out" / "run_status.json").read_text())
    assert status["full"]["index"]["status"] == "dry-run"
    assert (tmp_path / "out" / "configs" / "active_dataset.txt").read_text() == "sach_vi_qa_dataset.json"
```

- [ ] **Step 2: Chạy test để xác nhận thất bại**

Run: `python -m pytest tests/test_run_ablation.py -v`
Expected: FAIL với lỗi `ModuleNotFoundError: No module named 'Scripts.vi_eval.run_ablation'`.

- [ ] **Step 3: Viết `Scripts/vi_eval/run_ablation.py`**

```python
"""Run the 5 PolyBookRAG ablation variants with index reuse (spec §5).

Run from repo root:
  python -m Scripts.vi_eval.run_ablation -c config/gbc.yaml --dataset cfg/sach_vi_qa_dataset.json
  python -m Scripts.vi_eval.run_ablation ... --dry-run
  # build trees only (book selection step):
  python -m Scripts.vi_eval.run_ablation -c config/gbc.yaml --dataset cfg/sach_dataset.json --variants full --stages tree
"""
import argparse
import copy
import fnmatch
import json
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

import yaml

from Core.configs.polybook_config import PolyBookConfig
from Scripts.vi_eval.evaluate import DEFAULT_DATASET_NAME

VARIANT_FLAGS: Dict[str, PolyBookConfig] = {
    "full": PolyBookConfig(),
    "no_c1": PolyBookConfig(c1_enrich_context=False),
    "no_c2": PolyBookConfig(c2_language_sync=False),
    "no_c3": PolyBookConfig(c3_robust_retrieval=False),
    "baseline": PolyBookConfig(
        c1_enrich_context=False, c2_language_sync=False, c3_robust_retrieval=False
    ),
}


@dataclass(frozen=True)
class BuildStep:
    variant: str
    parent: Optional[str]
    rebuild: tuple  # artifact groups deleted after copying from parent
    index_stage: str


BUILD_ORDER: List[BuildStep] = [
    BuildStep("full", None, (), "all"),
    BuildStep("no_c1", "full", ("vdb",), "vdb"),
    BuildStep("no_c3", "full", ("graph", "vdb"), "all"),
    BuildStep("no_c2", "full", ("tree", "graph", "vdb"), "all"),
    BuildStep("baseline", "no_c2", ("graph", "vdb"), "all"),
]

# Always removed from a copied doc dir: parent's RAG results, stats, logs, config snapshot.
ALWAYS_CLEAN = ("eval_*", "indexing_stats.json", "logs", "run_config.yaml")
DATASET_NAME = DEFAULT_DATASET_NAME  # dataset_name in the generated dataset YAML; names the eval_<name>_gbc_<variant> dirs
ACTIVE_DATASET_FILE = "active_dataset.txt"


def artifact_patterns(group: str, vdb_dir_name: str) -> List[str]:
    if group == "tree":
        return ["tree.pkl", "tree.json"]
    if group == "graph":
        return ["graph_data*.json", "kg_extractor_res", "kg_vdb", "kg_vdb_*"]
    if group == "vdb":
        return [Path(vdb_dir_name).name, "vdb_processing_status.json",
                "mm_embeddings.npy", "mm_node_metadata.json"]
    raise ValueError(f"unknown artifact group {group!r}")


def clean_artifacts(doc_dir: Path, groups, vdb_dir_name: str) -> List[str]:
    patterns = list(ALWAYS_CLEAN)
    for group in groups:
        patterns += artifact_patterns(group, vdb_dir_name)
    removed = []
    for child in sorted(Path(doc_dir).iterdir()):
        if any(fnmatch.fnmatch(child.name, p) for p in patterns):
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
            removed.append(child.name)
    return removed


def index_complete(doc_dir: Path, vdb_dir_name: str) -> bool:
    doc_dir = Path(doc_dir)
    return (
        (doc_dir / "tree.pkl").exists()
        and any(doc_dir.glob("graph_data*.json"))
        and (doc_dir / Path(vdb_dir_name).name).exists()
    )


def seed_from_parent(parent_doc: Path, child_doc: Path, groups, vdb_dir_name: str) -> str:
    """Copy the parent's doc dir once, then delete artifacts the child must rebuild."""
    child_doc = Path(child_doc)
    if child_doc.exists():
        return "exists"
    tmp = child_doc.with_name(child_doc.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    shutil.copytree(parent_doc, tmp)
    clean_artifacts(tmp, groups, vdb_dir_name)
    tmp.rename(child_doc)
    return "seeded"


def variant_system_config(base: dict, flags: PolyBookConfig) -> dict:
    cfg = copy.deepcopy(base)
    cfg["polybook"] = flags.model_dump()
    if isinstance(cfg.get("rag"), dict):
        cfg["rag"].pop("enrich_context", None)
    return cfg


def filter_dataset(items: list, docs: Optional[List[str]], max_q: Optional[int]) -> list:
    out, per_doc = [], {}
    for item in items:
        doc = item["doc_uuid"]
        if docs and doc not in docs:
            continue
        if max_q is not None and per_doc.get(doc, 0) >= max_q:
            continue
        per_doc[doc] = per_doc.get(doc, 0) + 1
        out.append(item)
    return out


def main_cmd(cfg_path, ds_path, *tail) -> List[str]:
    # --num 1 --nsplit 1 is mandatory: main.py defaults to split 2/2 (second half only).
    return [sys.executable, "main.py", "-c", str(cfg_path), "-d", str(ds_path),
            "--num", "1", "--nsplit", "1", *tail]


def index_args(stage: str) -> List[str]:
    # vdb stage must not resume: main.py treats an existing kg_vdb as "vdb done".
    return ["index", "--stage", stage] + (["--no-resume"] if stage == "vdb" else [])


class Runner:
    def __init__(self, base_cfg_path, dataset_path, out_root, variants: List[str],
                 docs: Optional[List[str]], max_q: Optional[int], dry_run: bool,
                 judge_factory: Optional[Callable] = None, executor: Callable = subprocess.run):
        self.base_cfg_path = Path(base_cfg_path)
        self.dataset_path = Path(dataset_path)
        self.out = Path(out_root)
        self.variants = variants
        self.docs_filter = docs
        self.max_q = max_q
        self.dry_run = dry_run
        self.judge_factory = judge_factory
        self.executor = executor
        self.lines: List[str] = []
        self.status_path = self.out / "run_status.json"
        self.status: Dict[str, Dict[str, dict]] = {}

    # ---- bookkeeping ----
    def log(self, msg: str) -> None:
        self.lines.append(msg)
        print(msg, flush=True)

    def record(self, variant: str, step: str, status: str, detail: str = "", seconds: float = 0.0) -> None:
        self.status.setdefault(variant, {})[step] = {
            "status": status, "detail": detail, "seconds": round(seconds, 1),
            "at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        self.status_path.parent.mkdir(parents=True, exist_ok=True)
        self.status_path.write_text(json.dumps(self.status, ensure_ascii=False, indent=2), encoding="utf-8")

    def cfg_path(self, variant: str) -> Path:
        return self.out / "configs" / f"{variant}.yaml"

    def ds_yaml_path(self, variant: str) -> Path:
        return self.out / "configs" / f"{variant}_dataset.yaml"

    # ---- setup ----
    def prepare(self) -> None:
        if self.status_path.exists():
            self.status = json.loads(self.status_path.read_text(encoding="utf-8"))
        base = yaml.safe_load(self.base_cfg_path.read_text(encoding="utf-8")) or {}
        self.vdb_dir_name = (base.get("vdb") or {}).get("vdb_dir_name", "./chroma_db")
        items = json.loads(self.dataset_path.read_text(encoding="utf-8"))
        items = filter_dataset(items, self.docs_filter, self.max_q)
        self.docs = sorted({i["doc_uuid"] for i in items})
        self.dataset_name = DATASET_NAME

        configs = self.out / "configs"
        configs.mkdir(parents=True, exist_ok=True)
        self.filtered_dataset = configs / self.dataset_path.name
        self.filtered_dataset.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
        # report.py reads this to know which dataset the eval_* dirs belong to.
        (configs / ACTIVE_DATASET_FILE).write_text(self.dataset_path.name, encoding="utf-8")
        for variant in self.variants:
            self.cfg_path(variant).write_text(
                yaml.safe_dump(variant_system_config(base, VARIANT_FLAGS[variant]), allow_unicode=True),
                encoding="utf-8")
            self.ds_yaml_path(variant).write_text(yaml.safe_dump({
                "dataset_path": str(self.filtered_dataset),
                "working_dir": str(self.out / variant),
                "dataset_name": DATASET_NAME,
            }, allow_unicode=True), encoding="utf-8")
        self.log(f"Prepared {len(self.variants)} variants, {len(self.docs)} docs, {len(items)} questions in {self.out}")

    # ---- execution ----
    def execute(self, variant: str, step: str, cmd: List[str]) -> bool:
        self.log(f"[{variant}:{step}] " + " ".join(cmd))
        if self.dry_run:
            self.record(variant, step, "dry-run")
            return True
        start = time.time()
        proc = self.executor(cmd)
        ok = getattr(proc, "returncode", 1) == 0
        self.record(variant, step, "ok" if ok else "failed",
                    f"returncode={getattr(proc, 'returncode', None)}", time.time() - start)
        return ok

    def seed(self, step: BuildStep) -> None:
        for doc in self.docs:
            parent_doc = self.out / step.parent / doc
            child_doc = self.out / step.variant / doc
            if child_doc.exists():
                continue
            if not self.dry_run and not index_complete(parent_doc, self.vdb_dir_name):
                self.log(f"skip seed {step.variant}/{doc}: parent {step.parent} index incomplete")
                self.record(step.variant, f"seed:{doc}", "skipped", "parent index incomplete")
                continue
            self.log(f"seed {step.variant}/{doc} from {step.parent} (rebuild {', '.join(step.rebuild)})")
            if not self.dry_run:
                (self.out / step.variant).mkdir(parents=True, exist_ok=True)
                seed_from_parent(parent_doc, child_doc, step.rebuild, self.vdb_dir_name)

    def run(self, stages: List[str]) -> None:
        for step in BUILD_ORDER:
            if step.variant not in self.variants:
                continue
            variant = step.variant
            cfg, ds = self.cfg_path(variant), self.ds_yaml_path(variant)
            if "tree" in stages:
                self.execute(variant, "tree", main_cmd(cfg, ds, *index_args("tree")))
            if "index" in stages:
                if step.parent:
                    self.seed(step)
                self.execute(variant, "index", main_cmd(cfg, ds, *index_args(step.index_stage)))
            if "rag" in stages:
                self.execute(variant, "rag", main_cmd(cfg, ds, "rag", "--query_workers", "1"))
            if "eval" in stages:
                self.evaluate(variant)

    def evaluate(self, variant: str) -> None:
        self.log(f"[{variant}:eval] judge + score -> {self.out / variant / 'eval_vi.json'}")
        if self.dry_run:
            self.record(variant, "eval", "dry-run")
            return
        from Scripts.vi_eval.evaluate import evaluate_variant

        start = time.time()
        try:
            judge = self.judge_factory(self.out / "judge_cache.json")
            evaluate_variant(self.out / variant, self.dataset_name, judge)
            self.record(variant, "eval", "ok", seconds=time.time() - start)
        except Exception as exc:
            self.log(f"[{variant}:eval] FAILED: {exc}")
            self.record(variant, "eval", "failed", str(exc), time.time() - start)


def _groq_judge_factory(model: str) -> Callable:
    def factory(cache_path):
        from Eval.utils.openai_json import GROQ_BASE_URL, make_client
        from Eval.utils.vi_judge import VietnameseJudge

        return VietnameseJudge(make_client(GROQ_BASE_URL, "GROQ_API_KEY"), model, cache_path)
    return factory


def parse_args(argv=None):
    from Eval.utils.vi_judge import DEFAULT_JUDGE_MODEL

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-c", "--config", default="config/gbc.yaml")
    p.add_argument("--dataset", default="cfg/sach_vi_qa_dataset.json")
    p.add_argument("--out", default="outputs/vi_ablation")
    p.add_argument("--variants", default="all", help="all or comma list of " + ",".join(VARIANT_FLAGS))
    p.add_argument("--docs", default="all", help="all or comma list of doc_uuid")
    p.add_argument("--max-questions-per-doc", type=int, default=None)
    p.add_argument("--stages", default="index,rag,eval", help="comma list of tree,index,rag,eval")
    p.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL)
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    if not Path("main.py").exists():
        sys.exit("Run this from the repository root (main.py not found in the current directory).")
    args = parse_args(argv)
    variants = list(VARIANT_FLAGS) if args.variants == "all" else args.variants.split(",")
    unknown = set(variants) - set(VARIANT_FLAGS)
    if unknown:
        sys.exit(f"Unknown variants: {sorted(unknown)}")
    docs = None if args.docs == "all" else args.docs.split(",")
    runner = Runner(args.config, args.dataset, args.out, variants, docs,
                    args.max_questions_per_doc, args.dry_run,
                    judge_factory=_groq_judge_factory(args.judge_model))
    runner.prepare()
    runner.run(args.stages.split(","))


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Chạy test để xác nhận thành công**

Run: `python -m pytest tests/test_run_ablation.py -v`
Expected: 8 passed.

- [ ] **Step 5: Kiểm tra dry-run trên config thật**

Run: `python -m Scripts.vi_eval.run_ablation -c config/gbc.yaml --dataset cfg/sach_dataset.json --out outputs/vi_dryrun --docs 12-tuyet-ky-ban-hang-brian-tracy --dry-run`
Expected:
- in ra 5 lệnh `index`, 5 lệnh `rag` và 5 dòng `eval`;
- có các dòng `seed no_c1/... from full`, `seed no_c3/... from full`, `seed no_c2/... from full`, `seed baseline/... from no_c2`;
- mọi lệnh đều có `--num 1 --nsplit 1`.

Sau đó xoá thư mục thử: `rm -rf outputs/vi_dryrun`

- [ ] **Step 6: Commit**

```bash
git add Scripts/vi_eval/run_ablation.py tests/test_run_ablation.py
git commit -m "Add ablation runner with index reuse across variants

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 10: Report

**Files:**
- Create: `Scripts/vi_eval/report.py`, `tests/test_vi_report.py`

**Interfaces:**
- Consumes: `paired_bootstrap_ci` (Task 6); các file `<out>/<variant>/eval_vi.json` (Task 7), `<out>/configs/<stem>.json` và `<out>/run_status.json` (Task 9); các file sẵn có `<doc>/indexing_stats.json`, `<doc>/eval_<dataset_name>_gbc_<variant>/token_cost.json`, `<doc>/logs/*.log`
- Produces:
  - `QTYPES`
  - `accuracy_rows(evals: dict[str, list[dict]]) -> list[dict]`
  - `bootstrap_rows(evals, ref="full") -> list[dict]`
  - `not_found_rate(recs) -> float`
  - `completion_row(recs, n_expected) -> dict`
  - `c4_log_counts(variant_dir) -> dict`
  - `cost_row(variant_dir, dataset_name) -> dict`
  - `md_table(headers, rows) -> str`
  - `build_report(out_root) -> tuple[str, list[dict]]` (markdown, các dòng CSV)

- [ ] **Step 1: Viết test thất bại**

`tests/test_vi_report.py`:
```python
import json
import math
from pathlib import Path

from Scripts.vi_eval.report import (
    accuracy_rows,
    bootstrap_rows,
    build_report,
    c4_log_counts,
    completion_row,
    cost_row,
    md_table,
    not_found_rate,
)


def _rec(qtype, em, f1, judge, not_found=False, q="q", doc="book", has_output=True):
    return {"question": q, "doc_uuid": doc, "question_type": qtype, "em": em, "f1": f1,
            "judge_correct": judge, "not_found": not_found, "has_output": has_output}


EVALS = {
    "full": [_rec("single", 1.0, 1.0, True, q="a"), _rec("multi", 0.0, 0.5, True, q="b"),
             _rec("unanswerable", 1.0, 1.0, True, q="c")],
    "baseline": [_rec("single", 0.0, 0.0, False, True, q="a"), _rec("multi", 0.0, 0.5, False, q="b"),
                 _rec("unanswerable", 1.0, 1.0, True, q="c")],
}


def test_accuracy_rows():
    rows = {r["variant"]: r for r in accuracy_rows(EVALS)}
    assert rows["full"]["judge_all"] == 100.0
    assert rows["baseline"]["judge_all"] == 33.3
    assert rows["full"]["f1_multi"] == 50.0
    assert math.isnan(rows["full"]["em_global"])


def test_bootstrap_rows_skip_reference():
    rows = bootstrap_rows(EVALS, ref="full")
    assert [r["variant"] for r in rows] == ["baseline"]
    assert rows[0]["delta"] == 66.7 and rows[0]["n"] == 3
    assert rows[0]["lo"] <= rows[0]["delta"] <= rows[0]["hi"]


def test_not_found_and_completion():
    assert not_found_rate(EVALS["baseline"]) == 50.0
    assert completion_row(EVALS["full"] + [_rec("single", 0, 0, False, has_output=False)], 5) == {
        "answered": 3, "expected": 5, "rate": 60.0}


def test_c4_log_counts(tmp_path):
    logs = tmp_path / "book" / "logs"
    logs.mkdir(parents=True)
    (logs / "run_1.log").write_text(
        "[x] - Core.provider.llm - WARNING - Rate limited (429). Waiting 30s then retrying (1/5).\n"
        "[x] - Core.provider.llm - WARNING - Primary LLM unavailable/rate-limited. Falling back to Ollama for completion.\n"
        "[x] - Core.pipelines.pdf_refiner - WARNING - LLM merge failed, skipping candidate pair.\n"
        "[x] - main - INFO - nothing to see\n", encoding="utf-8")
    assert c4_log_counts(tmp_path) == {"rate_limit_retries": 1, "ollama_fallbacks": 1, "skipped_steps": 1}


def test_cost_row(tmp_path):
    doc = tmp_path / "book"
    (doc / "eval_ds_gbc_standard").mkdir(parents=True)
    (doc / "eval_ds_gbc_standard" / "token_cost.json").write_text(json.dumps(
        {"rag_cost": {"total_tokens": 1000}, "time": 20.0}))
    (doc / "indexing_stats.json").write_text(json.dumps(
        {"build_tree_time": 100.0, "build_kg_time": 50.0,
         "token_stage_history": {"tree": {"total_tokens": 300}, "kg": {"total_tokens": 700}}}))
    assert cost_row(tmp_path, "ds") == {"index_time_s": 150.0, "index_tokens": 1000,
                                        "rag_time_s": 20.0, "rag_tokens": 1000}


def test_md_table():
    assert md_table(["a", "b"], [[1, 2.5]]) == "| a | b |\n|---|---|\n| 1 | 2.5 |"


def test_build_report(tmp_path):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "sach_vi_qa_dataset.json").write_text(json.dumps([{"question": "a"}] * 3))
    for variant, recs in EVALS.items():
        (tmp_path / variant).mkdir()
        (tmp_path / variant / "eval_vi.json").write_text(json.dumps(recs))
    markdown, csv_rows = build_report(tmp_path)
    assert "## 1. Độ chính xác" in markdown and "baseline" in markdown
    assert {r["variant"] for r in csv_rows} == {"full", "baseline"}
```

- [ ] **Step 2: Chạy test để xác nhận thất bại**

Run: `python -m pytest tests/test_vi_report.py -v`
Expected: FAIL với lỗi `ModuleNotFoundError: No module named 'Scripts.vi_eval.report'`.

- [ ] **Step 3: Viết `Scripts/vi_eval/report.py`**

```python
"""Aggregate ablation results into report.md / report.csv (spec §6.2).

Usage: python -m Scripts.vi_eval.report --out outputs/vi_ablation [--c1-length]
"""
import argparse
import csv
import json
import math
import re
from pathlib import Path
from typing import Dict, List, Tuple

from Eval.utils.vi_eval import paired_bootstrap_ci
from Scripts.vi_eval.evaluate import DEFAULT_DATASET_NAME

QTYPES = ["single", "multi", "global", "unanswerable"]
GROUPS = ["all"] + QTYPES
METRICS = {"em": "em", "f1": "f1", "judge": "judge_correct"}
VARIANT_ORDER = ["full", "no_c1", "no_c2", "no_c3", "baseline"]
C4_PATTERNS = {
    "rate_limit_retries": re.compile(r"Rate limited \(429\)"),
    "ollama_fallbacks": re.compile(r"Falling back to Ollama"),
    "skipped_steps": re.compile(r"(WARNING|ERROR).*\b(skip|skipping|skipped|bỏ qua)\b", re.IGNORECASE),
}


def _pct(values) -> float:
    values = [float(v) for v in values]
    return round(100 * sum(values) / len(values), 1) if values else float("nan")


def _ordered(evals: Dict[str, list]) -> List[str]:
    return [v for v in VARIANT_ORDER if v in evals] + sorted(v for v in evals if v not in VARIANT_ORDER)


def accuracy_rows(evals: Dict[str, List[dict]]) -> List[dict]:
    rows = []
    for variant in _ordered(evals):
        recs = evals[variant]
        row = {"variant": variant, "n": len(recs)}
        for group in GROUPS:
            subset = recs if group == "all" else [r for r in recs if r["question_type"] == group]
            for name, key in METRICS.items():
                row[f"{name}_{group}"] = _pct(r[key] for r in subset)
        rows.append(row)
    return rows


def bootstrap_rows(evals: Dict[str, List[dict]], ref: str = "full") -> List[dict]:
    if ref not in evals:
        return []
    ref_map = {(r["doc_uuid"], r["question"]): float(r["judge_correct"]) for r in evals[ref]}
    rows = []
    for variant in _ordered(evals):
        if variant == ref:
            continue
        other = {(r["doc_uuid"], r["question"]): float(r["judge_correct"]) for r in evals[variant]}
        keys = sorted(set(ref_map) & set(other))
        if not keys:
            continue
        point, lo, hi = paired_bootstrap_ci([ref_map[k] for k in keys], [other[k] for k in keys])
        rows.append({"variant": variant, "delta": round(100 * point, 1), "lo": round(100 * lo, 1),
                     "hi": round(100 * hi, 1), "n": len(keys)})
    return rows


def not_found_rate(recs: List[dict]) -> float:
    return _pct(r["not_found"] for r in recs if r["question_type"] != "unanswerable")


def completion_row(recs: List[dict], n_expected: int) -> dict:
    answered = sum(1 for r in recs if r.get("has_output"))
    return {"answered": answered, "expected": n_expected,
            "rate": round(100 * answered / n_expected, 1) if n_expected else float("nan")}


def c4_log_counts(variant_dir: Path) -> dict:
    counts = {name: 0 for name in C4_PATTERNS}
    for log_file in Path(variant_dir).glob("*/logs/*.log"):
        for line in log_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            for name, pattern in C4_PATTERNS.items():
                if pattern.search(line):
                    counts[name] += 1
    return counts


def _sum_key(obj, key: str) -> int:
    if isinstance(obj, dict):
        return sum(int(v) if k == key and isinstance(v, (int, float)) else _sum_key(v, key) for k, v in obj.items())
    if isinstance(obj, list):
        return sum(_sum_key(v, key) for v in obj)
    return 0


def cost_row(variant_dir: Path, dataset_name: str) -> dict:
    index_time = index_tokens = rag_tokens = 0
    rag_time = 0.0
    for stats_file in Path(variant_dir).glob("*/indexing_stats.json"):
        stats = json.loads(stats_file.read_text(encoding="utf-8"))
        index_time += float(stats.get("build_tree_time", 0)) + float(stats.get("build_kg_time", 0))
        index_tokens += _sum_key(stats.get("token_stage_history", {}), "total_tokens")
    for cost_file in Path(variant_dir).glob(f"*/eval_{dataset_name}_gbc*/token_cost.json"):
        cost = json.loads(cost_file.read_text(encoding="utf-8"))
        rag_tokens += _sum_key(cost.get("rag_cost", {}), "total_tokens")
        rag_time += float(cost.get("time", 0))
    return {"index_time_s": round(index_time, 1), "index_tokens": index_tokens,
            "rag_time_s": round(rag_time, 1), "rag_tokens": rag_tokens}


def md_table(headers: List[str], rows: List[list]) -> str:
    def fmt(v):
        return "–" if isinstance(v, float) and math.isnan(v) else str(v)
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in rows]
    return "\n".join(lines)


def c1_length_stats(variant_dir: Path) -> dict:
    """Average embedded-text length for TEXT nodes with C1 on vs off (needs tree.pkl)."""
    from Core.Index.Tree import DocumentTree, NodeType
    from Core.pipelines.vdb_index import enrich_node_content

    on, off = [], []
    for tree_path in Path(variant_dir).glob("*/tree.pkl"):
        tree = DocumentTree.load_from_file(str(tree_path))
        for node in tree.get_nodes(hasRoot=False):
            if node.type == NodeType.TEXT:
                on.append(len(enrich_node_content(node, tree, True)))
                off.append(len(enrich_node_content(node, tree, False)))
    avg = lambda xs: round(sum(xs) / len(xs), 1) if xs else float("nan")
    return {"avg_chars_c1_on": avg(on), "avg_chars_c1_off": avg(off)}


def build_report(out_root: Path, with_c1_length: bool = False) -> Tuple[str, List[dict]]:
    out_root = Path(out_root)
    configs = out_root / "configs"
    active = configs / "active_dataset.txt"  # written by run_ablation.Runner.prepare
    if active.exists():
        dataset_file = configs / active.read_text(encoding="utf-8").strip()
    else:
        candidates = sorted(configs.glob("*.json"))
        dataset_file = candidates[0] if candidates else None
    n_expected = len(json.loads(dataset_file.read_text(encoding="utf-8"))) if dataset_file else 0

    evals = {}
    for eval_file in sorted(out_root.glob("*/eval_vi.json")):
        evals[eval_file.parent.name] = json.loads(eval_file.read_text(encoding="utf-8"))
    variants = _ordered(evals)

    acc = accuracy_rows(evals)
    headers = ["variant", "n"] + [f"{m}_{g}" for g in GROUPS for m in METRICS]
    parts = ["# PolyBookRAG — Kết quả ablation tiếng Việt", "",
             "## 1. Độ chính xác (%)", "",
             md_table(headers, [[row[h] for h in headers] for row in acc]), ""]

    boot = bootstrap_rows(evals)
    parts += ["## 2. Δ Judge-Acc so với `full` (paired bootstrap, 95% CI, điểm %)", "",
              md_table(["variant", "Δ (full − variant)", "CI low", "CI high", "n"],
                       [[r["variant"], r["delta"], r["lo"], r["hi"], r["n"]] for r in boot]),
              "", "Khoảng tin cậy chứa 0 nghĩa là chưa đủ bằng chứng để kết luận có khác biệt.", ""]

    parts += ["## 3. Tỷ lệ \"không tìm thấy\" trên câu trả lời được (%)", "",
              md_table(["variant", "not_found"], [[v, not_found_rate(evals[v])] for v in variants]), ""]

    costs = {v: cost_row(out_root / v, DEFAULT_DATASET_NAME) for v in variants}
    parts += ["## 4. Chi phí", "",
              "Chi phí offline của biến thể con chỉ tính phần build thêm so với biến thể cha (spec §5.2).", "",
              md_table(["variant", "index_time_s", "index_tokens", "rag_time_s", "rag_tokens",
                        "tokens/câu", "giây/câu"],
                       [[v, *costs[v].values(),
                         round(costs[v]["rag_tokens"] / max(len(evals[v]), 1)),
                         round(costs[v]["rag_time_s"] / max(len(evals[v]), 1), 1)] for v in variants]), ""]
    if with_c1_length and (out_root / "full").exists():
        stats = c1_length_stats(out_root / "full")
        parts += [md_table(["avg_chars_c1_on", "avg_chars_c1_off"], [list(stats.values())]), ""]

    completion = {v: completion_row(evals[v], n_expected) for v in variants}
    c4 = {v: c4_log_counts(out_root / v) for v in variants}
    parts += ["## 5. C4 — hoàn thành và chịu lỗi", "",
              md_table(["variant", "answered", "expected", "rate_%", *C4_PATTERNS],
                       [[v, *completion[v].values(), *c4[v].values()] for v in variants]), ""]
    status_file = out_root / "run_status.json"
    if status_file.exists():
        status = json.loads(status_file.read_text(encoding="utf-8"))
        failed = [f"{v}:{s} ({d['detail']})" for v, steps in status.items() for s, d in steps.items()
                  if d["status"] in ("failed", "skipped")]
        parts += ["Bước lỗi/bỏ qua trong runner: " + (", ".join(failed) if failed else "không có"), ""]

    csv_rows = []
    for row in acc:
        v = row["variant"]
        csv_rows.append({**row, "not_found": not_found_rate(evals[v]), **costs[v],
                         **{f"completion_{k}": val for k, val in completion[v].items()}, **c4[v]})
    return "\n".join(parts), csv_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="outputs/vi_ablation")
    parser.add_argument("--c1-length", action="store_true", help="Also compute C1 text-length overhead")
    args = parser.parse_args()
    out_root = Path(args.out)
    markdown, rows = build_report(out_root, with_c1_length=args.c1_length)
    (out_root / "report.md").write_text(markdown, encoding="utf-8")
    if rows:
        with open(out_root / "report.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    print(f"Wrote {out_root / 'report.md'} and {out_root / 'report.csv'}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Chạy test để xác nhận thành công**

Run: `python -m pytest tests/test_vi_report.py -v`
Expected: 7 passed.

Run: `python -m pytest -v`
Expected: toàn bộ test pass (17 + 6 + 5 + 7 + 8 + 7 = 50 passed).

- [ ] **Step 5: Commit**

```bash
git add Scripts/vi_eval/report.py tests/test_vi_report.py
git commit -m "Add ablation report: accuracy, bootstrap CI, not-found, cost, C4

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 11: Smoke run end-to-end, cập nhật spec và CLAUDE.md

**Files:**
- Modify: `docs/superpowers/specs/2026-11-26-vi-eval-ablation-design.md`, `CLAUDE.md`

**Interfaces:**
- Consumes: tất cả các task trước. Cần Ollama chạy `gemma4:e4b`, các model embedding/reranker trong `config/gbc.yaml`, PDF đã có trong `data/sach/`, và các biến môi trường `GEMINI_API_KEY`, `GROQ_API_KEY`.

- [ ] **Step 1: Chuẩn bị dữ liệu**

Copy 20 PDF vào `data/sach/` (tên file khớp với `doc_path` trong `cfg/sach_dataset.json`).

Run: `ls data/sach/*.pdf | wc -l`
Expected: `20`

- [ ] **Step 2: Smoke index cho 1 sách, chỉ biến thể `full`**

Run:
```bash
python -m Scripts.vi_eval.run_ablation -c config/gbc.yaml --dataset cfg/sach_dataset.json \
  --out outputs/vi_smoke --docs 12-tuyet-ky-ban-hang-brian-tracy --variants full --stages index
```
Expected: `outputs/vi_smoke/run_status.json` có `full.index.status == "ok"`, và `ls outputs/vi_smoke/full/12-tuyet-ky-ban-hang-brian-tracy` liệt kê `tree.pkl`, `graph_data*.json`, `kg_vdb`, `Tree_vdb`.

**Đối chiếu danh sách artifact:** so sánh kết quả `ls` với `artifact_patterns()` trong `Scripts/vi_eval/run_ablation.py`. Nếu có file hoặc thư mục cache phụ thuộc vào graph/tree mà chưa nằm trong pattern (ví dụ cache của entity resolution), hãy thêm vào nhóm tương ứng, sửa lại `test_clean_artifacts_*` cho khớp, chạy `python -m pytest tests/test_run_ablation.py -v` và commit.

- [ ] **Step 3: Sinh QA nháp cho sách smoke và tạo dataset smoke**

```bash
python -m Scripts.vi_eval.generate_qa --working-dir outputs/vi_smoke/full \
  --dataset cfg/sach_dataset.json --docs 12-tuyet-ky-ban-hang-brian-tracy --out outputs/vi_smoke/drafts
```
Expected: in ra `12-tuyet-ky-ban-hang-brian-tracy: N drafts` với N khoảng 40.

Mở `outputs/vi_smoke/drafts/12-tuyet-ky-ban-hang-brian-tracy.json` và đặt `"verified": true` cho 3 câu đầu (1 single, 1 global, 1 unanswerable). Sau đó:
```bash
python -m Scripts.vi_eval.finalize_qa --drafts outputs/vi_smoke/drafts \
  --out-json outputs/vi_smoke/smoke_dataset.json --out-yaml outputs/vi_smoke/smoke_dataset.yaml
```
Expected: `3 records -> outputs/vi_smoke/smoke_dataset.json` cùng các cảnh báo về phân bố. Cảnh báo này là bình thường với dataset smoke.

- [ ] **Step 4: Smoke 5 biến thể × 3 câu hỏi**

```bash
python -m Scripts.vi_eval.run_ablation -c config/gbc.yaml --dataset outputs/vi_smoke/smoke_dataset.json \
  --out outputs/vi_smoke --stages index,rag,eval
python -m Scripts.vi_eval.report --out outputs/vi_smoke --c1-length
```
Expected:
- `run_status.json` có `status == "ok"` cho `index`, `rag` và `eval` ở cả 5 biến thể;
- `outputs/vi_smoke/report.md` có 5 dòng ở bảng §1;
- bảng C4 có `answered == 3` cho mọi biến thể.

Thư mục `full/<doc>` đã có từ Step 2, nên runner sẽ dùng lại.

Nếu `no_c3` hoặc `baseline` crash ở bước rag vì ngữ cảnh rỗng (traceback trong `outputs/vi_smoke/<variant>/<doc>/logs/`), đó là chỗ thiếu bảo vệ kiểu C4. Thêm guard tối thiểu tại chỗ crash trong `Core/rag/gbc_answer.py`: khi không có evidence thì gọi LLM chỉ với câu hỏi. Viết test cho guard đó trong `tests/test_polybook_flags.py`, rồi chạy lại Step 4.

- [ ] **Step 5: Kiểm tra cờ có tác dụng thật**

Run:
```bash
python - <<'EOF'
from Core.Index.Tree import DocumentTree
doc = "12-tuyet-ky-ban-hang-brian-tracy"
for v in ("full", "no_c2"):
    t = DocumentTree.load_from_file(f"outputs/vi_smoke/{v}/{doc}/tree.pkl")
    s = [n.summary for n in t.get_nodes() if n.summary][:2]
    print(v, s)
EOF
```
Expected: tóm tắt ở `full` là tiếng Việt, ở `no_c2` là tiếng Anh.

Run: `grep -A3 '^polybook' outputs/vi_smoke/no_c1/12-tuyet-ky-ban-hang-brian-tracy/run_config.yaml`
Expected: `c1_enrich_context: false`.

Report §4 (khi chạy với `--c1-length`) phải cho `avg_chars_c1_on > avg_chars_c1_off`.

- [ ] **Step 6: Cập nhật spec cho khớp với cách triển khai**

Trong `docs/superpowers/specs/2026-11-26-vi-eval-ablation-design.md`:
- §4.2, dòng `kg_prompt.py`: đổi mô tả thành "Khi C2 tắt, `kg_language_rule()` (trong `Core/prompts/language_rule.py`) thay các câu 'same language' bằng 'MUST be written in English' sau `.format()`. Template gốc giữ nguyên." Đồng thời xoá câu yêu cầu placeholder `{language_rule}` ở cuối §4.2.
- §6.1: đổi "Dùng lại luồng MMLongBench: LLM rút câu trả lời ngắn..." thành "Judge Groq làm cả hai việc trong một lần gọi: rút câu trả lời ngắn (`extracted`) và chấm `correct`. EM/F1 được tính trên `extracted`. Không dùng `AnswerExtractor`/`api.txt`."
- §5.1: thêm ghi chú "Tên thư mục: `full`, `no_c1`, `no_c2`, `no_c3`, `baseline`."
- §5.4: thêm "Runner luôn truyền `--num 1 --nsplit 1` (mặc định của `main.py` là 2/2), và stage `vdb` chạy với `--no-resume`."

- [ ] **Step 7: Cập nhật `CLAUDE.md`**

Thay dòng `There is no test suite (\`test_extraction.py\` is an ad hoc script).` bằng:
```markdown
Tests: `python -m pip install -r requirements-dev.txt && python -m pytest -v` (run from repo root, same env as `main.py`; `test_extraction.py` is an ad hoc script, not part of the suite). Single test: `python -m pytest tests/test_vi_eval.py::test_score_answer_by_format -v`.

Vietnamese evaluation & ablation (C1–C3 flags under `polybook:` in the system config): see `docs/superpowers/specs/2026-11-26-vi-eval-ablation-design.md`. Pipeline: `python -m Scripts.vi_eval.run_ablation` → `python -m Scripts.vi_eval.report`.
```
Thêm vào mục Gotchas:
```markdown
- `main.py` defaults to `--num 2 --nsplit 2` (processes only the second half of a dataset); pass `--num 1 --nsplit 1` for a full run.
```

- [ ] **Step 8: Commit**

```bash
git add docs/superpowers/specs/2026-11-26-vi-eval-ablation-design.md CLAUDE.md Scripts/vi_eval/run_ablation.py tests/test_run_ablation.py
git commit -m "Align spec with implementation and document test/ablation commands

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 12: Chạy thật (vận hành, không viết code mới)

Task này chạy trên máy có GPU/Ollama. Bước 3 là **việc của người** (duyệt QA).

- [ ] **Step 1: Build cây cho 20 sách** (nhanh hơn build toàn bộ index, đủ cho bước chọn sách)

```bash
python -m Scripts.vi_eval.run_ablation -c config/gbc.yaml --dataset cfg/sach_dataset.json --variants full --stages tree
python -m Scripts.vi_eval.book_stats --working-dir outputs/vi_ablation/full
```
Chọn 5 sách theo spec §3.1: thể loại đa dạng, ít nhất 2 sách có `tables + images > 0`, và loại sách có `empty_text_ratio` cao.

- [ ] **Step 2: Sinh QA nháp cho 5 sách đã chọn**

```bash
python -m Scripts.vi_eval.generate_qa --working-dir outputs/vi_ablation/full \
  --dataset cfg/sach_dataset.json --docs <uuid1>,<uuid2>,<uuid3>,<uuid4>,<uuid5>
```

- [ ] **Step 3: Duyệt tay (Tân và Thiện)**

Trong `outputs/vi_qa/drafts/<uuid>.json`, giữ khoảng 20 câu mỗi sách theo phân bố 9/5/4/2, đặt `"verified": true` cho từng câu và sửa câu hỏi/đáp án nếu cần. Tiêu chí: bằng chứng đúng trang, đáp án ngắn và không mơ hồ, tiếng Việt tự nhiên.

- [ ] **Step 4: Finalize**

Run: `python -m Scripts.vi_eval.finalize_qa`
Expected: khoảng 100 record, không có cảnh báo phân bố (hoặc chỉ lệch ±1).

```bash
git add cfg/sach_vi_qa_dataset.json cfg/sach_vi_qa.yaml
git commit -m "Add reviewed Vietnamese QA dataset (5 books)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

- [ ] **Step 5: Chạy đầy đủ và xuất report**

```bash
python -m Scripts.vi_eval.run_ablation -c config/gbc.yaml --dataset cfg/sach_vi_qa_dataset.json --dry-run
nohup python -m Scripts.vi_eval.run_ablation -c config/gbc.yaml --dataset cfg/sach_vi_qa_dataset.json > outputs/vi_ablation/run.log 2>&1 &
# sau khi xong (có thể chạy lại cùng lệnh để resume nếu bị dừng):
python -m Scripts.vi_eval.report --out outputs/vi_ablation --c1-length
```
Expected: `outputs/vi_ablation/report.md` có đủ 5 biến thể, `run_status.json` không có bước `failed`.

Cây của `full` đã build ở Step 1 và được dùng lại: stage `all` sẽ load `tree.pkl` có sẵn.
