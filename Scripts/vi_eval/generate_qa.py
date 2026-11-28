"""Generate draft Vietnamese QA (2x over-generation) for review.

Usage (from repo root):
  GROQ_API_KEY=... python -m Scripts.vi_eval.generate_qa --provider groq \
      --working-dir outputs/vi_ablation/full --dataset cfg/sach_dataset.json --docs <uuid1,uuid2>
  (default provider is gemini and needs GEMINI_API_KEY)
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
GROQ_GEN_MODEL = "openai/gpt-oss-20b"  # llama-3.3-70b was retired on Groq free tier (2026-08-16); keep it different from the answering model (gpt-oss-120b)
VALID_FORMATS = {"Str", "Int", "Float", "List"}

COMMON_RULES = (
    "Yêu cầu chung:\n"
    "- Viết bằng tiếng Việt tự nhiên; câu hỏi phải đứng độc lập (không dùng 'đoạn văn trên', 'văn bản này').\n"
    "- Đáp án NGẮN: một số, một tên, một cụm từ ngắn, hoặc danh sách tối đa 5 mục.\n"
    '- answer_format là một trong "Str", "Int", "Float", "List". Với "List", answer là mảng JSON các chuỗi.\n'
    '- Nếu không thể đặt câu hỏi đạt yêu cầu, trả về {"skip": true}.\n'
    'Chỉ trả về một đối tượng JSON: {"question": "...", "answer": ..., "answer_format": "...", "skip": false}'
)


def resolve_provider(provider: str, model: Optional[str] = None):
    """Return (base_url, api_key_env, model) for the QA-generation LLM."""
    from Eval.utils.openai_json import GEMINI_BASE_URL, GROQ_BASE_URL

    if provider == "gemini":
        return GEMINI_BASE_URL, "GEMINI_API_KEY", model or DEFAULT_GEN_MODEL
    if provider == "groq":
        return GROQ_BASE_URL, "GROQ_API_KEY", model or GROQ_GEN_MODEL
    raise ValueError(f"unknown provider {provider!r} (expected 'gemini' or 'groq')")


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


def unanswerable_prompt(book: str, section_titles: List[str], focus: str = "") -> str:
    toc = "\n".join(f"- {t}" for t in section_titles[:40])
    hint = (
        f'Gợi ý: đặt câu hỏi liên quan đến chủ đề của mục "{focus}", nhưng hỏi chi tiết mà sách không đề cập.\n'
        if focus else ""
    )
    return (
        f"Sách: {book}\nMục lục:\n{toc}\n\n"
        "Hãy đặt MỘT câu hỏi bằng tiếng Việt, nghe hợp lý với chủ đề của sách nhưng sách KHÔNG chứa "
        "thông tin để trả lời (ví dụ: chi tiết ngoài phạm vi các mục trên).\n"
        + hint +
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
    n_un = TARGET["unanswerable"] * OVERGEN
    for i in range(n_un):
        focus = titles[(i * max(len(titles) // n_un, 1)) % len(titles)] if titles else ""
        jobs.append(("unanswerable", unanswerable_prompt(book, titles, focus), []))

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
    from Eval.utils.openai_json import chat_json, make_client

    parser = argparse.ArgumentParser()
    parser.add_argument("--working-dir", default="outputs/vi_ablation/full")
    parser.add_argument("--dataset", default="cfg/sach_dataset.json")
    parser.add_argument("--docs", required=True, help="Comma-separated doc_uuid list")
    parser.add_argument("--out", default="outputs/vi_qa/drafts")
    parser.add_argument("--provider", choices=["gemini", "groq"], default="gemini")
    parser.add_argument("--model", default=None, help="default depends on --provider")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--force", action="store_true", help="Overwrite existing drafts (loses review edits!)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    doc_paths = {d["doc_uuid"]: d["doc_path"] for d in json.loads(Path(args.dataset).read_text(encoding="utf-8"))}
    base_url, key_env, model = resolve_provider(args.provider, args.model)
    client = make_client(base_url, key_env)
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
            ask=lambda prompt: chat_json(client, model, prompt),
            rng=random.Random(args.seed),
        )
        out_file.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{doc_uuid}: {len(records)} drafts -> {out_file}")


if __name__ == "__main__":
    main()
