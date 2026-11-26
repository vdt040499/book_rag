"""Tải N tài liệu MMLongBench-Doc từ Hugging Face và tạo dataset nhỏ để chạy thử.

Dùng:
    python Scripts/prepare_small_dataset.py --root ~/work --n 1

Tạo ra:
    <root>/data/documents/*.pdf
    cfg/small_dataset.json   (doc_path trỏ tới <root>/data/documents)
    cfg/small.yaml           (working_dir = <root>/outputs/small)
"""
import argparse
import json
import os
from pathlib import Path

from huggingface_hub import snapshot_download

REPO_ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="Thư mục chứa data/ và outputs/")
    ap.add_argument("--n", type=int, default=1, help="Số tài liệu")
    ap.add_argument("--prefer", default="2312.10997v5", help="Tên tài liệu ưu tiên (bài RAG survey, 21 trang)")
    args = ap.parse_args()

    root = Path(args.root).expanduser().resolve()
    full = json.load(open(REPO_ROOT / "cfg/mmlongbench_doc_dataset.json", encoding="utf-8"))

    by_doc = {}
    for r in full:
        by_doc.setdefault(r["doc_uuid"], []).append(r)

    prefer = [u for u, rs in by_doc.items() if args.prefer in rs[0]["doc_path"]]
    chosen = (prefer + [u for u in by_doc if u not in prefer])[: args.n]

    def fname(p):
        return os.path.basename(p.replace("\\", "/"))

    files = sorted({fname(by_doc[u][0]["doc_path"]) for u in chosen})
    snapshot_download(
        "yubo2333/MMLongBench-Doc",
        repo_type="dataset",
        local_dir=str(root / "data"),
        allow_patterns=[f"documents/{f}" for f in files],
    )

    small = []
    for u in chosen:
        for r in by_doc[u]:
            r = dict(r)
            r["doc_path"] = str(root / "data" / "documents" / fname(r["doc_path"]))
            small.append(r)

    ds = REPO_ROOT / "cfg/small_dataset.json"
    json.dump(small, open(ds, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    (REPO_ROOT / "cfg/small.yaml").write_text(
        f"dataset_path: {ds}\nworking_dir: {root}/outputs/small\ndataset_name: small\n"
    )
    print(f"{len(small)} câu hỏi, {len(chosen)} tài liệu: {files}")


if __name__ == "__main__":
    main()
