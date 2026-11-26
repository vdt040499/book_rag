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
