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
