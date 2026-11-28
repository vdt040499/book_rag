"""Check that the C1/C2/C3 flags really changed the built artifacts (smoke-run sanity check).

Usage (from repo root, after a run_ablation smoke run):
  python -m Scripts.vi_eval.check_flags --base outputs/vi_smoke --doc luat-du-lieu-2024

C1  full vs no_c1 : chroma embeddings (should differ) and the "[Structure: ...]" prefix in stored texts
C2  full vs no_c2 : tree-node summary language and KG description language (no_c2 should be English)
C3  full vs no_c3 : count of noisy KG entity names (overlong / sentence-like), which C3 filters out
Every section is independent and prints a PASS / WARN verdict with the numbers behind it.
"""
import argparse
import glob
import json
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional

MAX_NAME_WORDS = 18   # graph.max_entity_name_words
MAX_NAME_CHARS = 120  # graph.max_entity_name_chars


def vi_ratio(text: str) -> float:
    """Share of letters that carry a Vietnamese diacritic (about 0.25 for Vietnamese, about 0 for English)."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    marked = sum(1 for c in letters if c.lower() == "đ" or unicodedata.normalize("NFD", c) != c)
    return marked / len(letters)


def mean(values: List[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def find_nodes(obj: Any) -> List[dict]:
    """Return the first list stored under a 'nodes' key anywhere in a node-link graph dump."""
    if isinstance(obj, dict):
        if isinstance(obj.get("nodes"), list):
            return [n for n in obj["nodes"] if isinstance(n, dict)]
        for value in obj.values():
            found = find_nodes(value)
            if found:
                return found
    elif isinstance(obj, list):
        for value in obj:
            found = find_nodes(value)
            if found:
                return found
    return []


def node_name(node: dict) -> str:
    for key in ("entity_name", "name", "id"):
        if isinstance(node.get(key), str):
            return node[key]
    return ""


def is_noisy_name(name: str) -> bool:
    return not name.strip() or len(name.split()) > MAX_NAME_WORDS or len(name) > MAX_NAME_CHARS


def load_graph_nodes(doc_dir: Path) -> List[dict]:
    nodes: List[dict] = []
    for path in sorted(glob.glob(str(doc_dir / "graph_data*.json"))):
        nodes += find_nodes(json.loads(Path(path).read_text(encoding="utf-8")))
    return nodes


def cosine(a, b) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    return dot / (na * nb) if na and nb else 0.0


def verdict(ok: bool, label: str, detail: str) -> None:
    print(f"  [{'PASS' if ok else 'WARN'}] {label}: {detail}")


def check_c2(base: Path, doc: str) -> None:
    from Core.Index.Tree import DocumentTree

    print("\nC2 (language sync): full vs no_c2")
    ratios: Dict[str, float] = {}
    for variant in ("full", "no_c2"):
        d = base / variant / doc
        tree = DocumentTree.load_from_file(str(d / "tree.pkl"))
        summaries = [n.summary for n in tree.get_nodes(hasRoot=False) if getattr(n, "summary", None)]
        kg_desc = [str(n.get("description", "")) for n in load_graph_nodes(d) if n.get("description")]
        ratios[variant] = mean([vi_ratio(s) for s in summaries])
        print(f"  {variant:6s} summaries={len(summaries):4d} vi_ratio={ratios[variant]:.2f} | "
              f"kg_descriptions={len(kg_desc):4d} vi_ratio={mean([vi_ratio(s) for s in kg_desc]):.2f}")
        if summaries:
            print(f"         sample: {summaries[0][:140]!r}")
    verdict(ratios["full"] - ratios["no_c2"] > 0.1, "summary language",
            "full should be clearly more Vietnamese than no_c2 (English)")


def check_c1(base: Path, doc: str, collection: str) -> None:
    import chromadb

    print("\nC1 (context enrichment): full vs no_c1")
    data = {}
    for variant in ("full", "no_c1"):
        vdb_path = base / variant / doc / "Tree_vdb"
        if not vdb_path.exists():  # PersistentClient would silently create an empty DB directory here
            raise FileNotFoundError(f"{vdb_path} does not exist")
        client = chromadb.PersistentClient(path=str(vdb_path))
        res = client.get_collection(collection).get(include=["documents", "embeddings"])
        data[variant] = res
        docs = res.get("documents") or []
        prefixed = sum(1 for t in docs if isinstance(t, str) and t.lstrip().startswith("[Structure:"))
        print(f"  {variant:6s} items={len(docs):4d} with '[Structure:' prefix={prefixed}")
    emb = {v: dict(zip(data[v]["ids"], data[v]["embeddings"])) for v in data}
    common = sorted(set(emb["full"]) & set(emb["no_c1"]))
    sims = [cosine(emb["full"][i], emb["no_c1"][i]) for i in common]
    print(f"  common ids={len(common)} mean cosine(full, no_c1)={mean(sims):.4f}")
    verdict(bool(sims) and mean(sims) < 0.9999, "embeddings differ",
            "mean cosine below 1 means the stored vectors were built from different texts")


def check_c3(base: Path, doc: str) -> None:
    print("\nC3 (KG noise filtering): full vs no_c3")
    noisy: Dict[str, int] = {}
    for variant in ("full", "no_c3"):
        nodes = load_graph_nodes(base / variant / doc)
        noisy[variant] = sum(1 for n in nodes if is_noisy_name(node_name(n)))
        print(f"  {variant:6s} entities={len(nodes):5d} noisy_names={noisy[variant]}")
    verdict(noisy["full"] <= noisy["no_c3"] and noisy["no_c3"] > 0, "noise filtered",
            "full should have fewer noisy entities than no_c3 (0 vs >0)")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", default="outputs/vi_smoke")
    parser.add_argument("--doc", required=True)
    parser.add_argument("--collection", default="TreeVDB")
    args = parser.parse_args(argv)
    base = Path(args.base)
    for name, fn in (("C1", lambda: check_c1(base, args.doc, args.collection)),
                     ("C2", lambda: check_c2(base, args.doc)),
                     ("C3", lambda: check_c3(base, args.doc))):
        try:
            fn()
        except Exception as exc:  # one broken section must not hide the others
            print(f"\n{name}: check failed to run: {type(exc).__name__}: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
