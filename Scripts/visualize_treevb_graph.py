import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, Tuple

import networkx as nx
import plotly.graph_objects as go


def _safe_label(text: str, max_len: int = 60) -> str:
    if not text:
        return ""
    text = str(text).replace("\n", " ").strip()
    return text if len(text) <= max_len else text[: max_len - 3] + "..."


def _color_for_type(type_name: str) -> str:
    palette = [
        "#1f77b4",
        "#ff7f0e",
        "#2ca02c",
        "#d62728",
        "#9467bd",
        "#8c564b",
        "#e377c2",
        "#7f7f7f",
        "#bcbd22",
        "#17becf",
    ]
    if not type_name:
        return "#7f7f7f"
    idx = abs(hash(type_name)) % len(palette)
    return palette[idx]


def _build_tree_graph(tree_json_path: Path) -> nx.Graph:
    data = json.loads(tree_json_path.read_text(encoding="utf-8"))
    nodes = data.get("nodes", [])

    g = nx.Graph()
    for node in nodes:
        idx = node.get("index_id")
        if idx is None:
            continue
        meta = node.get("meta_info") or {}
        node_type = str(node.get("type", "UNKNOWN"))
        title = meta.get("content") or meta.get("caption") or f"Node {idx}"
        g.add_node(
            f"tree:{idx}",
            label=_safe_label(title),
            node_type=node_type,
            hover=(
                f"tree_id: {idx}<br>type: {node_type}<br>"
                f"content: {_safe_label(title, max_len=180)}"
            ),
        )

    for node in nodes:
        idx = node.get("index_id")
        parent = node.get("parent_id")
        if idx is None or parent is None:
            continue
        g.add_edge(f"tree:{parent}", f"tree:{idx}")

    return g


def _build_kg_graph(graph_data_path: Path) -> nx.Graph:
    data = json.loads(graph_data_path.read_text(encoding="utf-8"))
    graph_data = data.get("graph", {})

    g = nx.Graph()
    for node in graph_data.get("nodes", []):
        node_id = node.get("id")
        if node_id is None:
            continue
        entity_name = node.get("entity_name") or str(node_id)
        entity_type = node.get("entity_type", "UNKNOWN")
        g.add_node(
            str(node_id),
            label=_safe_label(entity_name),
            node_type=str(entity_type),
            hover=(
                f"id: {node_id}<br>entity_name: {_safe_label(entity_name, max_len=180)}<br>"
                f"entity_type: {entity_type}"
            ),
        )

    for link in graph_data.get("links", []):
        src = link.get("source")
        tgt = link.get("target")
        if src is None or tgt is None:
            continue
        g.add_edge(str(src), str(tgt))

    return g


def _maybe_trim_graph(g: nx.Graph, max_nodes: int) -> nx.Graph:
    if max_nodes <= 0 or g.number_of_nodes() <= max_nodes:
        return g
    degree_sorted = sorted(g.degree, key=lambda x: x[1], reverse=True)
    keep_nodes = [n for n, _ in degree_sorted[:max_nodes]]
    return g.subgraph(keep_nodes).copy()


def _graph_to_plotly(g: nx.Graph, title: str) -> go.Figure:
    if g.number_of_nodes() == 0:
        fig = go.Figure()
        fig.update_layout(title=f"{title} (empty)")
        return fig

    pos = nx.spring_layout(g, seed=42)

    edge_x = []
    edge_y = []
    for src, tgt in g.edges():
        x0, y0 = pos[src]
        x1, y1 = pos[tgt]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    edge_trace = go.Scatter(
        x=edge_x,
        y=edge_y,
        line=dict(width=0.6, color="#a0a0a0"),
        hoverinfo="none",
        mode="lines",
        showlegend=False,
    )

    node_x = []
    node_y = []
    node_color = []
    node_text = []
    node_hover = []

    for node_id, attrs in g.nodes(data=True):
        x, y = pos[node_id]
        node_x.append(x)
        node_y.append(y)
        node_type = str(attrs.get("node_type", "UNKNOWN"))
        node_color.append(_color_for_type(node_type))
        node_text.append(attrs.get("label", ""))
        node_hover.append(attrs.get("hover", str(node_id)))

    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode="markers",
        hoverinfo="text",
        hovertext=node_hover,
        marker=dict(size=7, color=node_color, line=dict(width=0.4, color="#333")),
        showlegend=False,
    )

    fig = go.Figure(data=[edge_trace, node_trace])
    fig.update_layout(
        title=title,
        margin=dict(l=10, r=10, t=40, b=10),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        plot_bgcolor="white",
    )
    return fig


def _write_html(fig: go.Figure, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out_path), include_plotlyjs="cdn")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Visualize TreeVB/Knowledge Graph as interactive HTML."
    )
    parser.add_argument(
        "--doc_dir",
        required=True,
        help="Document output directory containing tree.json and graph_data.json",
    )
    parser.add_argument(
        "--mode",
        choices=["tree", "kg", "both"],
        default="both",
        help="Which graph to visualize",
    )
    parser.add_argument(
        "--max_nodes",
        type=int,
        default=0,
        help="Optional cap to highest-degree nodes (0 = all nodes)",
    )
    parser.add_argument(
        "--output_dir",
        default="outputs/graph_viz",
        help="Directory to save generated HTML files",
    )
    args = parser.parse_args()

    doc_dir = Path(args.doc_dir)
    output_dir = Path(args.output_dir)

    if args.mode in ("tree", "both"):
        tree_path = doc_dir / "tree.json"
        if not tree_path.exists():
            raise FileNotFoundError(f"Missing tree file: {tree_path}")
        tree_g = _build_tree_graph(tree_path)
        tree_g = _maybe_trim_graph(tree_g, args.max_nodes)
        tree_fig = _graph_to_plotly(
            tree_g,
            f"TreeVB Graph | nodes={tree_g.number_of_nodes()} edges={tree_g.number_of_edges()}",
        )
        tree_out = output_dir / f"{doc_dir.name}_tree_graph.html"
        _write_html(tree_fig, tree_out)
        print(f"Saved: {tree_out}")

    if args.mode in ("kg", "both"):
        kg_path = doc_dir / "graph_data.json"
        if not kg_path.exists():
            raise FileNotFoundError(f"Missing KG file: {kg_path}")
        kg_g = _build_kg_graph(kg_path)
        kg_g = _maybe_trim_graph(kg_g, args.max_nodes)
        kg_fig = _graph_to_plotly(
            kg_g,
            f"KG Graph | nodes={kg_g.number_of_nodes()} edges={kg_g.number_of_edges()}",
        )
        kg_out = output_dir / f"{doc_dir.name}_kg_graph.html"
        _write_html(kg_fig, kg_out)
        print(f"Saved: {kg_out}")


if __name__ == "__main__":
    main()
