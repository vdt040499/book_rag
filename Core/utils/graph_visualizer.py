"""
Knowledge Graph Visualizer for BookRAG chatbot
Generates interactive graph visualization for entity-relation networks
"""

import networkx as nx
import plotly.graph_objects as go
from typing import Dict, List, Any, Optional, Tuple
import logging

log = logging.getLogger(__name__)


def build_graph_snapshot(
    graph_index,
    tree2kg: Dict[int, set] = None,
    retrieved_node_ids: List[int] = None
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Build a snapshot of the knowledge graph with optional highlighting of retrieved nodes.
    
    :param graph_index: Graph object containing the KG
    :param tree2kg: Mapping from tree node IDs to KG node IDs
    :param retrieved_node_ids: List of tree node IDs that were retrieved
    :return: Tuple of (node_rows, edge_rows)
    """
    if not graph_index:
        return [], []
    
    try:
        kg = graph_index.kg
        if tree2kg and retrieved_node_ids:
            kg_nodes = set()
            for node_id in retrieved_node_ids:
                kg_nodes.update(tree2kg.get(node_id, set()))
            if not kg_nodes:
                return [], []
            subgraph = kg.subgraph(kg_nodes).copy()
        else:
            subgraph = kg.copy()
        
        # Build node rows
        node_rows = []
        for node_name, attrs in subgraph.nodes(data=True):
            node_rows.append({
                "node_name": node_name,
                "entity_name": attrs.get("entity_name", ""),
                "entity_type": attrs.get("entity_type", ""),
                "description": attrs.get("description", "")[:100],  # First 100 chars
            })
        
        # Build edge rows
        edge_rows = []
        for src, tgt, attrs in subgraph.edges(data=True):
            edge_rows.append({
                "src": src,
                "tgt": tgt,
                "relation": attrs.get("relation_name", attrs.get("relation", "")),
                "weight": attrs.get("weight", 1.0),
            })
        
        return node_rows, edge_rows
    
    except Exception as e:
        log.error(f"Error building graph snapshot: {e}")
        return [], []


def build_graph_figure(
    node_rows: List[Dict[str, Any]],
    edge_rows: List[Dict[str, Any]],
    title: str = "Retrieved Knowledge Graph Relations"
) -> go.Figure:
    """
    Build an interactive Plotly figure for knowledge graph visualization.
    
    :param node_rows: List of node data
    :param edge_rows: List of edge data
    :param title: Title for the graph
    :return: Plotly Figure object
    """
    fig = go.Figure()
    
    if not node_rows:
        fig.update_layout(
            title=title,
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            showlegend=False
        )
        return fig
    
    # Build NetworkX graph
    graph = nx.Graph()
    
    for row in node_rows:
        graph.add_node(
            row["node_name"],
            label=row["entity_name"],
            entity_type=row["entity_type"],
            description=row["description"]
        )
    
    for row in edge_rows:
        graph.add_edge(
            row["src"],
            row["tgt"],
            relation=row["relation"],
            weight=row["weight"]
        )
    
    # Use spring layout with seed for consistency
    pos = nx.spring_layout(graph, k=0.5, iterations=50, seed=42)
    
    # Draw edges with varying widths
    edge_x = []
    edge_y = []
    edge_colors = []
    edge_weights = []
    edge_labels = []
    
    for src, tgt, attrs in graph.edges(data=True):
        x0, y0 = pos[src]
        x1, y1 = pos[tgt]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])
        
        weight = attrs.get("weight", 1.0)
        edge_weights.append(max(0.5, min(weight, 3)))  # Clamp between 0.5 and 3
        
        relation = attrs.get("relation", "")
        edge_labels.append(relation[:20])  # Truncate long relation names
    
    # Group edges by weight for visualization
    fig.add_trace(
        go.Scatter(
            x=edge_x,
            y=edge_y,
            mode="lines",
            line=dict(width=1, color="rgba(150, 150, 150, 0.5)"),
            hoverinfo="none",
            showlegend=False
        )
    )
    
    # Draw nodes
    node_x = []
    node_y = []
    node_labels = []
    hover_texts = []
    node_colors = []
    
    # Color map for entity types
    type_colors = {
        "PERSON": "#EF4444",
        "ORGANIZATION": "#3B82F6",
        "LOCATION": "#10B981",
        "EVENT": "#F59E0B",
        "CONCEPT": "#8B5CF6",
        "UNKNOWN": "#9CA3AF"
    }
    
    for node_name, attrs in graph.nodes(data=True):
        x, y = pos[node_name]
        node_x.append(x)
        node_y.append(y)
        
        label = attrs.get("label", node_name)
        node_labels.append(label[:20])  # Truncate long labels
        
        entity_type = attrs.get("entity_type", "UNKNOWN")
        color = type_colors.get(entity_type, "#9CA3AF")
        node_colors.append(color)
        
        description = attrs.get("description", "")
        hover_texts.append(
            f"<b>{label}</b><br>"
            f"Type: {entity_type}<br>"
            f"Desc: {description}"
        )
    
    fig.add_trace(
        go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers+text",
            text=node_labels,
            textposition="top center",
            hovertext=hover_texts,
            hoverinfo="text",
            marker=dict(
                size=14,
                color=node_colors,
                line=dict(width=2, color="white"),
                opacity=0.85
            ),
            showlegend=False
        )
    )
    
    # Add legend for entity types
    for entity_type, color in type_colors.items():
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                marker=dict(size=10, color=color),
                name=entity_type,
                showlegend=True,
                hoverinfo="skip"
            )
        )
    
    fig.update_layout(
        title=title,
        margin=dict(l=20, r=20, t=40, b=20),
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        plot_bgcolor="rgba(245, 245, 245, 0.8)",
        hovermode="closest",
        height=600,
        showlegend=True,
        legend=dict(
            x=0.02,
            y=0.98,
            bgcolor="rgba(255, 255, 255, 0.8)",
            bordercolor="rgb(200, 200, 200)",
            borderwidth=1
        )
    )
    
    return fig


def get_graph_statistics(
    node_rows: List[Dict[str, Any]],
    edge_rows: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """
    Calculate statistics about the retrieved graph.
    
    :param node_rows: List of node data
    :param edge_rows: List of edge data
    :return: Dictionary with graph statistics
    """
    # Entity types count
    entity_types = {}
    for node in node_rows:
        entity_type = node["entity_type"]
        entity_types[entity_type] = entity_types.get(entity_type, 0) + 1
    
    # Relation types count
    relation_types = {}
    for edge in edge_rows:
        relation = edge["relation"]
        relation_types[relation] = relation_types.get(relation, 0) + 1
    
    # Density
    num_nodes = len(node_rows)
    num_edges = len(edge_rows)
    density = (2 * num_edges) / (num_nodes * (num_nodes - 1)) if num_nodes > 1 else 0
    
    return {
        "total_nodes": num_nodes,
        "total_edges": num_edges,
        "density": round(density, 4),
        "entity_types": entity_types,
        "relation_types": relation_types,
        "avg_degree": round(2 * num_edges / num_nodes, 2) if num_nodes > 0 else 0
    }


def get_graph_summary_text(
    node_rows: List[Dict[str, Any]],
    edge_rows: List[Dict[str, Any]]
) -> str:
    """
    Generate a human-readable summary of the graph.
    
    :param node_rows: List of node data
    :param edge_rows: List of edge data
    :return: Summary text
    """
    stats = get_graph_statistics(node_rows, edge_rows)
    
    summary_lines = [
        f"📊 **Graph Statistics**",
        f"Total Nodes: {stats['total_nodes']}",
        f"Total Edges: {stats['total_edges']}",
        f"Average Degree: {stats['avg_degree']}",
        f"Graph Density: {stats['density']}",
        "",
        f"📂 **Entity Types**",
    ]
    
    for entity_type, count in sorted(stats['entity_types'].items(), key=lambda x: x[1], reverse=True):
        summary_lines.append(f"  {entity_type}: {count}")
    
    summary_lines.append("")
    summary_lines.append(f"🔗 **Most Common Relations**")
    
    sorted_relations = sorted(stats['relation_types'].items(), key=lambda x: x[1], reverse=True)[:5]
    for relation, count in sorted_relations:
        rel_name = relation if relation else "NONE"
        summary_lines.append(f"  {rel_name}: {count}")
    
    return "\n".join(summary_lines)
