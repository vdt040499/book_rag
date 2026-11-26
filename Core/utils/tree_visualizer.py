"""
Tree Structure Visualizer for BookRAG chatbot
Generates interactive tree visualization for the document hierarchy
"""

import networkx as nx
import plotly.graph_objects as go
from typing import Dict, List, Any, Optional
import logging

log = logging.getLogger(__name__)


def build_tree_snapshot(tree_index, retrieved_node_ids: List[int] = None) -> Dict[str, Any]:
    """
    Build a snapshot of the tree structure with optional highlighting of retrieved nodes.
    
    :param tree_index: DocumentTree object
    :param retrieved_node_ids: List of node IDs that were retrieved in the query
    :return: Dictionary containing tree nodes and structure
    """
    if not tree_index:
        return {"nodes": [], "edges": [], "summary": "No tree index available"}
    
    try:
        # Extract tree structure
        nodes_data = []
        edges_data = []
        
        if hasattr(tree_index, 'nodes'):
            for node_id, node in enumerate(tree_index.nodes):
                is_retrieved = node_id in (retrieved_node_ids or [])
                node_info = {
                    "id": node_id,
                    "label": node.title if hasattr(node, 'title') else f"Node {node_id}",
                    "content": (node.content if hasattr(node, 'content') else "")[:100],  # First 100 chars
                    "level": node.level if hasattr(node, 'level') else 0,
                    "children_count": len(node.children) if hasattr(node, 'children') else 0,
                    "is_retrieved": is_retrieved,
                }
                nodes_data.append(node_info)
                
                # Add edges for parent-child relationships
                if hasattr(node, 'children'):
                    for child_id in node.children:
                        edges_data.append({
                            "source": node_id,
                            "target": child_id,
                            "relation": "child_of"
                        })
        
        total_nodes = len(nodes_data)
        retrieved_count = sum(1 for n in nodes_data if n["is_retrieved"])
        
        summary = f"Total nodes: {total_nodes}\nRetrieved nodes: {retrieved_count}\nEdges: {len(edges_data)}"
        
        return {
            "nodes": nodes_data,
            "edges": edges_data,
            "summary": summary
        }
    except Exception as e:
        log.error(f"Error building tree snapshot: {e}")
        return {
            "nodes": [],
            "edges": [],
            "summary": f"Error: {str(e)}"
        }


def build_tree_figure(tree_data: Dict[str, Any]) -> go.Figure:
    """
    Build an interactive Plotly figure for tree visualization.
    
    :param tree_data: Dictionary containing nodes and edges
    :return: Plotly Figure object
    """
    fig = go.Figure()
    
    nodes = tree_data.get("nodes", [])
    edges = tree_data.get("edges", [])
    
    if not nodes:
        fig.update_layout(
            title="No tree data available",
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            showlegend=False
        )
        return fig
    
    # Build NetworkX graph
    tree = nx.DiGraph()
    
    for node in nodes:
        tree.add_node(
            node["id"],
            label=node["label"],
            level=node["level"],
            is_retrieved=node["is_retrieved"]
        )
    
    for edge in edges:
        tree.add_edge(edge["source"], edge["target"])
    
    # Use hierarchical layout
    pos = _hierarchical_layout(tree)
    
    # Draw edges
    edge_x = []
    edge_y = []
    for source, target in tree.edges():
        x0, y0 = pos[source]
        x1, y1 = pos[target]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])
    
    fig.add_trace(
        go.Scatter(
            x=edge_x,
            y=edge_y,
            mode="lines",
            line=dict(width=1, color="rgba(200, 200, 200, 0.5)"),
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
    
    for node_id, attrs in tree.nodes(data=True):
        x, y = pos[node_id]
        node_x.append(x)
        node_y.append(y)
        node_labels.append(attrs.get("label", f"Node {node_id}"))
        
        # Color: green for retrieved, blue for normal
        color = "#10B981" if attrs.get("is_retrieved") else "#3B82F6"
        node_colors.append(color)
        
        # Match hover text from nodes
        node_info = next((n for n in nodes if n["id"] == node_id), None)
        if node_info:
            hover_texts.append(
                f"<b>{node_info['label']}</b><br>"
                f"Level: {node_info['level']}<br>"
                f"Children: {node_info['children_count']}<br>"
                f"Content: {node_info['content']}"
            )
        else:
            hover_texts.append(attrs.get("label", f"Node {node_id}"))
    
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
                size=12,
                color=node_colors,
                line=dict(width=2, color="white"),
                opacity=0.8
            ),
            showlegend=False
        )
    )
    
    fig.update_layout(
        title="Document Tree Structure",
        margin=dict(l=20, r=20, t=40, b=20),
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        plot_bgcolor="rgba(240, 240, 240, 0.5)",
        hovermode="closest",
        height=600
    )
    
    return fig


def _hierarchical_layout(graph: nx.DiGraph) -> Dict[int, tuple]:
    """
    Compute hierarchical (level-based) layout for tree.
    
    :param graph: NetworkX DiGraph
    :return: Dictionary mapping node IDs to (x, y) positions
    """
    pos = {}
    
    # Get hierarchy levels
    levels = {}
    root_nodes = [n for n in graph.nodes() if graph.in_degree(n) == 0]
    
    visited = set()
    
    def _assign_level(node, level):
        if node in visited:
            return
        visited.add(node)
        levels[node] = level
        for child in graph.successors(node):
            _assign_level(child, level + 1)
    
    for root in root_nodes:
        _assign_level(root, 0)
    
    # Group nodes by level
    level_nodes = {}
    for node, level in levels.items():
        if level not in level_nodes:
            level_nodes[level] = []
        level_nodes[level].append(node)
    
    # Assign positions
    max_level = max(levels.values()) if levels else 0
    max_width = max(len(nodes) for nodes in level_nodes.values()) if level_nodes else 1
    
    for level, nodes_in_level in level_nodes.items():
        y = (max_level - level) * 2  # Vertical spacing
        
        for i, node in enumerate(nodes_in_level):
            x = (i - len(nodes_in_level) / 2) * 3  # Horizontal spacing
            pos[node] = (x, y)
    
    # If no levels assigned, use spring layout
    if not pos:
        pos = nx.spring_layout(graph, seed=42)
    
    return pos


def get_tree_table_data(tree_data: Dict[str, Any]) -> List[List[str]]:
    """
    Convert tree data to table format for Gradio DataFrame.
    
    :param tree_data: Tree snapshot data
    :return: List of rows for table display
    """
    rows = []
    for node in tree_data.get("nodes", []):
        retrieved_status = "✓ Retrieved" if node["is_retrieved"] else "-"
        rows.append([
            str(node["id"]),
            node["label"],
            str(node["level"]),
            str(node["children_count"]),
            node["content"],
            retrieved_status
        ])
    return rows
