import sys
import os

# Add project root to path
sys.path.append(r"d:\LuanVan\BookRAG")

from Core.Index.Tree import DocumentTree, TreeNode, NodeType
from Core.pipelines.vdb_index import enrich_node_content

def test_enrichment():
    # Mock DocumentTree and Nodes
    class MockCfg:
        save_path = "."
    
    meta_dict = {"file_name": "test.pdf", "file_path": "test.pdf"}
    tree = DocumentTree(meta_dict=meta_dict, cfg=MockCfg())
    
    # Root -> Chapter 1 -> Section 1.1 -> Text 1
    root = tree.root_node
    
    chap1 = TreeNode({"content": "Chapter 1: Basic AI"})
    chap1.type = NodeType.TITLE
    tree.add_node(chap1)
    root.add_child(chap1)
    
    sec1 = TreeNode({"content": "Section 1.1: Neural Networks"})
    sec1.type = NodeType.TITLE
    sec1.summary = "This section discusses the basics of neurons and layers."
    tree.add_node(sec1)
    chap1.add_child(sec1)
    
    text1 = TreeNode({"content": "Backpropagation is a key algorithm."})
    text1.type = NodeType.TEXT
    tree.add_node(text1)
    sec1.add_child(text1)
    
    # Test enrichment for text1
    enriched = enrich_node_content(text1, tree)
    print("--- Enriched Content for Text 1 ---")
    print(enriched)
    print("-" * 35)
    
    expected_structure = "Chapter 1: Basic AI > Section 1.1: Neural Networks"
    expected_context = "This section discusses the basics of neurons and layers."
    
    assert expected_structure in enriched
    assert expected_context in enriched
    print("Test Passed: Structure and Context found in enriched content.")

if __name__ == "__main__":
    try:
        test_enrichment()
    except Exception as e:
        print(f"Test Failed: {e}")
        import traceback
        traceback.print_exc()
