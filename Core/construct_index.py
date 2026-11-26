import os
import logging
import time
import json
import pandas as pd
from pathlib import Path

from Core.configs.vdb_config import VDBConfig

log = logging.getLogger(__name__)

from Core.Index.GBCIndex import GBC
from Core.configs.system_config import SystemConfig
from Core.pipelines.doc_tree_builder import build_tree_from_pdf
from Core.pipelines.kg_builder import build_knowledge_graph
from Core.pipelines.vdb_index import (
    build_other_vdb_index,
    build_vdb_index,
    compute_mm_embedding,
    compute_mm_embedding_question,
)
from Core.pipelines.extract_only import extract_pdf_content
from Core.provider.TokenTracker import TokenTracker
from Core.utils.file_utils import save_indexing_stats


# ============== Helper Functions for PDF Processing Status Tracking ==============

def get_vdb_status_file(save_path: str) -> str:
    """Get the path to the VDB processing status file."""
    return os.path.join(save_path, "vdb_processing_status.json")


def load_processed_pdfs(save_path: str) -> dict:
    """
    Load the list of processed PDFs from the tracking file.
    
    Returns a dict with format:
    {
        "processed_pdfs": [{"pdf_path": "...", "vdb_dir": "...", "timestamp": "..."}],
        "failed_pdfs": [{"pdf_path": "...", "error": "...", "timestamp": "..."}]
    }
    """
    status_file = get_vdb_status_file(save_path)
    if os.path.exists(status_file):
        try:
            with open(status_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            log.warning(f"Failed to load VDB status file: {e}. Starting fresh.")
    
    return {
        "processed_pdfs": [],
        "failed_pdfs": [],
        "last_updated": None
    }


def save_processed_pdfs(save_path: str, status_data: dict) -> None:
    """Save the VDB processing status to a tracking file."""
    status_file = get_vdb_status_file(save_path)
    try:
        os.makedirs(os.path.dirname(status_file), exist_ok=True)
        status_data["last_updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(status_file, "w", encoding="utf-8") as f:
            json.dump(status_data, f, indent=2, ensure_ascii=False)
        log.info(f"VDB processing status saved to: {status_file}")
    except Exception as e:
        log.error(f"Failed to save VDB processing status: {e}")


def is_pdf_processed(save_path: str, vdb_dir: str) -> bool:
    """Check if a PDF has already been processed based on VDB directory."""
    status_data = load_processed_pdfs(save_path)
    for pdf_record in status_data.get("processed_pdfs", []):
        if pdf_record.get("vdb_dir") == vdb_dir:
            return True
    return False


def mark_pdf_as_processed(save_path: str, pdf_path: str, vdb_dir: str) -> None:
    """Mark a PDF as successfully processed."""
    status_data = load_processed_pdfs(save_path)
    # Check if already in processed list to avoid duplicates
    for pdf_record in status_data.get("processed_pdfs", []):
        if pdf_record.get("vdb_dir") == vdb_dir:
            return  # Already recorded
    
    status_data["processed_pdfs"].append({
        "pdf_path": pdf_path,
        "vdb_dir": vdb_dir,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
    })
    save_processed_pdfs(save_path, status_data)


def mark_pdf_as_failed(save_path: str, pdf_path: str, error: str) -> None:
    """Mark a PDF as failed processing."""
    status_data = load_processed_pdfs(save_path)
    status_data["failed_pdfs"].append({
        "pdf_path": pdf_path,
        "error": error,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
    })
    save_processed_pdfs(save_path, status_data)


def print_vdb_processing_status(save_path: str) -> None:
    """Print the VDB processing status to console."""
    status_data = load_processed_pdfs(save_path)
    
    print("\n" + "="*80)
    print("VDB PROCESSING STATUS")
    print("="*80)
    
    processed = status_data.get("processed_pdfs", [])
    failed = status_data.get("failed_pdfs", [])
    last_updated = status_data.get("last_updated", "Never")
    
    print(f"\nLast Updated: {last_updated}")
    print(f"\n✓ Processed: {len(processed)} PDF(s)")
    for i, record in enumerate(processed, 1):
        print(f"  {i}. {record.get('pdf_path', 'Unknown')}")
        print(f"     VDB Dir: {record.get('vdb_dir', 'Unknown')}")
        print(f"     Time: {record.get('timestamp', 'Unknown')}")
    
    print(f"\n✗ Failed: {len(failed)} PDF(s)")
    for i, record in enumerate(failed, 1):
        print(f"  {i}. {record.get('pdf_path', 'Unknown')}")
        print(f"     Error: {record.get('error', 'Unknown')}")
        print(f"     Time: {record.get('timestamp', 'Unknown')}")
    
    print("="*80 + "\n")





def construct_GBC_index(cfg: SystemConfig, tree_only: bool = False, graph_only: bool = False):
    """
    Construct the GBC index from the document tree and knowledge graph.

    :param cfg: Configuration object containing settings for the index construction.
    :return: A tuple containing the DocumentTree and Graph objects.
    """
    log.info("Starting GBC index construction...")

    token_tracker = TokenTracker.get_instance()
    token_tracker.reset()

    # This dictionary will hold all stats for the CURRENT run
    current_run_stats = {}

    # --- Measure Tree Building ---
    tree_start_time = time.time()
    tree_index = build_tree_from_pdf(cfg)
    tree_duration = time.time() - tree_start_time
    log.info(f"Document tree constructed in {tree_duration:.2f} seconds.")
    current_run_stats["build_tree_time"] = round(tree_duration, 2)

    if tree_only:
        log.info("Only build tree index. Finished.")
        # Add final token usage to our stats dictionary
        current_run_stats["token_stage_history"] = token_tracker.stage_history

        # Save all collected stats and exit
        save_indexing_stats(save_path=cfg.save_path, new_stats=current_run_stats)
        return

    # --- Measure Knowledge Graph Building ---
    kg_start_time = time.time()
    graph_index = build_knowledge_graph(tree_index, cfg)

    kg_duration = time.time() - kg_start_time
    log.info(f"Knowledge graph constructed and saved in {kg_duration:.2f} seconds.")
    
    if graph_only:
        log.info("Only build graph index. Finished.")
        graph_index.save_graph()
        return
    
    # The 'kg_extraction' stage is recorded inside build_knowledge_graph
    gbc_index = GBC(config=cfg, graph_index=graph_index, TreeIndex=tree_index)
    gbc_index.save_gbc_index()

    current_run_stats["build_kg_time"] = round(kg_duration, 2)

    # --- Finalize and Save All Stats for the Full Run ---
    log.info("Full GBC index construction finished. Saving final stats...")
    current_run_stats["token_stage_history"] = token_tracker.stage_history

    save_indexing_stats(save_path=cfg.save_path, new_stats=current_run_stats)

    # rebuild vdb with status tracking
    try:
        gbc_index.rebuild_vdb()
        # Mark as successfully processed
        vdb_dir = os.path.join(cfg.save_path, "vdb") if not hasattr(cfg.vdb, 'vdb_dir_name') else cfg.vdb.vdb_dir_name
        mark_pdf_as_processed(cfg.save_path, cfg.pdf_path, vdb_dir)
        log.info(f"✓ Successfully processed: {cfg.pdf_path}")
    except Exception as e:
        log.error(f"✗ Failed to rebuild VDB for {cfg.pdf_path}: {str(e)}")
        vdb_dir = os.path.join(cfg.save_path, "vdb") if not hasattr(cfg.vdb, 'vdb_dir_name') else cfg.vdb.vdb_dir_name
        mark_pdf_as_failed(cfg.save_path, cfg.pdf_path, str(e))
        raise

def extract_only(cfg: SystemConfig):
    """
    Only run the PDF extraction (phân giải) step.
    """
    log.info(f"Running extraction-only for {cfg.pdf_path}")
    extract_pdf_content(cfg)
    log.info("Extraction step finished.")

def rebuild_graph_vdb(cfg: SystemConfig):
    gbc_index = GBC.load_gbc_index(cfg)
    gbc_index.rebuild_vdb()
    log.info("Rebuilt graph VDB successfully.")


def construct_vdb(cfg: SystemConfig):
    token_tracker = TokenTracker.get_instance()
    token_tracker.reset()

    log.info("Starting vector database construction...")

    if cfg.index_type in ["vanilla", "bm25", "raptor"]:
        log.info(f"Index type is {cfg.index_type}. Start building other vdb index...")
        build_other_vdb_index(cfg)
        return

    current_run_stats = {}

    tree_start_time = time.time()
    tree_index = build_tree_from_pdf(cfg)
    tree_duration = time.time() - tree_start_time
    log.info(f"Document tree constructed in {tree_duration:.2f} seconds.")
    current_run_stats["build_tree_time"] = round(tree_duration, 2)

    log.info("Document tree constructed successfully for vector database.")

    current_run_stats["token_stage_history"] = token_tracker.stage_history

    # Save all collected stats and exit
    save_indexing_stats(save_path=cfg.save_path, new_stats=current_run_stats)

    vdb_cfg: VDBConfig = cfg.vdb
    if cfg.save_path not in vdb_cfg.vdb_dir_name:
        vdb_cfg.vdb_dir_name = os.path.join(cfg.save_path, vdb_cfg.vdb_dir_name)
    log.info(f"Vector database path set to: {vdb_cfg.vdb_dir_name}")

    # === Enhanced Skip Logic with Status Tracking ===
    if os.path.exists(vdb_cfg.vdb_dir_name) and not vdb_cfg.force_rebuild:
        log.info(f"Vector database path already exists: {vdb_cfg.vdb_dir_name}. Skip")
        # Mark as processed in tracking file
        mark_pdf_as_processed(cfg.save_path, cfg.pdf_path, vdb_cfg.vdb_dir_name)
        return

    if vdb_cfg.force_rebuild and os.path.exists(vdb_cfg.vdb_dir_name):
        log.info(
            f"Vector database path already exists: {vdb_cfg.vdb_dir_name}. Remove and rebuild"
        )
        import shutil

        shutil.rmtree(vdb_cfg.vdb_dir_name)

    os.makedirs(os.path.dirname(vdb_cfg.vdb_dir_name), exist_ok=True)

    vbd_start_time = time.time()
    try:
        build_vdb_index(tree_index, vdb_cfg)
        vdb_duration = time.time() - vbd_start_time
        log.info(f"Vector database constructed in {vdb_duration:.2f} seconds.")

        current_run_stats["build_vdb_time"] = round(vdb_duration, 2)

        # Save all collected stats and exit
        save_indexing_stats(save_path=cfg.save_path, new_stats=current_run_stats)
        
        # Mark as successfully processed
        mark_pdf_as_processed(cfg.save_path, cfg.pdf_path, vdb_cfg.vdb_dir_name)
        log.info(f"✓ Successfully processed: {cfg.pdf_path}")
    except Exception as e:
        log.error(f"✗ Failed to build VDB for {cfg.pdf_path}: {str(e)}")
        mark_pdf_as_failed(cfg.save_path, cfg.pdf_path, str(e))
        raise


def compute_mm_reranker(cfg: SystemConfig, group: pd.DataFrame):

    tree_index = build_tree_from_pdf(cfg)

    compute_mm_embedding(cfg, tree_index)
    
    compute_mm_embedding_question(cfg, group)


if __name__ == "__main__":
    print("test")

    # parser = argparse.ArgumentParser(description="Extract text content from PDF files.")
    # parser.add_argument(
    #     "--config_path",
    #     type=str,
    #     default="/home/wangshu/multimodal/GBC-RAG/config/gbc.yaml",
    #     help="Path to the configuration file.",
    # )

    # args = parser.parse_args()

    # cfg = load_system_config(args.config_path)

    # if not os.path.exists(cfg.save_path):
    #     os.makedirs(cfg.save_path)
    #     log.info(f"Created directory: {cfg.save_path}")
    # else:
    #     log.info(f"Directory already exists: {cfg.save_path}")

    # construct_vdb(cfg)

    # gbc_index = construct_GBC_index(cfg)
    # log.info("GBC index construction completed successfully.")
