import os
import logging
from pathlib import Path
from Core.configs.system_config import SystemConfig
from Core.provider.extract_pdf_info import parse_doc, merge_middle_content

log = logging.getLogger(__name__)

def extract_pdf_content(cfg: SystemConfig, reforce: bool = False):
    """
    Extract content from PDF using MinerU (Magic-PDF) and save as Markdown and JSON.
    This is the stand-alone 'phân giải' step.
    """
    backend = cfg.mineru.backend
    server_url = cfg.mineru.server_url
    method = cfg.mineru.method
    base_file_name = Path(cfg.pdf_path).stem
    save_dir = os.path.join(cfg.save_path, method)
    tmp_save_path = os.path.join(save_dir, f"{base_file_name}_merged_content.json")

    if os.path.exists(tmp_save_path) and not reforce:
        log.info(f"Content already extracted at {tmp_save_path}. Skipping extraction.")
        return tmp_save_path

    log.info(f"Extracting content from {cfg.pdf_path} (Lang: {cfg.mineru.lang})...")
    os.makedirs(cfg.save_path, exist_ok=True)
    os.makedirs(save_dir, exist_ok=True)

    middle_json, content_list = parse_doc(
        cfg.pdf_path,
        output_dir=cfg.save_path,
        backend=backend,
        method=method,
        server_url=server_url,
        lang=cfg.mineru.lang,
    )

    pdf_list = merge_middle_content(
        middle_json,
        content_list,
        parse_dir=save_dir,
        save_dir=save_dir,
        file_name=base_file_name,
    )

    log.info(f"Extraction completed. Results saved in {save_dir}")
    return tmp_save_path
