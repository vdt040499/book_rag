#!/usr/bin/env python3
"""
Diagnostic script untuk PDF extraction issue
Test MinerU extraction independently
"""
import os
import sys
import logging

# Setup logging
logging.basicConfig(level=logging.DEBUG, format='[%(levelname)s] %(message)s')
log = logging.getLogger(__name__)

# Set environment variables BEFORE importing mineru
os.environ['MINERU_VLM_BATCH_SIZE'] = '1'  # Force batch size to avoid memory issues
log.info(f"Set MINERU_VLM_BATCH_SIZE=1 to avoid Windows memory issues")

from Core.provider.extract_pdf_info import parse_doc
from pathlib import Path

def test_extraction():
    """Test single PDF extraction"""
    
    pdf_path = r"D:\LuanVan\MMLongBench-Doc\data\documents\11-21-16-Updated-Post-Election-Release.pdf"
    output_dir = r"d:\LuanVan\BookRAG\test_extraction"
    
    if not os.path.exists(pdf_path):
        log.error(f"PDF not found: {pdf_path}")
        return False
    
    os.makedirs(output_dir, exist_ok=True)
    
    log.info(f"Testing extraction for: {Path(pdf_path).name}")
    log.info(f"Output dir: {output_dir}")
    log.info("=" * 80)
    
    try:
        log.info("Starting extraction with TEXT method (faster on Windows)...")
        middle_json, content_list = parse_doc(
            pdf_path,
            output_dir=output_dir,
            lang="en",
            backend="vlm-transformers",
            method="text",
            server_url=None
        )
        
        log.info(f"✅ Extraction successful!")
        log.info(f"   Content items: {len(content_list)}")
        log.info(f"   PDF pages: {len(middle_json.get('pdf_info', []))}")
        
        # Check for markdown file
        md_files = [f for f in os.listdir(output_dir) if f.endswith('.md')]
        log.info(f"   Markdown files created: {md_files}")
        
        return True
        
    except Exception as e:
        log.error(f"❌ Extraction failed: {str(e)}", exc_info=True)
        return False

if __name__ == "__main__":
    success = test_extraction()
    sys.exit(0 if success else 1)
