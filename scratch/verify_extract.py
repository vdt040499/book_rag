import os
import sys
import logging
from pathlib import Path
import json

# Add project root to sys.path
project_root = r"d:\LuanVan\BookRAG"
if project_root not in sys.path:
    sys.path.append(project_root)

from Core.provider.extract_pdf_info import parse_doc, merge_middle_content

# Setup logging to console
logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')
log = logging.getLogger(__name__)

def verify_extraction():
    # Configuration
    pdf_path = Path(r"d:\LuanVan\BookRAG\BOOKRAG_VLDB_2026_full.pdf")
    output_base_dir = r"d:\LuanVan\BookRAG\outputs\verification_test"
    method = "text" # Use text mode to avoid symlink/VLM issues on Windows
    backend = "pipeline"
    
    if not pdf_path.exists():
        log.error(f"Sample PDF not found at {pdf_path}")
        return

    log.info(f"Starting verification extract for: {pdf_path.name}")
    log.info(f"Method: {method}, Backend: {backend}")
    
    try:
        # Step 1: Parse Doc
        # This will create outputs/verification_test/text/...
        middle_json, content_list = parse_doc(
            pdf_path=pdf_path,
            output_dir=output_base_dir,
            lang="en",
            backend=backend,
            method=method
        )
        
        log.info("✓ parse_doc completed successfully.")
        
        # Step 2: Merge Content (similar to what happens in the real pipeline)
        save_dir = os.path.join(output_base_dir, method)
        merged_list = merge_middle_content(
            middle_json=middle_json,
            content_list=content_list,
            parse_dir=os.path.join(output_base_dir, method),
            save_dir=save_dir,
            file_name=pdf_path.stem
        )
        
        log.info(f"✓ merge_middle_content completed. Items: {len(merged_list)}")
        
        # Step 3: Validate output file
        expected_json_path = os.path.join(save_dir, f"{pdf_path.stem}_merged_content.json")
        if os.path.exists(expected_json_path):
            log.info(f"✓ Output file found: {expected_json_path}")
            
            # Print a small snippet of the output for verification
            with open(expected_json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                if len(data) > 0:
                    log.info("--- Output Sample (First 2 items) ---")
                    print(json.dumps(data[:2], indent=2, ensure_ascii=False))
        else:
            log.error(f"✗ Output file NOT found at {expected_json_path}")

    except Exception as e:
        log.error(f"✗ Extraction failed: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    verify_extraction()
