import os
import sys
from pathlib import Path

# Add project root to sys.path
project_root = str(Path(__file__).parent.parent)
if project_root not in sys.path:
    sys.path.append(project_root)

from Core.provider.extract_pdf_info import parse_doc
from Core.configs.system_config import load_system_config

def debug_mineru():
    pdf_path = r"D:\LuanVan\sach\12-tuyet-ky-ban-hang-brian-tracy.pdf"
    output_dir = r"d:\LuanVan\BookRAG\outputs\debug_test"
    
    print(f"Testing MinerU with pipeline backend on {pdf_path}")
    print(f"Output dir: {output_dir}")
    
    try:
        middle_json, content_list = parse_doc(
            pdf_path=Path(pdf_path),
            output_dir=output_dir,
            lang="vi",
            backend="pipeline",
            method="auto"
        )
        print("Success! parse_doc returned results.")
        print(f"Middle JSON keys: {middle_json.keys()}")
        print(f"Number of content items: {len(content_list)}")
        
        # Check if files exist
        save_dir = os.path.join(output_dir, "auto")
        print(f"Checking files in {save_dir}:")
        if os.path.exists(save_dir):
            print(f"Files: {os.listdir(save_dir)}")
        else:
            print("Directory 'auto' does not exist!")
            
    except Exception as e:
        print(f"Error during parse_doc: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    debug_mineru()
