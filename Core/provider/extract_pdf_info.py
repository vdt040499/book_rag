# Copyright (c) Opendatalab. All rights reserved.
import copy
import json
import os
import platform
from pathlib import Path
import logging

import psutil

# os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from mineru.cli.common import read_fn

try:
    from mineru.cli.common import convert_pdf_bytes_to_bytes_by_pypdfium2
except ImportError:
    # MinerU>=3 renamed this helper.
    from mineru.cli.common import rewrite_pdf_bytes_with_pdfium as convert_pdf_bytes_to_bytes_by_pypdfium2
from mineru.data.data_reader_writer import FileBasedDataWriter
from mineru.utils.enum_class import MakeMode
from mineru.backend.vlm.vlm_analyze import doc_analyze as vlm_doc_analyze
from mineru.utils.draw_bbox import draw_layout_bbox
from mineru.backend.vlm.vlm_middle_json_mkcontent import union_make as vlm_union_make

log = logging.getLogger(__name__)


def _default_windows_vlm_batch_size() -> int:
    """Pick a conservative default based on host RAM to avoid WinError 1455."""
    try:
        total_ram_gb = psutil.virtual_memory().total / (1024**3)
    except Exception:
        return 1

    if total_ram_gb <= 16.5:
        return 1
    if total_ram_gb <= 32.5:
        return 2
    return 4


def prepare_result_dir(output_dir, parse_method):
    """
    Prepare the output environment by creating necessary directories for images and markdown files.
    """
    local_md_dir = str(os.path.join(output_dir, parse_method))
    local_image_dir = os.path.join(str(local_md_dir), "images")
    os.makedirs(local_image_dir, exist_ok=True)
    os.makedirs(local_md_dir, exist_ok=True)
    return local_image_dir, local_md_dir


def do_parse(
    output_dir,  # Output directory for storing parsing results
    pdf_file_name: str,  # Name of the PDF file to be parsed
    pdf_bytes: bytes,  # Bytes of the PDF file to be parsed
    p_lang: str,  # Language for the PDF, default is 'ch' (Chinese)
    backend="pipeline",  # The backend for parsing PDF, default is 'pipeline'
    parse_method="auto",  # The method for parsing PDF, default is 'auto'
    p_formula_enable=True,  # Enable formula parsing
    p_table_enable=True,  # Enable table parsing
    server_url=None,  # Server URL for vlm-sglang-client backend
):
    local_image_dir, local_md_dir = prepare_result_dir(output_dir, parse_method)
    new_pdf_bytes = convert_pdf_bytes_to_bytes_by_pypdfium2(pdf_bytes)
    image_writer, md_writer = FileBasedDataWriter(local_image_dir), FileBasedDataWriter(
        local_md_dir
    )
    image_dir = str(os.path.basename(local_image_dir))

    if backend == "pipeline":
        from mineru.backend.pipeline.pipeline_analyze import (
            doc_analyze_streaming as pipeline_doc_analyze,
        )
        from mineru.backend.pipeline.pipeline_middle_json_mkcontent import (
            union_make as pipeline_union_make,
        )
        from mineru.backend.pipeline.model_json_to_middle_json import (
            result_to_middle_json as pipeline_result_to_middle_json,
        )

        pipeline_results = {}

        def on_doc_ready(doc_index, model_list, middle_json, ocr_enable):
            pipeline_results["model_list"] = model_list
            pipeline_results["middle_json"] = middle_json
            pipeline_results["ocr_enable"] = ocr_enable 

        pipeline_doc_analyze(
            [new_pdf_bytes],
            [image_writer],
            [p_lang],
            on_doc_ready,
            parse_method=parse_method,
            formula_enable=p_formula_enable,
            table_enable=p_table_enable,
        )

        middle_json = pipeline_results["middle_json"]
        model_list = pipeline_results["model_list"]
        _ocr_enable = pipeline_results["ocr_enable"]

        pdf_info = middle_json["pdf_info"]
        md_content_str = pipeline_union_make(pdf_info, MakeMode.MM_MD, image_dir)
        content_list = pipeline_union_make(pdf_info, MakeMode.CONTENT_LIST, image_dir)

    else:
        if backend.startswith("vlm-"):
            backend = backend[4:]
        if backend == "sglang-client":
            backend = "http-client"
        vlm_kwargs = {
            "image_writer": image_writer,
            "backend": backend,
            "server_url": server_url,
            "lang": p_lang,
            "parse_method": parse_method,
        }
        # MinerU auto-selects large batch sizes on high-VRAM GPUs; on Windows
        # this can overflow virtual memory (os error 1455), especially with
        # multiple workers. Keep defaults RAM-aware and conservative.
        env_batch_size = os.getenv("MINERU_VLM_BATCH_SIZE", "").strip()
        if env_batch_size.isdigit():
            vlm_kwargs["batch_size"] = max(1, int(env_batch_size))
        elif platform.system() == "Windows":
            vlm_kwargs["batch_size"] = _default_windows_vlm_batch_size()

        middle_json, infer_result = vlm_doc_analyze(
            new_pdf_bytes,
            **vlm_kwargs,
        )
        pdf_info = middle_json["pdf_info"]

        md_content_str = vlm_union_make(pdf_info, MakeMode.MM_MD, image_dir)
        content_list = vlm_union_make(pdf_info, MakeMode.CONTENT_LIST, image_dir)

        # Fix: infer_result may contain lists, so convert to strings and flatten
        if isinstance(infer_result, list) and len(infer_result) > 0 and isinstance(infer_result[0], list):
            # Flatten nested lists and convert to strings
            model_output_parts = []
            for item in infer_result:
                if isinstance(item, list):
                    model_output_parts.extend(str(x) for x in item)
                else:
                    model_output_parts.append(str(item))
            model_output = ("\n" + "-" * 50 + "\n").join(model_output_parts)
        else:
            # Standard case: list of strings
            model_output = ("\n" + "-" * 50 + "\n").join(str(x) for x in infer_result)
        
        md_writer.write_string(
            f"{pdf_file_name}_model_output.txt",
            model_output,
        )

    md_writer.write_string(
        f"{pdf_file_name}.md",
        md_content_str,
    )

    md_writer.write_string(
        f"{pdf_file_name}_content_list.json",
        json.dumps(content_list, ensure_ascii=False, indent=4),
    )

    md_writer.write_string(
        f"{pdf_file_name}_middle.json",
        json.dumps(middle_json, ensure_ascii=False, indent=4),
    )

    draw_layout_bbox(pdf_info, pdf_bytes, local_md_dir, f"{pdf_file_name}_layout.pdf")

    log.info(f"PDF parsing completed. Output saved to {local_md_dir}")
    return middle_json, content_list


def parse_doc(
    pdf_path: Path,
    output_dir,
    lang="en",
    backend="pipeline",
    method="auto",
    server_url=None,
):
    """
    Parameter description:
    pdf_path: Path to the PDF file to be parsed.
    output_dir: Output directory for storing parsing results.
    lang: Language option, default is 'en', optional values include['ch', 'ch_server', 'ch_lite', 'en', 'vi', 'korean', 'japan', 'chinese_cht', 'ta', 'te', 'ka']。
        Input the languages in the pdf (if known) to improve OCR accuracy.  Optional.
        Adapted for both 'pipeline' and 'vlm' backends.
    backend: the backend for parsing pdf:
        pipeline: More general.
        vlm-transformers: More general.
        vlm-sglang-engine: Faster(engine).
        vlm-sglang-client: Faster(client).
        without method specified, pipeline will be used by default.
    method: the method for parsing pdf:
        auto: Automatically determine the method based on the file type.
        txt: Use text extraction method.
        ocr: Use OCR method for image-based PDFs.
        Without method specified, 'auto' will be used by default.
        Adapted only for the case where the backend is set to "pipeline".
    server_url: When the backend is `sglang-client`, you need to specify the server_url, for example:`http://127.0.0.1:30000`
    """
    try:
        file_name = str(Path(pdf_path).stem)
        pdf_bytes = read_fn(pdf_path)
        return do_parse(
            output_dir=output_dir,
            pdf_file_name=file_name,
            pdf_bytes=pdf_bytes,
            p_lang=lang,
            backend=backend,
            parse_method=method,
            server_url=server_url,
        )
    except Exception as e:
        log.error(f"Error parsing {pdf_path}: {e}")
        raise e


def merge_middle_content(
    middle_json, content_list, parse_dir, save_dir=None, file_name=None
):
    """Merge middle JSON content with corresponding content list.

    Args:
        middle_json (dict): The middle JSON object containing PDF information.
        content_list (list): The list of content extracted from the PDF.
        save_dir (str, optional): The directory to save the merged content. Defaults to None.
        file_name (str, optional): The name of the file to save the merged content. Defaults to None.

    Returns:
        list: A list of merged PDF information.
    """
    pdf_info = middle_json["pdf_info"]
    middle_json_para_list = []
    page_para_indices = {}

    for page_idx, info in enumerate(pdf_info):
        para_blocks = info.get("para_blocks", [])
        for para_block in para_blocks:
            block_copy = copy.deepcopy(para_block)
            block_copy.setdefault("page_idx", page_idx)
            current_idx = len(middle_json_para_list)
            middle_json_para_list.append(block_copy)
            page_para_indices.setdefault(page_idx, []).append(current_idx)

    has_mismatch = len(middle_json_para_list) != len(content_list)
    if has_mismatch:
        log.warning(
            "middle_json/content_list length mismatch (%s vs %s). Falling back to tolerant alignment.",
            len(middle_json_para_list),
            len(content_list),
        )

    used_para_indices = set()
    page_cursor = {page_idx: 0 for page_idx in page_para_indices}
    global_cursor = 0

    def _pick_para_block(content: dict):
        nonlocal global_cursor

        # Prefer same-page block first to preserve local ordering.
        page_idx = content.get("page_idx")
        if isinstance(page_idx, int) and page_idx in page_para_indices:
            indices = page_para_indices[page_idx]
            cursor = page_cursor.get(page_idx, 0)
            while cursor < len(indices):
                para_idx = indices[cursor]
                cursor += 1
                if para_idx not in used_para_indices:
                    used_para_indices.add(para_idx)
                    page_cursor[page_idx] = cursor
                    return middle_json_para_list[para_idx]
            page_cursor[page_idx] = cursor

        # Fallback: next unused global block.
        while global_cursor < len(middle_json_para_list):
            para_idx = global_cursor
            global_cursor += 1
            if para_idx not in used_para_indices:
                used_para_indices.add(para_idx)
                return middle_json_para_list[para_idx]

        # Final fallback when content has no corresponding middle_json block.
        return {
            "type": content.get("type", "unknown"),
            "bbox": content.get("bbox", []),
            "index": content.get("pdf_id", -1),
            "page_idx": content.get("page_idx", -1),
            "generated": True,
        }

    res_pdf_info_list = []
    for i in range(len(content_list)):
        res_pdf_info = copy.deepcopy(content_list[i])
        para_block = _pick_para_block(res_pdf_info)
        res_pdf_info["middle_json"] = copy.deepcopy(para_block)
        if "img_path" in res_pdf_info:
            res_pdf_info["img_path"] = os.path.join(parse_dir, res_pdf_info["img_path"])
            if not os.path.exists(res_pdf_info["img_path"]):
                log.error(f"Image path does not exist: {res_pdf_info['img_path']}")
        res_pdf_info_list.append(res_pdf_info)

    log.info(f"Total {len(res_pdf_info_list)} items merged.")

    save_path = (
        os.path.join(save_dir, f"{file_name}_merged_content.json") if save_dir else None
    )
    if save_path:
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(res_pdf_info_list, f, ensure_ascii=False, indent=4)
        log.info(f"Merged content saved to {save_path}")
    else:
        log.info("Merged content not saved, no save_dir provided.")

    return res_pdf_info_list


def batch_process_pdfs(
    input_pdf_dir,
    output_dir,
    lang="en",
    backend="pipeline",
    method="auto",
    server_url=None,
):
    """
    Batch process multiple PDF files and parse them.

    Args:
        pdf_path_list (list): List of paths to PDF files.
        output_dir (str): Output directory for storing parsing results.
        lang (str): Language option for OCR, default is 'en'.
        backend (str): Backend for parsing PDF, default is 'pipeline'.
        method (str): Method for parsing PDF, default is 'auto'.
        server_url (str, optional): Server URL for vlm-sglang-client backend.

    Returns:
        list: List of parsed results for each PDF file.
    """
    pdf_path_list = os.listdir(input_pdf_dir)
    pdf_path_list = [
        os.path.join(input_pdf_dir, pdf_path)
        for pdf_path in pdf_path_list
        if pdf_path.endswith(".pdf")
    ]
    print(f"Found {len(pdf_path_list)} PDF files in {input_pdf_dir}")
    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
        log.info(f"Created output directory: {output_dir}")
    results = []
    for pdf_path in pdf_path_list:
        file_name = str(Path(pdf_path).stem)
        log.info(f"Processing PDF: {file_name}")

        para_output_dir = os.path.join(output_dir, file_name)

        res_path = os.path.join(para_output_dir, f"{file_name}_merged_content.json")
        if os.path.exists(res_path):
            print(f"Skipping {pdf_path}, already processed.")
            continue

        try:
            # Parse the PDF document
            log.info(f"Parsing {pdf_path} with backend {backend} and method {method}")
            if not os.path.exists(para_output_dir):
                os.makedirs(para_output_dir, exist_ok=True)
                log.info(f"Created directory for parsed content: {para_output_dir}")
            middle_json, content_list = parse_doc(
                pdf_path=Path(pdf_path),
                output_dir=para_output_dir,
                lang=lang,
                backend=backend,
                method=method,
                server_url=server_url,
            )

            pdf_list = merge_middle_content(
                middle_json,
                content_list,
                parse_dir=os.path.join(para_output_dir, method),
                save_dir=para_output_dir,
                file_name=file_name,
            )
            results.append(pdf_list)
        except Exception as e:
            log.error(f"Error processing {pdf_path}: {e}")
            continue

    return results


if __name__ == "__main__":
    # test
    # backend = "vlm-sglang-client"  # or "vlm-transformers", "vlm-sglang-engine", "vlm-sglang-client", "pipeline"
    backend = "vlm-sglang-client"
    server_url = "http://127.0.0.1:30000" if backend == "vlm-sglang-client" else None

    method = "auto" if backend == "pipeline" else "vlm"

    # input_pdf_path = "/home/wangshu/multimodal/GBC-RAG/test/double_paper.pdf"
    # output_dir_path = "/home/wangshu/multimodal/GBC-RAG/test/mineru_output"
    input_pdf_path = "/home/wangshu/multimodal/GBC-RAG/test/test_code/mineru/tmp_cost/COSTCO_2021_10K.pdf"
    output_dir_path = "/home/wangshu/multimodal/GBC-RAG/test/test_code/mineru/tmp_cost"

    # Set the environment variable to use models from modelscope if you cannot download the model due to network issues.
    os.environ["MINERU_MODEL_SOURCE"] = "modelscope"

    """To enable VLM mode, change the backend to 'vlm-xxx'"""
    middle_json, content_list = parse_doc(
        input_pdf_path,
        output_dir_path,
        backend=backend,
        method=method,
        server_url=server_url,
    )  # more general.
    # parse_doc(doc_path_list, output_dir, backend="vlm-sglang-client", server_url="http://127.0.0.1:30000"）  # faster(client).

    file_name = str(Path(input_pdf_path).stem)
    save_dir = os.path.join(output_dir_path, method)
    debug = False  # Set to True to load from saved files for debugging.
    if debug:
        tmp_middle_json_path = os.path.join(save_dir, f"{file_name}_middle.json")
        tmp_content_list_path = os.path.join(save_dir, f"{file_name}_content_list.json")
        with open(tmp_middle_json_path, "r", encoding="utf-8") as f:
            middle_json = json.load(f)
        with open(tmp_content_list_path, "r", encoding="utf-8") as f:
            content_list = json.load(f)
        log.info(f"Loaded middle JSON and content list from {output_dir_path}")

    pdf_list = merge_middle_content(
        middle_json,
        content_list,
        parse_dir=os.path.join(output_dir_path, method),
        save_dir=save_dir,
        file_name=file_name,
    )  # merge middle json content with content list.
