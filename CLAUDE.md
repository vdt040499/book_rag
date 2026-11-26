# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

Python implementation of **BookRAG** (VLDB 2026): hierarchical, structure-aware RAG over complex PDF documents. PDFs are parsed with MinerU, organized into a document tree + knowledge graph ("GBC index"), then queried by an agentic retrieval pipeline. This fork (PolyBookRAG) adapts it for a course final project, including Vietnamese documents (`cfg/sach*`, `mineru.lang: vi`) and local models via Ollama.

## Commands

No requirements file; install MinerU per its upstream instructions first, then the remaining deps as needed.

All runs go through `main.py` with a **system config** (`-c`, from `config/`) and a **dataset config** (`-d`, from `cfg/` or `Scripts/cfg/`):

```bash
# Offline indexing (stages: extract | tree | graph | vdb | all | mm_reranker | rebuild_graph_vdb)
python main.py -c config/gbc.yaml -d cfg/sach.yaml index --stage all

# Online RAG inference over the dataset's questions
python main.py -c config/gbc.yaml -d cfg/sach.yaml rag

# Shard a dataset across processes
python main.py -c ... -d ... --num 1 --nsplit 2 index --stage graph

# Interactive chat against a built index
python chatbot.py -c config/gbc.yaml   # check chatbot.py argparse for exact flags

# Evaluation (LLM-based answer extraction; set Eval/utils/api.txt first)
PYTHONPATH=. python Eval/evaluation.py -d <dataset_config> --method <method_name>
```

`Scripts/example-*.sh` wrap these with `nohup` + log files and assume they are run from inside `Scripts/` (relative `../main.py`). `Scripts/prepare_small_dataset.py` builds small subsets for quick runs; `colab_run.ipynb` + `config/gbc_colab.yaml` are the Colab setup.

Tests: `python -m pip install -r requirements-dev.txt && python -m pytest -v` (run from repo root, same env as `main.py`; `test_extraction.py` is an ad hoc script, not part of the suite). Single test: `python -m pytest tests/test_vi_eval.py::test_score_answer_by_format -v`.

Vietnamese evaluation & ablation (C1–C3 flags under `polybook:` in the system config): see `docs/superpowers/specs/2026-11-26-vi-eval-ablation-design.md`. Pipeline: `python -m Scripts.vi_eval.run_ablation` → `python -m Scripts.vi_eval.report`.

## Architecture

- **Two phases**: `Core/construct_index.py` (offline, called by `main.py index`) and `Core/inference.py` (online, `main.py rag`). Indexing stages are resumable per document (status JSON files under the dataset `working_dir`).
- **Index** (`Core/Index/`): `Tree.py` (document hierarchy from MinerU layout + outline), `Graph.py` (KG of entities/relations linked to tree nodes), `GBCIndex.py` combines them.
- **Pipelines** (`Core/pipelines/`): one module per indexing step — `pdf_refiner` / `outline_extractor` / `doc_tree_builder` / `tree_node_builder` / `tree_node_summary` (tree), `kg_extractor` / `kg_refiner` / `kg_builder` (graph, incl. entity resolution), `vdb_index` (vector stores).
- **RAG strategies** (`Core/rag/`): selected by `rag.strategy_config.strategy` in the system config and built via `create_rag_agent`. `gbc_rag.py` is the BookRAG method (`gbc_plan` → `gbc_retrieval` → `gbc_answer`); `vanilla_rag`, `graph_rag`, `mm_rag`, `traverse_agent`, `gbc_vanilla_rag` are baselines.
- **Providers** (`Core/provider/`): LLM, VLM, embedding, reranker, vector DB, MinerU extraction, and `TokenTracker` for cost stats. Backends (ollama / openai-compatible "gpt" / local HF) are chosen in config.
- **Configs** (`Core/configs/`): dataclass-style loaders; `system_config.py` is the root. `config/gbc_wo_*.yaml` are the paper's ablations; `g-*.yaml`, `bm25`, `raptor`, `tree`, `graph`, `mm`, `vanilla` are baseline/variant configs.
- **Prompts** live in `Core/prompts/`, one file per component.

## Dataset format

Dataset JSON is a list of `{question, answer, doc_uuid, doc_path, ...}`. Dataset YAML sets `dataset_path`, `working_dir`, `dataset_name`. Preprocessing examples: `Scripts/preprocess/`.

## Gotchas

- Dataset YAMLs in `cfg/` contain **absolute local paths**; update them when moving machines or running on Colab.
- Configs hold API keys/endpoints; `main.py` redacts them in logs (`_redact_secrets`) — keep secrets out of committed configs.
- Embedding/reranker default to `device: "cuda:0"`; change for CPU/MPS runs.
- README's `bash Script/...` paths are typos for `Scripts/`.
- `main.py` defaults to `--num 2 --nsplit 2` (processes only the second half of a dataset); pass `--num 1 --nsplit 1` for a full run.
