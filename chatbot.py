import argparse
import json
import logging
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

from rich.logging import RichHandler

from Core.configs.system_config import SystemConfig, load_system_config
from Core.rag import create_rag_agent
from Core.utils.resource_loader import prepare_rag_dependencies


log = logging.getLogger("chatbot")


def setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(show_path=False)],
    )


def build_agent(cfg: SystemConfig):
    dependencies = prepare_rag_dependencies(cfg=cfg)
    rag_agent = create_rag_agent(
        strategy_config=cfg.rag.strategy_config,
        llm_config=cfg.llm,
        vlm_config=cfg.vlm,
        **dependencies,
    )
    return rag_agent, dependencies


def save_history(history, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_path = output_dir / f"chat_history_{ts}.json"
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)
    return save_path


def chat_loop(rag_agent, output_dir: Path) -> None:
    session_dir = output_dir / "chat_sessions" / datetime.now().strftime("%Y%m%d_%H%M%S")
    session_dir.mkdir(parents=True, exist_ok=True)

    history = []
    turn = 0

    print("\n=== BookRAG Chatbot (Document QA) ===")
    print("Type your question and press Enter.")
    print("Commands: /exit, /quit, /save, /help")

    while True:
        user_input = input("\nYou: ").strip()
        if not user_input:
            continue

        lower_cmd = user_input.lower()
        if lower_cmd in {"/exit", "/quit"}:
            break
        if lower_cmd == "/help":
            print("Commands: /exit, /quit, /save, /help")
            continue
        if lower_cmd == "/save":
            history_path = save_history(history, output_dir / "chat_history")
            print(f"History saved to: {history_path}")
            continue

        turn += 1
        turn_dir = session_dir / f"turn_{turn:03d}"
        turn_dir.mkdir(parents=True, exist_ok=True)

        try:
            answer, retrieved_node_ids = rag_agent.generation(user_input, turn_dir)
        except Exception as e:
            log.error(f"Generation failed at turn {turn}: {e}")
            continue

        print(f"\nBot: {answer}")
        if retrieved_node_ids:
            print(f"Retrieved nodes: {retrieved_node_ids}")

        history.append(
            {
                "turn": turn,
                "question": user_input,
                "answer": answer,
                "retrieved_node_ids": retrieved_node_ids,
                "turn_output_dir": str(turn_dir),
            }
        )

    if history:
        history_path = save_history(history, output_dir / "chat_history")
        print(f"\nSession ended. History saved to: {history_path}")
    else:
        print("\nSession ended. No messages to save.")


def launch_gradio(
    cfg: SystemConfig,
    rag_agent,
    dependencies: Dict[str, Any],
    ui_workers: int = 2,
    query_timeout_seconds: int = 18000,
) -> None:
    import gradio as gr

    output_dir = Path(cfg.save_path)
    session_dir = output_dir / "chat_sessions" / datetime.now().strftime("%Y%m%d_%H%M%S")
    session_dir.mkdir(parents=True, exist_ok=True)
    ui_workers = max(1, int(ui_workers))
    generation_pool = ThreadPoolExecutor(max_workers=ui_workers)

    def _respond(message, chat_pairs, raw_history, turn):
        if not message or not message.strip():
            return "", chat_pairs, chat_pairs, raw_history, turn

        turn = int(turn) + 1
        turn_dir = session_dir / f"turn_{turn:03d}"
        turn_dir.mkdir(parents=True, exist_ok=True)

        try:
            future = generation_pool.submit(rag_agent.generation, message.strip(), turn_dir)
            try:
                answer, retrieved_node_ids = future.result(timeout=query_timeout_seconds)
            except FuturesTimeoutError:
                future.cancel()
                timeout_msg = (
                    f"Query timeout after {query_timeout_seconds}s. "
                    "Please try a shorter question or reduce retrieval depth/top-k."
                )
                chat_pairs = chat_pairs + [
                    {"role": "user", "content": message.strip()},
                    {"role": "assistant", "content": timeout_msg},
                ]
                return "", chat_pairs, chat_pairs, raw_history, turn

            retrieved_node_ids = retrieved_node_ids or []

            chat_pairs = chat_pairs + [
                {"role": "user", "content": message.strip()},
                {"role": "assistant", "content": answer},
            ]
            raw_history = raw_history + [
                {
                    "turn": turn,
                    "question": message.strip(),
                    "answer": answer,
                    "retrieved_node_ids": retrieved_node_ids,
                    "turn_output_dir": str(turn_dir),
                }
            ]

            return "", chat_pairs, chat_pairs, raw_history, turn
        except Exception as e:
            log.exception(f"Gradio respond failed at turn {turn}: {e}")
            return "", chat_pairs, chat_pairs, raw_history, turn

    def _save(raw_history):
        save_path = save_history(raw_history, output_dir / "chat_history")
        return f"Saved: {save_path}"

    with gr.Blocks(title="BookRAG Chatbot") as demo:
        gr.Markdown("# BookRAG Chatbot")
        gr.Markdown(f"Strategy: **{cfg.rag.strategy_config.strategy}** | Index: **{cfg.save_path}**")

        chat_state = gr.State([])
        raw_state = gr.State([])
        turn_state = gr.State(0)

        with gr.Tab("Chat"):
            chatbot = gr.Chatbot(label="Conversation")
            query = gr.Textbox(label="Your question", placeholder="Ask about the document...")
            send_btn = gr.Button("Send", variant="primary")
            save_btn = gr.Button("Save History")
            save_status = gr.Textbox(label="Save status", interactive=False)

        send_btn.click(
            _respond,
            inputs=[query, chat_state, raw_state, turn_state],
            outputs=[query, chatbot, chat_state, raw_state, turn_state],
        )
        query.submit(
            _respond,
            inputs=[query, chat_state, raw_state, turn_state],
            outputs=[query, chatbot, chat_state, raw_state, turn_state],
        )
        save_btn.click(_save, inputs=[raw_state], outputs=[save_status])

    try:
        demo.queue(default_concurrency_limit=ui_workers)
        demo.launch()
    finally:
        generation_pool.shutdown(wait=False, cancel_futures=True)


def parse_args():
    parser = argparse.ArgumentParser(description="Interactive chatbot for BookRAG indexes.")
    parser.add_argument(
        "-c",
        "--config",
        required=True,
        help="Path to config YAML (can be base config or per-document run_config.yaml).",
    )
    parser.add_argument(
        "--doc_save_path",
        default=None,
        help="Optional override for cfg.save_path to point to one indexed document folder.",
    )
    parser.add_argument(
        "--query",
        default=None,
        help="Optional single-shot query. If omitted, run interactive chat mode.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logs.",
    )
    parser.add_argument(
        "--ui",
        action="store_true",
        help="Launch Gradio UI instead of terminal CLI chat.",
    )
    parser.add_argument(
        "--ui_workers",
        type=int,
        default=2,
        help="Max number of concurrent Gradio requests for the UI demo.",
    )
    parser.add_argument(
        "--query_timeout_seconds",
        type=int,
        default=180,
        help="Per-query timeout in seconds for UI requests.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    setup_logging(verbose=args.verbose)

    cfg = load_system_config(args.config)
    if args.doc_save_path:
        cfg.save_path = args.doc_save_path

    log.info(f"Using strategy: {cfg.rag.strategy_config.strategy}")
    log.info(f"Using index path: {cfg.save_path}")

    rag_agent, dependencies = build_agent(cfg)

    try:
        if args.query:
            output_dir = Path(cfg.save_path) / "chat_sessions" / datetime.now().strftime("%Y%m%d_%H%M%S")
            output_dir.mkdir(parents=True, exist_ok=True)
            turn_dir = output_dir / "turn_001"
            turn_dir.mkdir(parents=True, exist_ok=True)  # generation() saves retrieval_res.json here
            answer, retrieved_node_ids = rag_agent.generation(args.query, turn_dir)
            print(f"\nBot: {answer}")
            if retrieved_node_ids:
                print(f"Retrieved nodes: {retrieved_node_ids}")
        elif args.ui:
            launch_gradio(
                cfg,
                rag_agent,
                dependencies,
                ui_workers=args.ui_workers,
                query_timeout_seconds=args.query_timeout_seconds,
            )
        else:
            chat_loop(rag_agent, Path(cfg.save_path))
    finally:
        rag_agent.close()


if __name__ == "__main__":
    main()
