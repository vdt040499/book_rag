from typing import Dict, Optional, Any, List, Union
from abc import ABC, abstractmethod
from openai import OpenAI
import ollama
import logging
from pydantic import BaseModel
from concurrent.futures import ThreadPoolExecutor, as_completed
from Core.Common.Memory import Memory
from Core.configs.llm_config import LLMConfig
from Core.utils.utils import get_max_output_tokens
from Core.provider.TokenTracker import TokenTracker
import time
import re
import os
import json

log = logging.getLogger(__name__)


def _is_rate_limit_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "error code: 429" in msg or "resource_exhausted" in msg or "quota exceeded" in msg


def _is_model_unavailable_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return (
        "error code: 404" in msg
        and (
            "model" in msg and "not_found" in msg
            or "no longer available" in msg
            or "update your code to use a newer model" in msg
        )
    )


def _extract_retry_seconds(exc: Exception) -> Optional[int]:
    msg = str(exc)
    # Matches: "Please retry in 49.02249494s"
    m = re.search(r"retry in\s+([0-9]+(?:\.[0-9]+)?)s", msg, flags=re.IGNORECASE)
    if m:
        return max(1, int(float(m.group(1))))

    # Matches Groq: "Please try again in 8.459999999s"
    m = re.search(r"try again in\s+([0-9]+(?:\.[0-9]+)?)s", msg, flags=re.IGNORECASE)
    if m:
        return max(1, int(float(m.group(1)) + 1))

    # Matches: "'retryDelay': '49s'"
    m = re.search(r"retryDelay['\"]?\s*:\s*['\"]?(\d+)s", msg, flags=re.IGNORECASE)
    if m:
        return max(1, int(m.group(1)))
    return None


def _extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    if not text:
        return None
    stripped = text.strip()
    try:
        return json.loads(stripped)
    except Exception:
        pass

    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", stripped, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        try:
            return json.loads(fenced.group(1))
        except Exception:
            pass

    first = stripped.find("{")
    last = stripped.rfind("}")
    if first != -1 and last != -1 and last > first:
        snippet = stripped[first : last + 1]
        try:
            return json.loads(snippet)
        except Exception:
            return None
    return None


def _normalize_payload_for_schema(payload: Dict[str, Any], schema: BaseModel) -> Dict[str, Any]:
    if not isinstance(payload, dict):
        return payload

    normalized = dict(payload)
    schema_fields = getattr(schema, "model_fields", {})

    # Common LLM drift for query classifier schemas.
    if "query_type" in schema_fields and "query_type" not in normalized:
        if "category" in normalized:
            normalized["query_type"] = normalized["category"]
        elif "type" in normalized:
            normalized["query_type"] = normalized["type"]

    # Common drift for global planner schema.
    if "filters" in schema_fields and "filters" not in normalized:
        if "scope" in normalized and isinstance(normalized["scope"], list):
            normalized["filters"] = normalized["scope"]

    return normalized


class BaseLLMController(ABC):
    @abstractmethod
    def _prepare_messages(
        self, prompt_or_memory: Union[str, Memory], images: Optional[List[str]] = None
    ) -> List[Dict[str, Any]]:
        """
        Prepares the message list in the format required by the specific API.
        This must be implemented by each subclass.
        """
        pass

    @abstractmethod
    def get_completion(self, prompt_or_memory: Union[str, Memory]) -> str:
        """Get completion from LLM."""
        pass

    @abstractmethod
    def get_json_completion(
        self,
        prompt_or_memory: Union[str, Memory],
        schema: BaseModel,
        images: Optional[List[str]] = None,
    ) -> dict:
        """Get structured JSON response from LLM using Pydantic schema."""
        pass


class OpenAIController(BaseLLMController):
    def __init__(
        self,
        llm_config: Optional[LLMConfig] = None,
    ):
        self.model = (
            llm_config.model_name
            if llm_config and hasattr(llm_config, "model_name")
            else "gpt-3.5-turbo"
        )
        self.max_tokens = (
            llm_config.max_tokens
            if llm_config and hasattr(llm_config, "max_tokens")
            else 4000
        )
        self.temperature = (
            llm_config.temperature
            if llm_config and hasattr(llm_config, "temperature")
            else 0.7
        )
        base_url = (
            llm_config.api_base
            if llm_config and hasattr(llm_config, "api_base")
            else None
        )
        self.frequency_penalty = (
            llm_config.frequency_penalty
            if llm_config and hasattr(llm_config, "frequency_penalty")
            else 0.0
        )
        self.presence_penalty = (
            llm_config.presence_penalty
            if llm_config and hasattr(llm_config, "presence_penalty")
            else 0.0
        )
        self.base_url = base_url or ""
        # Hosted providers that reject vLLM-style extras (chat_template_kwargs) and
        # json_schema "parse": Gemini and Groq. Use plain chat + json_object instead.
        _url = self.base_url.lower()
        _no_vllm_extras = (
            "generativelanguage.googleapis.com" in _url or "api.groq.com" in _url
        )
        self.supports_chat_template_kwargs = not _no_vllm_extras
        self.supports_penalty_fields = (
            "generativelanguage.googleapis.com" not in _url
        )
        self.supports_beta_parse = not _no_vllm_extras

        if base_url is not None:
            self.client = OpenAI(api_key=llm_config.api_key, base_url=base_url)
        else:
            self.client = OpenAI(api_key=llm_config.api_key)

    def _prepare_messages(
        self, prompt_or_memory: Union[str, Memory], add_system_prompt: bool = True
    ) -> List[Dict[str, Any]]:
        """Prepares messages for the OpenAI API format."""
        if isinstance(prompt_or_memory, Memory):
            res_dict = [msg.to_dict() for msg in prompt_or_memory.storage]
            return res_dict

        messages = []
        if add_system_prompt:
            messages.append(
                {"role": "system", "content": "You are a helpful assistant."}
            )
        messages.append({"role": "user", "content": prompt_or_memory})
        return messages

    def get_completion(
        self, prompt_or_memory: Union[str, Memory], json_response: bool = False
    ) -> str:
        messages = self._prepare_messages(prompt_or_memory)
        parameters = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": get_max_output_tokens(messages, self.max_tokens),
        }
        if self.supports_penalty_fields:
            parameters["frequency_penalty"] = self.frequency_penalty
            parameters["presence_penalty"] = self.presence_penalty
        if self.supports_chat_template_kwargs:
            parameters["extra_body"] = {
                "chat_template_kwargs": {"enable_thinking": False}
            }
        if json_response:
            parameters["response_format"] = {"type": "json_object"}
        response = self.client.chat.completions.create(**parameters)

        if response.usage:
            tracker = TokenTracker.get_instance()
            tracker.add_usage(
                prompt_tokens=response.usage.prompt_tokens,
                completion_tokens=response.usage.completion_tokens,
            )

        return response.choices[0].message.content

    def get_json_completion(
        self,
        prompt_or_memory: Union[str, Memory],
        schema: BaseModel,
        images: Optional[list] = None,
        think_mode: bool = False,
    ) -> dict:
        """
        Get structured JSON response from OpenAI using Pydantic schema.
        :param prompt: str
        :param schema: Pydantic BaseModel
        :param images: Optional[list] = None
        :return: dict
        """
        if isinstance(prompt_or_memory, Memory):
            # If it's a memory object, use its history.
            # We will attach images to the content of the *last* message.
            messages = [msg.to_dict() for msg in prompt_or_memory.storage]
            last_content = messages[-1]["content"]

            content_list = [{"type": "text", "text": last_content}]
            if images:
                for img_url in images:
                    content_list.append(
                        {"type": "image_url", "image_url": {"url": img_url}}
                    )
            messages[-1]["content"] = content_list

        else:  # It's a simple string prompt
            content_list = [{"type": "text", "text": prompt_or_memory}]
            if images:
                for img_url in images:
                    content_list.append(
                        {"type": "image_url", "image_url": {"url": img_url}}
                    )
            messages = [{"role": "user", "content": content_list}]

        parse_kwargs = {
            "temperature": self.temperature,
            "model": self.model,
            "messages": messages,
            "response_format": schema,
        }
        if self.supports_chat_template_kwargs:
            parse_kwargs["extra_body"] = {
                "chat_template_kwargs": {"enable_thinking": think_mode}
            }

        # Gemini OpenAI-compatible endpoint is faster and more stable with direct JSON mode.
        if not self.supports_beta_parse:
            fallback_completion = self.client.chat.completions.create(
                temperature=self.temperature,
                model=self.model,
                messages=messages,
                response_format={"type": "json_object"},
            )

            if fallback_completion.usage:
                tracker = TokenTracker.get_instance()
                tracker.add_usage(
                    prompt_tokens=fallback_completion.usage.prompt_tokens,
                    completion_tokens=fallback_completion.usage.completion_tokens,
                )

            fallback_content = fallback_completion.choices[0].message.content
            if not fallback_content:
                return {}
            parsed_payload = _extract_json_object(fallback_content)
            if parsed_payload is not None:
                parsed_payload = _normalize_payload_for_schema(parsed_payload, schema)
                return schema.model_validate(parsed_payload)
            return schema.model_validate_json(fallback_content)

        try:
            completion = self.client.beta.chat.completions.parse(**parse_kwargs)
        except Exception as e:
            # Fallback for OpenAI-compatible providers (e.g., Gemini) that do not support parse extras.
            log.warning(f"Falling back to JSON object completion due to parse error: {e}")
            fallback_completion = self.client.chat.completions.create(
                temperature=self.temperature,
                model=self.model,
                messages=messages,
                response_format={"type": "json_object"},
            )

            if fallback_completion.usage:
                tracker = TokenTracker.get_instance()
                tracker.add_usage(
                    prompt_tokens=fallback_completion.usage.prompt_tokens,
                    completion_tokens=fallback_completion.usage.completion_tokens,
                )

            fallback_content = fallback_completion.choices[0].message.content
            if not fallback_content:
                return {}
            parsed_payload = _extract_json_object(fallback_content)
            if parsed_payload is not None:
                parsed_payload = _normalize_payload_for_schema(parsed_payload, schema)
                return schema.model_validate(parsed_payload)
            return schema.model_validate_json(fallback_content)

        if completion.usage:
            tracker = TokenTracker.get_instance()
            tracker.add_usage(
                prompt_tokens=completion.usage.prompt_tokens,
                completion_tokens=completion.usage.completion_tokens,
            )

        message = completion.choices[0].message
        if hasattr(message, "parsed") and message.parsed:
            return message.parsed
        elif hasattr(message, "refusal") and message.refusal:
            return {"refusal": message.refusal}
        else:
            return {}


class OllamaController(BaseLLMController):
    def __init__(self, llm_config: Optional[LLMConfig] = None):
        self.model = (
            llm_config.model_name
            if llm_config and hasattr(llm_config, "model_name")
            else "llama3.1"
        )
        self.max_tokens = (
            llm_config.max_tokens
            if llm_config and hasattr(llm_config, "max_tokens")
            else 4000
        )
        self.temperature = (
            llm_config.temperature
            if llm_config and hasattr(llm_config, "temperature")
            else 0.7
        )
        self.frequency_penalty = (
            llm_config.frequency_penalty
            if llm_config and hasattr(llm_config, "frequency_penalty")
            else 0.0
        )
        self.presence_penalty = (
            llm_config.presence_penalty
            if llm_config and hasattr(llm_config, "presence_penalty")
            else 0.0
        )
        self.api_base = (
            llm_config.api_base
            if llm_config and hasattr(llm_config, "api_base")
            else None
        )
        self.api_key = (
            llm_config.api_key
            if llm_config and hasattr(llm_config, "api_key")
            else None
        )
        self.client = ollama.Client(host=self.api_base)

    def _prepare_messages(
        self, prompt_or_memory: Union[str, Memory], add_system_prompt: bool = True
    ) -> List[Dict[str, Any]]:
        """Prepares messages for the Ollama API format."""
        if isinstance(prompt_or_memory, Memory):
            return prompt_or_memory.get()

        messages = []
        if add_system_prompt:
            messages.append(
                {"role": "system", "content": "You are a helpful assistant."}
            )
        messages.append({"role": "user", "content": prompt_or_memory})
        return messages

    def get_completion(
        self, prompt_or_memory: Union[str, Memory], json_response: bool = False
    ) -> str:
        messages = self._prepare_messages(prompt_or_memory)
        response = self.client.chat(
            model=self.model,
            messages=messages,
            options={
                "temperature": self.temperature,
            },
            think=False,
        )

        if response:
            tracker = TokenTracker.get_instance()
            tracker.add_usage(
                prompt_tokens=response.get("prompt_eval_count", 0),
                completion_tokens=response.get("eval_count", 0),
            )

        return response["message"]["content"]

    def get_json_completion(
        self,
        prompt_or_memory: Union[str, Memory],
        schema: BaseModel,
        images: Optional[list] = None,
        think_mode: bool = False,
    ) -> dict:
        """
        Get structured JSON response from Ollama using Pydantic schema.
        :param prompt: str
        :param schema: Pydantic BaseModel
        :param images: Optional[list] = None
        :return: dict
        """
        messages = self._prepare_messages(prompt_or_memory)

        if images:
            # Ollama expects images at the top level of the message dictionary
            messages[-1]["images"] = images
        response = self.client.chat(
            model=self.model,
            messages=messages,
            format=schema.model_json_schema(),  # 关键：传递schema
            options={
                "temperature": self.temperature,
            },
        )

        if response:
            tracker = TokenTracker.get_instance()
            prompt_tokens = response.get("prompt_eval_count", 0)
            completion_tokens = response.get("eval_count", 0)
            try:
                prompt_tokens = int(prompt_tokens)
            except Exception as e:
                logging.error(f"Error converting prompt_tokens: {e}")
                prompt_tokens = 0

            try:
                completion_tokens = int(completion_tokens)
            except Exception as e:
                logging.error(f"Error converting completion_tokens: {e}")
                completion_tokens = 0
            tracker.add_usage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
            )

        return schema.model_validate_json(response["message"]["content"])


class LLM:
    """LLM-based controller for memory metadata generation"""

    def __init__(
        self,
        llm_config: Optional[LLMConfig] = None,
    ):
        if llm_config is None:
            raise ValueError("Config must be provided")
        if not isinstance(llm_config, LLMConfig):
            config = LLMConfig(**llm_config)
        else:
            config = llm_config
        self.config: LLMConfig = config
        self.max_workers = config.max_workers
        backend = config.backend
        if backend == "openai":
            self.llm = OpenAIController(llm_config=config)
        elif backend == "ollama":
            self.llm = OllamaController(llm_config=config)
        else:
            raise ValueError("Backend must be one of: 'openai', 'ollama'")

        self.fallback_llm = None
        if backend == "openai":
            fallback_model = os.getenv("BOOKRAG_FALLBACK_OLLAMA_MODEL", "gemma4:e4b")
            fallback_base = os.getenv("BOOKRAG_FALLBACK_OLLAMA_BASE", "http://localhost:11434")
            try:
                fallback_cfg = LLMConfig(
                    model_name=fallback_model,
                    api_key="ollama",
                    api_base=fallback_base,
                    temperature=config.temperature,
                    max_tokens=config.max_tokens,
                    frequency_penalty=config.frequency_penalty,
                    presence_penalty=config.presence_penalty,
                    backend="ollama",
                    max_workers=config.max_workers,
                )
                self.fallback_llm = OllamaController(llm_config=fallback_cfg)
                log.info(
                    f"OpenAI backend enabled with Ollama fallback: model={fallback_model}, base={fallback_base}"
                )
            except Exception as e:
                log.warning(f"Could not initialize Ollama fallback controller: {e}")

    def get_completion(
        self, prompt: Union[str, Memory], json_response: bool = False
    ) -> str:
        retry = 0
        max_retries = 3
        rl_retry = 0
        max_rate_limit_retries = 20
        last_error: Optional[Exception] = None
        while retry < max_retries:
            try:
                res = self.llm.get_completion(prompt, json_response)
                if len(res.strip()) == 0:
                    raise ValueError("Empty response from LLM")
                return res
            except Exception as e:
                last_error = e
                print(f"Error getting completion: {e}")

                # Pure rate limit (e.g. Groq tokens-per-minute): wait and retry the same
                # request instead of failing the node / falling back to an Ollama that may not exist.
                if _is_rate_limit_error(e) and not _is_model_unavailable_error(e) and rl_retry < max_rate_limit_retries:
                    rl_retry += 1
                    wait_s = _extract_retry_seconds(e) or 30
                    log.warning(
                        f"Rate limited (429). Waiting {wait_s}s then retrying "
                        f"({rl_retry}/{max_rate_limit_retries})."
                    )
                    time.sleep(min(wait_s, 120))
                    continue

                if _is_rate_limit_error(e) or _is_model_unavailable_error(e):
                    if self.fallback_llm is not None:
                        try:
                            log.warning("Primary LLM unavailable/rate-limited. Falling back to Ollama for completion.")
                            res = self.fallback_llm.get_completion(prompt, json_response)
                            if len(res.strip()) == 0:
                                raise ValueError("Empty response from fallback LLM")
                            return res
                        except Exception as fallback_e:
                            raise RuntimeError(
                                f"Primary LLM rate-limited and fallback failed: {fallback_e}"
                            ) from e

                    if _is_model_unavailable_error(e):
                        raise RuntimeError(
                            "LLM model not available (404). Use a newer Gemini model (e.g., gemini-2.5-flash) "
                            "or switch backend to ollama/local."
                        ) from e

                    wait_s = _extract_retry_seconds(e)
                    if wait_s is not None:
                        raise RuntimeError(
                            f"LLM quota/rate-limit exceeded (429). Retry after ~{wait_s}s, "
                            "or switch backend to ollama/local."
                        ) from e
                    raise RuntimeError(
                        "LLM quota/rate-limit exceeded (429). Check Gemini billing/quota, "
                        "or switch backend to ollama/local."
                    ) from e

                retry += 1
                time.sleep(1)
                if retry >= max_retries:
                    raise RuntimeError(
                        "Failed to get completion after multiple retries"
                    ) from e
        # If we reach here, it means we failed to get a response after retries
        logging.error("Max retries reached, returning empty response.")
        # Log the error and return an empty string or handle it as needed
        if last_error is not None:
            logging.error(f"Error: {last_error}")
        logging.error("Returning empty response.")
        return ""

    def batch_get_completion(
        self, prompts: List[Union[str, Memory]], json_response: bool = False
    ) -> list:
        """ """
        results = [None] * len(prompts)
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_to_idx = {
                executor.submit(self.get_completion, prompt, json_response): idx
                for idx, prompt in enumerate(prompts)
            }
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                try:
                    results[idx] = future.result()
                except Exception as e:
                    results[idx] = f"Error: {e}"
        return results

    def get_json_completion(
        self,
        prompt: Union[str, Memory],
        schema: BaseModel,
        images: Optional[list] = None,
        think_mode: bool = False,
    ) -> dict:
        retry = 0
        max_retries = 3
        rl_retry = 0
        max_rate_limit_retries = 20
        last_error: Optional[Exception] = None
        while retry < max_retries:
            try:
                res = self.llm.get_json_completion(prompt, schema, images, think_mode=think_mode)
                if not res:
                    raise ValueError("Empty response from LLM")
                return res
            except Exception as e:
                last_error = e
                print(f"Error getting JSON completion: {e}")

                # Pure rate limit (e.g. Groq tokens-per-minute): wait and retry the same
                # request instead of failing the node / falling back to an Ollama that may not exist.
                if _is_rate_limit_error(e) and not _is_model_unavailable_error(e) and rl_retry < max_rate_limit_retries:
                    rl_retry += 1
                    wait_s = _extract_retry_seconds(e) or 30
                    log.warning(
                        f"Rate limited (429). Waiting {wait_s}s then retrying "
                        f"({rl_retry}/{max_rate_limit_retries})."
                    )
                    time.sleep(min(wait_s, 120))
                    continue

                if _is_rate_limit_error(e) or _is_model_unavailable_error(e):
                    if self.fallback_llm is not None:
                        try:
                            log.warning("Primary LLM unavailable/rate-limited. Falling back to Ollama for JSON completion.")
                            res = self.fallback_llm.get_json_completion(
                                prompt,
                                schema,
                                images,
                                think_mode=think_mode,
                            )
                            if not res:
                                raise ValueError("Empty response from fallback LLM")
                            return res
                        except Exception as fallback_e:
                            raise RuntimeError(
                                f"Primary LLM JSON rate-limited and fallback failed: {fallback_e}"
                            ) from e

                    if _is_model_unavailable_error(e):
                        raise RuntimeError(
                            "LLM JSON model not available (404). Use a newer Gemini model (e.g., gemini-2.5-flash) "
                            "or switch backend to ollama/local."
                        ) from e

                    wait_s = _extract_retry_seconds(e)
                    if wait_s is not None:
                        raise RuntimeError(
                            f"LLM JSON quota/rate-limit exceeded (429). Retry after ~{wait_s}s, "
                            "or switch backend to ollama/local."
                        ) from e
                    raise RuntimeError(
                        "LLM JSON quota/rate-limit exceeded (429). Check Gemini billing/quota, "
                        "or switch backend to ollama/local."
                    ) from e

                retry += 1
                time.sleep(1)
                if retry >= max_retries:
                    raise RuntimeError(
                        "Failed to get JSON completion after multiple retries"
                    ) from e
        logging.error("Max retries reached, returning empty dict.")
        if last_error is not None:
            logging.error(f"Error: {last_error}")
        logging.error("Returning empty dict.")
        return {}


if __name__ == "__main__":
    # Example usage
    print("Testing LLM controller...")

    # from Core.configs.system_config import load_system_config

    # cfg = load_system_config("/home/wangshu/multimodal/GBC-RAG/config/default.yaml")
    # cfg.llm.max_workers = 4
    # controller = LLM(llm_config=cfg.llm)
    # prompt = "respond in 20 words. who are you?"

    # token_tracker = TokenTracker.get_instance()
    # token_tracker.reset()

    # start_time = time.time()
    # response = controller.batch_get_completion(prompts=[prompt] * 8)
    # end_time = time.time()
    # print(response)
    # print(f"Response time: {end_time - start_time:.2f} seconds")

    # batch_cost = token_tracker.record_stage("batch_get_completion")
    # print(f"Batch cost: {batch_cost}")

    # tmp_memory = Memory()
    # tmp_memory.add_batch(
    #     [
    #         {"role": "system", "content": "You are a helpful assistant."},
    #         {"role": "user", "content": "What is the capital of France?"},
    #     ]
    # )
    # response = controller.get_completion(tmp_memory)
    # print(response)
    # memory_cost = token_tracker.record_stage("get_completion")
    # print(f"Memory cost: {memory_cost}")
    # token_tracker.print_all_stages()
