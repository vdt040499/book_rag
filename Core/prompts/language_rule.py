"""Prompt transforms for PolyBookRAG C2 (language sync) ablation.

When c2_language_sync is OFF we emulate the original BookRAG behaviour:
KG descriptions are produced in English and answers get no language instruction.
"""
import re

_ANSWER_LANGUAGE_LINE = re.compile(
    r"^[^\n]*(?:respond in the same language as the user's question"
    r"|If the user asks in Vietnamese, answer in Vietnamese)[^\n]*\n?",
    re.IGNORECASE | re.MULTILINE,
)

_KG_LANGUAGE_RULES = [
    (
        re.compile(r"Return output in the same language as the provided text"),
        "Return output in English",
    ),
    (
        re.compile(
            r"(?:MUST|must) (?:match the language of|use the same language as"
            r"|be written in the same language as)[^.\n]*\."
        ),
        "MUST be written in English.",
    ),
]


def strip_answer_language_rule(prompt: str) -> str:
    """Remove answer-language lines from a system prompt (C2 off)."""
    return _ANSWER_LANGUAGE_LINE.sub("", prompt)


def answer_language_instruction(language_sync: bool) -> str:
    if not language_sync:
        return ""
    return (
        "Important: Respond in the same language as the user's question. "
        "If the user asks in Vietnamese, answer in Vietnamese."
    )


def kg_language_rule(prompt: str, language_sync: bool) -> str:
    """With C2 on, keep 'same language' rules; with C2 off, force English output."""
    if language_sync:
        return prompt
    for pattern, replacement in _KG_LANGUAGE_RULES:
        prompt = pattern.sub(replacement, prompt)
    return prompt


_SUMMARY_LANGUAGE_CLAUSE = re.compile(
    r"in the same language as the document \([^)\n]*\)"
)


def summary_language_rule(prompt: str, language_sync: bool) -> str:
    """With C2 off, say plainly that summaries must be written in English."""
    if language_sync:
        return prompt
    return _SUMMARY_LANGUAGE_CLAUSE.sub("in English", prompt)
