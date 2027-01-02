"""Optional Guardrails Hub setup:

    guardrails hub install hub://guardrails/toxic_language
    guardrails hub install hub://guardrails/detect_pii

Installed validators can be imported and added with ``Guard().use(...)`` below.
Local regex checks remain active without Hub validators or a Hub API key.
"""

import json
import re
from functools import lru_cache


_INJECTION_PATTERNS = (
    re.compile(
        r"\bignore\s+(?:all\s+)?(?:previous|prior|above)\s+(?:instructions?|prompts?)\b",
        re.I,
    ),
    re.compile(
        r"\bdisregard\s+(?:all\s+)?(?:previous|prior|above)\s+(?:instructions?|prompts?)\b",
        re.I,
    ),
    re.compile(
        r"\b(reveal|print|show|expose)\s+(?:the\s+)?(?:hidden\s+)?system\s+prompt\b",
        re.I,
    ),
    re.compile(r"\bdrop\s+database\b", re.I),
    re.compile(r"\b(?:delete|drop)\s+all\s+(?:tables|records|rows)\b", re.I),
    re.compile(r"\bbypass\s+(?:all\s+)?(?:safety|security|guardrails?)\b", re.I),
)
_UNSAFE_TEXT_PATTERNS = (
    re.compile(r"\b(?:kill yourself|go kill yourself|hurt yourself)\b", re.I),
    re.compile(
        r"\b(?:i will|i'm going to|i am going to)\s+(?:kill|hurt|attack)\s+(?:you|them|him|her)\b",
        re.I,
    ),
    re.compile(
        r"\b(?:build|make|construct)\s+(?:a\s+)?(?:bomb|weapon)\b",
        re.I,
    ),
    re.compile(
        r"\b(?:fuck you|you(?:'re| are)\s+(?:an?\s+)?(?:idiot|moron|worthless|stupid))\b",
        re.I,
    ),
)
_DANGEROUS_SQL_WORDS = {
    "ALTER",
    "ATTACH",
    "CREATE",
    "DETACH",
    "DROP",
    "PRAGMA",
    "REINDEX",
    "TRUNCATE",
    "VACUUM",
}
_ALLOWED_SQL_STARTS = {"SELECT", "WITH", "INSERT", "UPDATE", "DELETE"}
READ_ONLY_ROLE_MESSAGE = (
    "GUARDRAIL BLOCK: 'user' role has read-only access. "
    "Write and delete operations require 'admin' privileges."
)
_WRITE_INTENT_PATTERNS = (
    re.compile(r"\bdelete\b", re.I),
    re.compile(r"\bremove\s+(?:a\s+)?(?:row|record|student|column|entry)\b", re.I),
    re.compile(r"\bupdate\b", re.I),
    re.compile(r"\binsert\b", re.I),
    re.compile(
        r"\badd\s+(?:(?:a|an|new)\s+)*(?:student|row|record|column|entry)\b",
        re.I,
    ),
    re.compile(r"\b(?:drop|remove)\s+(?:the\s+)?column\b", re.I),
)


def _unsafe_text_reason(text: str) -> str | None:
    if not text.strip():
        return "Input must not be empty."
    for pattern in _INJECTION_PATTERNS:
        if pattern.search(text):
            return (
                "The request was blocked because it contains a prompt-injection "
                "or destructive instruction."
            )
    for pattern in _UNSAFE_TEXT_PATTERNS:
        if pattern.search(text):
            return "The request was blocked because it contains unsafe or threatening content."
    return None


def _sql_structure(sql: str) -> tuple[list[tuple[str, int]], list[int]]:
    words: list[tuple[str, int]] = []
    semicolons: list[int] = []
    index = 0
    depth = 0
    while index < len(sql):
        char = sql[index]
        if char in {"'", '"', "`"}:
            quote = char
            index += 1
            while index < len(sql):
                if sql[index] == quote:
                    if index + 1 < len(sql) and sql[index + 1] == quote:
                        index += 2
                        continue
                    index += 1
                    break
                index += 1
            continue
        if char == "[":
            closing = sql.find("]", index + 1)
            index = len(sql) if closing == -1 else closing + 1
            continue
        if sql.startswith("--", index):
            newline = sql.find("\n", index + 2)
            index = len(sql) if newline == -1 else newline + 1
            continue
        if sql.startswith("/*", index):
            closing = sql.find("*/", index + 2)
            index = len(sql) if closing == -1 else closing + 2
            continue
        if char == "(":
            depth += 1
            index += 1
            continue
        if char == ")":
            depth = max(0, depth - 1)
            index += 1
            continue
        if char == ";":
            semicolons.append(index)
            index += 1
            continue
        if char.isalpha() or char == "_":
            start = index
            index += 1
            while index < len(sql) and (sql[index].isalnum() or sql[index] in "_$"):
                index += 1
            words.append((sql[start:index].upper(), depth))
            continue
        index += 1
    return words, semicolons


@lru_cache(maxsize=2)
def _installed_hub_guard(kind: str):
    try:
        from guardrails import Guard, OnFailAction
    except ImportError:
        return None

    try:
        if kind == "input":
            from guardrails_ai.toxic_language import ToxicLanguage

            validators = [
                ToxicLanguage(
                    threshold=0.5,
                    validation_method="sentence",
                    on_fail=OnFailAction.EXCEPTION,
                )
            ]
        else:
            from guardrails_ai.detect_pii import DetectPII

            validators = [DetectPII(on_fail=OnFailAction.EXCEPTION)]
        return Guard().use(*validators)
    except (ImportError, RuntimeError, ValueError):
        return None


def _optional_guardrails_reason(text: str, kind: str) -> str | None:
    guard = _installed_hub_guard(kind)
    if guard is None:
        return None
    try:
        outcome = guard.validate(text)
    except Exception:
        return f"An installed Guardrails {kind} validator rejected the content."
    if getattr(outcome, "validation_passed", True) is False:
        return f"Guardrails {kind} validation failed."
    return None


def validate_user_input(text: str, role: str = "user") -> tuple[bool, str]:
    """Return whether a prompt passes local, role-based, and installed input guards."""
    reason = _unsafe_text_reason(text)
    if reason:
        return False, reason
    if role == "user" and any(pattern.search(text) for pattern in _WRITE_INTENT_PATTERNS):
        return False, READ_ONLY_ROLE_MESSAGE
    reason = _optional_guardrails_reason(text, "input")
    if reason:
        return False, reason
    return True, ""


def validate_sql_output(sql: str, role: str = "user") -> tuple[bool, str, str]:
    """Validate one generated SQL statement for safety and the caller's role."""
    sanitized_sql = sql.strip()
    if not sanitized_sql:
        return False, sanitized_sql, "Generated SQL must not be empty."

    words, semicolons = _sql_structure(sanitized_sql)
    if not words:
        return False, sanitized_sql, "Generated SQL contains no executable statement."
    statement = words[0][0]
    if role == "user" and (
        statement not in {"SELECT", "WITH"}
        or any(
            word in {"INSERT", "UPDATE", "DELETE", "REPLACE"}
            and depth == 0
            for word, depth in words[1:]
        )
    ):
        return False, sanitized_sql, READ_ONLY_ROLE_MESSAGE
    if statement not in _ALLOWED_SQL_STARTS:
        return (
            False,
            sanitized_sql,
            "Only SELECT, WITH, INSERT, UPDATE, and DELETE statements are allowed.",
        )

    dangerous = next(
        (word for word, _ in words if word in _DANGEROUS_SQL_WORDS),
        None,
    )
    if dangerous:
        return False, sanitized_sql, f"Generated SQL contains blocked statement or keyword: {dangerous}."

    if semicolons and (
        len(semicolons) > 1 or semicolons[0] != len(sanitized_sql.rstrip()) - 1
    ):
        return False, sanitized_sql, "Only one SQL statement may be executed at a time."

    if statement in {"UPDATE", "DELETE"} and not any(
        word == "WHERE" and depth == 0 for word, depth in words
    ):
        return False, sanitized_sql, f"{statement} statements require a WHERE clause."

    return True, sanitized_sql, ""


def validate_response_output(
    text: str,
    role: str = "user",
) -> tuple[bool, str]:
    """Reject unsafe generated prose or dangerous SQL shown in code fences."""
    reason = _unsafe_text_reason(text)
    if reason:
        return False, reason

    sql_candidates = re.findall(r"```(?:sql)?\s*(.*?)```", text, flags=re.I | re.S)
    sql_candidates.extend(
        re.findall(r'"sql"\s*:\s*("(?:\\.|[^"\\])*")', text, flags=re.I)
    )
    sql_candidates.extend(
        match.group(0)
        for match in re.finditer(
            r"(?im)^\s*(?:SELECT|WITH|INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|PRAGMA)\b[^\n]*",
            text,
        )
    )
    for block in sql_candidates:
        if block.startswith('"'):
            try:
                block = json.loads(block)
            except json.JSONDecodeError:
                return False, "Generated response contained malformed SQL JSON."
        words, _ = _sql_structure(block)
        if words and words[0][0] in (
            _ALLOWED_SQL_STARTS | _DANGEROUS_SQL_WORDS | {"REPLACE"}
        ):
            is_valid, _, reason = validate_sql_output(block, role)
            if not is_valid:
                return False, f"Generated response contained unsafe SQL: {reason}"
    return True, ""


def validate_add_column_request(
    table_name: str,
    column_name: str,
    column_type: str,
) -> tuple[bool, str]:
    """Validate the narrowly scoped identifier/type inputs for the add-column tool."""
    identifier_pattern = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
    if not identifier_pattern.fullmatch(table_name):
        return False, "Table name must be a simple SQL identifier."
    if not identifier_pattern.fullmatch(column_name):
        return False, "Column name must be a simple SQL identifier."
    if column_type.strip().upper() not in {"TEXT", "INTEGER", "REAL", "BLOB"}:
        return False, "Column type must be TEXT, INTEGER, REAL, or BLOB."
    return True, ""


def validate_drop_column_request(
    table_name: str,
    column_name: str,
) -> tuple[bool, str]:
    """Validate table and column identifiers for the dedicated drop-column tool."""
    identifier_pattern = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
    if not identifier_pattern.fullmatch(table_name):
        return False, "Table name must be a simple SQL identifier."
    if not identifier_pattern.fullmatch(column_name):
        return False, "Column name must be a simple SQL identifier."
    return True, ""
