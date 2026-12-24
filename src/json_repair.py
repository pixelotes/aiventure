"""Deterministic repair of JSON emitted by small local models.

Small models routinely wrap JSON in prose or markdown, use Python literals,
single quotes, unquoted keys, trailing commas, comments, or stop halfway
through an object when they hit a token limit.  This module parses that
output with a small tolerant recursive-descent parser instead of asking the
model again (which costs a round trip and often fails the same way).

It is intentionally conservative about *values*: it never invents content.
A truncated structure is closed with whatever complete members were seen,
and a dangling key with no value is dropped.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Optional

logger = logging.getLogger(__name__)

_LITERALS = {
    "true": True,
    "false": False,
    "null": None,
    "none": None,
    "nil": None,
    "nan": None,
    "infinity": None,
    "-infinity": None,
}

_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_\-]*")
_NUMBER_RE = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")


class _TolerantParser:
    def __init__(self, text: str):
        self.text = text
        self.pos = 0
        self.length = len(text)

    # -- low level helpers -------------------------------------------------
    def _peek(self) -> str:
        return self.text[self.pos] if self.pos < self.length else ""

    def _skip_space_and_comments(self) -> None:
        while self.pos < self.length:
            char = self.text[self.pos]
            if char in " \t\r\n\f\v":
                self.pos += 1
                continue
            if self.text.startswith("//", self.pos) or char == "#":
                newline = self.text.find("\n", self.pos)
                self.pos = self.length if newline == -1 else newline + 1
                continue
            if self.text.startswith("/*", self.pos):
                end = self.text.find("*/", self.pos + 2)
                self.pos = self.length if end == -1 else end + 2
                continue
            break

    # -- entry point -------------------------------------------------------
    def parse(self) -> Any:
        self._skip_space_and_comments()
        value = self._parse_value()
        return value

    def _parse_value(self) -> Any:
        self._skip_space_and_comments()
        char = self._peek()
        if char == "{":
            return self._parse_object()
        if char == "[":
            return self._parse_array()
        if char in "\"'":
            return self._parse_string()
        if char == "":
            raise ValueError("unexpected end of input")

        number = _NUMBER_RE.match(self.text, self.pos)
        if number and (char.isdigit() or char in "+-."):
            self.pos = number.end()
            raw = number.group(0)
            return float(raw) if any(c in raw for c in ".eE") else int(raw)

        ident = _IDENT_RE.match(self.text, self.pos)
        if ident:
            word = ident.group(0)
            lowered = word.lower()
            if lowered in _LITERALS:
                self.pos = ident.end()
                return _LITERALS[lowered]
            # Bare word value, e.g. {"general_type": clearing}.  Consume up
            # to the next structural delimiter so multi-word values survive.
            start = self.pos
            while self.pos < self.length and self.text[self.pos] not in ",}]":
                self.pos += 1
            return self.text[start:self.pos].strip()

        raise ValueError(f"unexpected character {char!r} at {self.pos}")

    def _parse_string(self) -> str:
        quote = self._peek()
        self.pos += 1
        chunks: list[str] = []
        while self.pos < self.length:
            char = self.text[self.pos]
            if char == "\\":
                chunks.append(self._parse_escape())
                continue
            if char == quote:
                self.pos += 1
                return "".join(chunks)
            # Literal newlines and other control characters are common in
            # small-model output; keep them instead of rejecting the string.
            chunks.append(char)
            self.pos += 1
        # Unterminated string (truncated output): keep what we have.
        return "".join(chunks)

    def _parse_escape(self) -> str:
        # self.pos points at the backslash.
        self.pos += 1
        if self.pos >= self.length:
            return ""
        char = self.text[self.pos]
        self.pos += 1
        simple = {
            "n": "\n", "t": "\t", "r": "\r", "b": "\b", "f": "\f",
            '"': '"', "'": "'", "\\": "\\", "/": "/",
        }
        if char in simple:
            return simple[char]
        if char == "u":
            hex_digits = self.text[self.pos:self.pos + 4]
            if len(hex_digits) == 4 and all(c in "0123456789abcdefABCDEF" for c in hex_digits):
                self.pos += 4
                return chr(int(hex_digits, 16))
            return "u"
        if char == "\n":
            return ""
        # Unknown escape: keep the character, drop the backslash.
        return char

    def _parse_key(self) -> Optional[str]:
        self._skip_space_and_comments()
        char = self._peek()
        if char in "\"'":
            return self._parse_string()
        ident = _IDENT_RE.match(self.text, self.pos)
        if ident:
            self.pos = ident.end()
            return ident.group(0)
        return None

    def _parse_object(self) -> dict:
        result: dict[str, Any] = {}
        self.pos += 1  # consume '{'
        while True:
            self._skip_space_and_comments()
            char = self._peek()
            if char == "":
                return result  # truncated: close with what we have
            if char == "}":
                self.pos += 1
                return result
            if char == ",":
                self.pos += 1  # stray or trailing comma
                continue

            key = self._parse_key()
            if key is None:
                # Unrecoverable member; skip one char and keep going.
                self.pos += 1
                continue

            self._skip_space_and_comments()
            if self._peek() in (":", "="):
                self.pos += 1
            self._skip_space_and_comments()
            if self._peek() in ("", ",", "}"):
                # Dangling key from truncated output: drop it.
                continue
            try:
                result[key] = self._parse_value()
            except ValueError:
                break
            self._skip_space_and_comments()
            if self._peek() == ",":
                self.pos += 1
            # Missing comma between members is tolerated by looping.

    def _parse_array(self) -> list:
        result: list[Any] = []
        self.pos += 1  # consume '['
        while True:
            self._skip_space_and_comments()
            char = self._peek()
            if char == "":
                return result  # truncated
            if char == "]":
                self.pos += 1
                return result
            if char == ",":
                self.pos += 1
                continue
            try:
                result.append(self._parse_value())
            except ValueError:
                break
            self._skip_space_and_comments()
            if self._peek() == ",":
                self.pos += 1


def _candidates(raw_text: str) -> list[str]:
    """Yield substrings that might contain the JSON payload, best first."""
    candidates: list[str] = []
    stripped = raw_text.strip()
    if stripped:
        candidates.append(stripped)
    for match in re.findall(r"```(?:json)?\s*(.*?)(?:```|$)", raw_text, re.DOTALL):
        if match.strip():
            candidates.append(match.strip())
    for opener in ("{", "["):
        index = raw_text.find(opener)
        if index != -1:
            candidates.append(raw_text[index:].strip())
    # De-duplicate while preserving order.
    seen: set[str] = set()
    unique: list[str] = []
    for candidate in candidates:
        if candidate not in seen:
            seen.add(candidate)
            unique.append(candidate)
    return unique


def repair_llm_json(raw_text: Optional[str]) -> Optional[Any]:
    """Parse LLM output as JSON, repairing common small-model damage.

    Returns the parsed value, or ``None`` when nothing recoverable is found.
    Only objects and arrays count as content payloads; a bare word or number
    in prose is not treated as generated content.
    """
    if not raw_text or not isinstance(raw_text, str):
        return None

    for candidate in _candidates(raw_text):
        try:
            value = json.loads(candidate)
            if isinstance(value, (dict, list)):
                return value
            continue
        except (json.JSONDecodeError, ValueError):
            pass
        try:
            value = _TolerantParser(candidate).parse()
        except (ValueError, RecursionError):
            continue
        if isinstance(value, (dict, list)) and value:
            return value

    logger.warning("Could not repair JSON from LLM response: %r", raw_text[:200])
    return None
