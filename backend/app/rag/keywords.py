"""Splits a search query into ordinary words and exact identifiers.

PostgreSQL's parser treats identifiers in surprising ways: `ERR-4012` becomes the word `err`
followed by the signed integer `-4012`, `snake_case` becomes two words, and `v2.3.1` stays whole.
Identifiers are therefore matched as phrases built by that same parser, so the query is always
split exactly as the document was. No tsquery syntax is ever assembled from user text.
"""

import re
from dataclasses import dataclass

MAX_TERMS = 64

_TOKEN = re.compile(r"[^\W_]+(?:[._/@:\-]+[^\W_]+)*")
_WORD = re.compile(r"\d+(?:\.\d+)+|[^\W_]+")
_CONNECTOR = re.compile(r"[._/@:\-]+")
_HYPHENS = str.maketrans({"\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-"})


@dataclass(frozen=True)
class KeywordQuery:
    words: list[str]  # searched in both columns; stop words are dropped by the SQL
    exact_words: list[str]  # searched only in the unstemmed column
    identifiers: list[str]  # matched as phrases in the unstemmed column


def parse_query(query: str) -> KeywordQuery:
    words: dict[str, None] = {}
    exact_words: dict[str, None] = {}
    identifiers: dict[str, None] = {}

    def add(token: str) -> None:
        if _is_identifier(token):
            identifiers[token] = None
            if "/" in token:  # "ERR-4012/ERR-4013" may be two identifiers or one
                for part in token.split("/"):
                    add(part)
            elif not any(c.isdigit() for c in token):
                words.update(dict.fromkeys(_WORD.findall(token)))
            return
        for word in _WORD.findall(token):
            words[word] = None
            if word.isdigit() and len(word) >= 3:
                # "error 4012" should find "ERR-4012", which is stored as the lexeme "-4012".
                exact_words[f"-{word}"] = None

    for match in _TOKEN.finditer(query.lower().translate(_HYPHENS)):
        add(match.group())
    return KeywordQuery(
        list(words)[:MAX_TERMS], list(exact_words)[:MAX_TERMS], list(identifiers)[:MAX_TERMS]
    )


def _is_identifier(token: str) -> bool:
    """`err-4012`, `v2.3.1`, `e4012`, `2026-12-31`, `snake_case`, `app.yaml` or `a@b.co`.

    Not plain numbers, or phrases such as `30-day`, `on-call` and `1.3`.
    """
    if re.search(r"[_@/]|[^\W\d]\.[^\W\d]", token):
        return True
    has_digit = any(c.isdigit() for c in token)
    return has_digit and (token[0].isalpha() or len(_CONNECTOR.findall(token)) >= 2)
