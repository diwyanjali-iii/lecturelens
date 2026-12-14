"""Build cited answers from labeled values and simple code examples."""

import re

from lecturelens.services.search import TOKEN

_LABEL = r"[a-z][a-z0-9-]*(?: [a-z][a-z0-9-]*){0,3}?"
_WEIGHT_QUESTION = re.compile(
    rf"how (?P<amount>much|many points) (?:is|are) (?:the )?(?P<first>{_LABEL})"
    rf" and (?:the )?(?P<second>{_LABEL}) worth\??",
    re.IGNORECASE,
)
_INDEX_QUESTION = re.compile(
    r"\b(?:what|which) (?:\w+ ){0,3}index (?:moves|advances|increments|changes)\b",
    re.IGNORECASE,
)
_RETURN_QUESTION = re.compile(
    r"\b(?:what|which) (?:item |value |element )?is returned\b", re.IGNORECASE
)

_IDENTIFIER = r"[A-Za-z_]\w*"
_FIELD = rf"{_IDENTIFIER}(?:\.{_IDENTIFIER})*"
_READ_ADVANCE_RETURN = re.compile(
    rf"\b(?P<operation>{_IDENTIFIER})\s*\([^(){{}};]*\)\s*\{{\s*"
    rf"(?:{_IDENTIFIER}\s+)?(?P<item>{_IDENTIFIER})\s*=\s*"
    rf"{_FIELD}\s*\[\s*(?P<index>{_FIELD})\s*\]\s*;\s*"
    r"(?P<update>\+\+\s*(?P=index)|(?P=index)\s*(?:\+\+|\+=\s*1|=\s*(?P=index)\s*\+\s*1))"
    r"\s*;\s*return\s+(?P=item)\s*;\s*\}"
)


def _weight_claims(request, passages):
    unit = r"\s+points?\b" if request["amount"].casefold() == "many points" else r"\s*%"
    labels = [request["first"], request["second"]]
    patterns = [
        re.compile(
            rf"(?<![\w-])(?P<label>{re.escape(label)})(?![\w-])"
            rf"(?:\s*[:=→–—|]\s*|\s+)(?P<value>\d+(?:\.\d+)?{unit})",
            re.IGNORECASE,
        )
        for label in labels
    ]
    answers = {}
    for number, passage in enumerate(passages, 1):
        content = " ".join(passage["content"].split())
        matches = [list(pattern.finditer(content)) for pattern in patterns]
        if not all(matches):
            continue
        values = [
            {match["value"].casefold().replace(" %", "%") for match in group}
            for group in matches
        ]
        if any(len(group) != 1 for group in values):
            return ()
        first, second = (next(iter(group)) for group in values)
        snippet = (
            f"{matches[0][0]['label']}: {first} · {matches[1][0]['label']}: {second}"
        )
        answers.setdefault((first, second), (number, snippet))
    return tuple(answers.values()) if len(answers) == 1 else ()


def _index_claims(question, passages):
    requested = set(TOKEN.findall(question.casefold()))
    answers = {}
    for number, passage in enumerate(passages, 1):
        for match in _READ_ADVANCE_RETURN.finditer(passage["content"]):
            index = match["index"]
            item = match["item"]
            if (
                match["operation"].casefold() not in requested
                or index.split(".", 1)[0] == item
            ):
                continue
            name = index.rsplit(".", 1)[-1]
            subject = (
                f"The {name} index"
                if name in {"front", "head", "tail"}
                else f"The index {index}"
            )
            update = " ".join(match["update"].split())
            snippet = (
                f"{subject} advances by one ({update}). "
                f"The item at the previous index is returned (return {item})."
            )
            answers.setdefault(
                (match["operation"], index, update, item), (number, snippet)
            )
    return tuple(answers.values()) if len(answers) == 1 else ()


def structured_claims(question, passages):
    """Return claims for a recognized request, or None for other questions."""
    question = " ".join(question.split())
    if request := _WEIGHT_QUESTION.fullmatch(question):
        return _weight_claims(request, passages)
    if _INDEX_QUESTION.search(question) and _RETURN_QUESTION.search(question):
        return _index_claims(question, passages)
    return None
