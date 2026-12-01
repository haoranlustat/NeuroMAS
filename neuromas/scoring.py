"""Extract an unambiguous final A–D answer."""

import re
import unicodedata

_THINK_BLOCK = re.compile("<think>.*?(?:</think>|$)", re.IGNORECASE | re.DOTALL)
_ANSWER_CUE = re.compile(
    "\\b(?:(?:(?P<final>final)\\s+|correct\\s+)?answer\\b(?:\\s*(?:is\\b\\s*[:=]?|[:=])\\s*|[ \\t]+(?=(?:choice|option)\\s+|[A-D](?!\\w)|\\(|\\[|\\\\boxed))|correct\\s*[:=]\\s*)",
    re.IGNORECASE,
)
_CHOICE = re.compile(
    "^(?:(?:option|choice)\\s+)?(?:\\\\boxed\\s*\\{\\s*([A-D])\\s*\\}|\\(\\s*([A-D])\\s*\\)|\\[\\s*([A-D])\\s*\\]|([A-D]))(?!\\w)",
    re.IGNORECASE,
)
_ALTERNATIVE = re.compile(
    "^(?:[,/;]|\\bor\\b|\\band\\b)\\s*(?:(?:or|and)\\s+)?[\\[(]?[A-D](?!\\w)",
    re.IGNORECASE,
)
_EXPLANATION = re.compile("^[,.]?\\s*(?:because|since)\\b", re.IGNORECASE)
_OPTION_TEXT = re.compile("^(?:[.):]\\s+|[-–—]\\s*)\\S")
_END = re.compile("[.!?)]*")


def _choice(payload):
    head = payload.strip().strip("'\"")
    match = _CHOICE.match(head)
    if match is None:
        return None
    tail = head[match.end() :].strip()
    if _ALTERNATIVE.match(tail):
        return None
    if _END.fullmatch(tail) or _EXPLANATION.match(tail) or _OPTION_TEXT.match(tail):
        return next((group for group in match.groups() if group is not None)).upper()
    return None


def _unique(choices):
    choices = {choice for choice in choices if choice is not None}
    return choices.pop() if len(choices) == 1 else None


def parse_abcd(text):
    if not text:
        return None
    text = _THINK_BLOCK.sub("", unicodedata.normalize("NFKC", text))
    text = text.replace("**", "").replace("__", "").replace("`", "")
    explicit = []
    final = []
    for cue in _ANSWER_CUE.finditer(text):
        payload = text[cue.end() :].partition("\n")[0]
        (final if cue.group("final") else explicit).append(_choice(payload))
    if final:
        return _unique(final)
    if explicit:
        return _unique(explicit)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return None
    candidates = [_choice(line) for line in lines]
    if candidates[0] or candidates[-1]:
        return _unique(candidates)
    return None
