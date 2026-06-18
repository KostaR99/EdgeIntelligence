import difflib
import string

CAPITALIZATION = "Capitalization"
PUNCTUATION = "Punctuation"
SPELLING = "Spelling"
MISSING_WORDS = "Missing Words"
PREPOSITION = "Preposition"
GRAMMAR = "Grammar"

CLASS_PRIORITY = (
    CAPITALIZATION,
    PUNCTUATION,
    SPELLING,
    MISSING_WORDS,
    PREPOSITION,
    GRAMMAR,
)

PREPOSITIONS = frozenset(
    {
        "a",
        "an",
        "the",
        "in",
        "on",
        "at",
        "to",
        "for",
        "of",
        "with",
        "by",
        "from",
        "as",
        "into",
        "about",
        "like",
        "through",
        "after",
        "over",
        "between",
        "out",
        "against",
        "during",
        "without",
        "before",
        "under",
        "around",
        "among",
    }
)

_PUNCT = set(string.punctuation)
_SPELLING_RATIO = 0.8


def _sort_classes(classes: list[str]) -> list[str]:
    order = {label: index for index, label in enumerate(CLASS_PRIORITY)}
    return sorted(classes, key=order.__getitem__)


def union_classes(*class_lists: list[str]) -> list[str]:
    merged = {class_label for classes in class_lists for class_label in classes}
    return list(merged)


def _split_token(token: str) -> tuple[str, str, str]:
    if not token:
        return "", "", ""
    start = 0
    end = len(token)
    while start < end and token[start] in _PUNCT:
        start += 1
    while end > start and token[end - 1] in _PUNCT:
        end -= 1
    return token[:start], token[start:end], token[end:]


def _is_preposition(token: str) -> bool:
    _, body, _ = _split_token(token)
    return body.casefold() in PREPOSITIONS


def _non_empty_tokens(source: str, target: str) -> list[str]:
    tokens: list[str] = []
    for text in (source, target):
        if text:
            tokens.extend(text.split())
    return tokens


def _is_preposition_only_change(source: str, target: str) -> bool:
    tokens = _non_empty_tokens(source, target)
    return bool(tokens) and all(_is_preposition(token) for token in tokens)


def _is_spelling_similar(source_body: str, target_body: str) -> bool:
    if not source_body or not target_body:
        return False
    if source_body.casefold() == target_body.casefold():
        return False
    ratio = difflib.SequenceMatcher(
        None, source_body.casefold(), target_body.casefold()
    ).ratio()
    return ratio >= _SPELLING_RATIO


def _classify_replace(source: str, target: str) -> list[str]:
    src_prefix, src_body, src_suffix = _split_token(source)
    tgt_prefix, tgt_body, tgt_suffix = _split_token(target)

    classes: list[str] = []

    if src_body and tgt_body:
        if src_body.casefold() == tgt_body.casefold() and src_body != tgt_body:
            classes.append(CAPITALIZATION)
        elif src_body != tgt_body:
            if _is_spelling_similar(src_body, tgt_body):
                classes.append(SPELLING)
            else:
                return [GRAMMAR]
    elif src_body != tgt_body:
        return [GRAMMAR]

    if src_prefix != tgt_prefix or src_suffix != tgt_suffix:
        classes.append(PUNCTUATION)

    if not classes:
        return [GRAMMAR]
    return _sort_classes(classes)


def classify_change(source: str, target: str, change_type: str) -> list[str]:
    if _is_preposition_only_change(source, target):
        return [PREPOSITION]

    if change_type == "insert" and source == "":
        return [MISSING_WORDS]

    if change_type == "delete":
        return [GRAMMAR]

    if change_type == "replace":
        return _classify_replace(source, target)

    return [GRAMMAR]
