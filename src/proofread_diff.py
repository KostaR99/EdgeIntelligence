import difflib

from proofread_classifier import classify_change, union_classes


def _join_text(left: str, right: str) -> str:
    if not left:
        return right
    if not right:
        return left
    return f"{left} {right}"


def _merged_change_type(source: str, target: str) -> str:
    if source and target:
        return "replace"
    if target:
        return "insert"
    return "delete"


def _are_consecutive(left: dict[str, object], right: dict[str, object]) -> bool:
    return left["end_index"] == right["start_index"]


def _merge_two(
    left: dict[str, object], right: dict[str, object]
) -> dict[str, object]:
    source = _join_text(str(left["source"]), str(right["source"]))
    target = _join_text(str(left["target"]), str(right["target"]))
    change_type = _merged_change_type(source, target)
    return {
        "source": source,
        "target": target,
        "start_index": left["start_index"],
        "end_index": right["end_index"],
        "classes": union_classes(
            list(left["classes"]), list(right["classes"])
        ),
    }


def _merge_consecutive_changes(
    changes: list[dict[str, object]],
) -> list[dict[str, object]]:
    if not changes:
        return []
    merged: list[dict[str, object]] = [dict(changes[0])]
    for change in changes[1:]:
        current = merged[-1]
        if _are_consecutive(current, change):
            merged[-1] = _merge_two(current, change)
        else:
            merged.append(dict(change))
    return merged


def proofread_changes(source: str, target: str) -> list[dict[str, object]]:
    source_tokens = source.split()
    target_tokens = target.split()
    matcher = difflib.SequenceMatcher(None, source_tokens, target_tokens)
    changes: list[dict[str, object]] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        if tag == "delete":
            for i in range(i1, i2):
                src = source_tokens[i]
                changes.append(
                    {
                        "source": src,
                        "target": "",
                        "start_index": i,
                        "end_index": i + 1,
                        "classes": classify_change(src, "", "delete"),
                    }
                )
        elif tag == "insert":
            for j in range(j1, j2):
                tgt = target_tokens[j]
                changes.append(
                    {
                        "source": "",
                        "target": tgt,
                        "start_index": i1,
                        "end_index": i1,
                        "classes": classify_change("", tgt, "insert"),
                    }
                )
        elif tag == "replace":
            source_len = i2 - i1
            target_len = j2 - j1
            paired = min(source_len, target_len)
            for k in range(paired):
                i = i1 + k
                src = source_tokens[i]
                tgt = target_tokens[j1 + k]
                changes.append(
                    {
                        "source": src,
                        "target": tgt,
                        "start_index": i,
                        "end_index": i + 1,
                        "classes": classify_change(src, tgt, "replace"),
                    }
                )
            for k in range(paired, source_len):
                i = i1 + k
                src = source_tokens[i]
                changes.append(
                    {
                        "source": src,
                        "target": "",
                        "start_index": i,
                        "end_index": i + 1,
                        "classes": classify_change(src, "", "delete"),
                    }
                )
            for k in range(paired, target_len):
                tgt = target_tokens[j1 + k]
                changes.append(
                    {
                        "source": "",
                        "target": tgt,
                        "start_index": i2,
                        "end_index": i2,
                        "classes": classify_change("", tgt, "insert"),
                    }
                )
    return _merge_consecutive_changes(changes)
