import re
from abc import ABC, abstractmethod


class Chunker(ABC):
    """Base chunker that splits input text into model-sized pieces."""

    tokenizer: object
    max_chunk_size: int

    @abstractmethod
    def chunk_input(self, text: str) -> list[str]:
        """Split text into chunks that fit within max_chunk_size tokens."""
        raise NotImplementedError


class ProofreadChunker(Chunker):
    """Chunker for proofreading that splits on sentence boundaries."""
    _PROTECTED_PATTERNS: tuple[re.Pattern[str], ...] = (
        re.compile(r"(?:https?://|ftp://|www\.)[^\s<>\[\]()\"']+", re.IGNORECASE),
        re.compile(r"[A-Za-z]:\\(?:[^\\\s]+\\)*[^\\\s]*"),
        re.compile(r"(?:~/?|/)[^\s<>\[\]()\"']+"),
        re.compile(r"(?:\./|\.\./)(?:[^\s<>\[\]()\"']*/)?[^\s<>\[\]()\"']+"),
        re.compile(r"(?<![/\w])\b[A-Za-z0-9][A-Za-z0-9._-]*\.[A-Za-z0-9]{1,10}\b"),
        re.compile(r"\b(?:[A-Za-z]\.){2,}[A-Za-z]?\.?"),
        re.compile(
            r"\b(?:Dr|Mr|Mrs|Ms|Prof|Sr|Jr|vs|etc|eg|ie|Dept|St|Ave|No)\.(?=\s)",
            re.IGNORECASE,
        ),
        re.compile(r"\b\d+\.\d+(?:\.\d+)*\b"),
        re.compile(r"\.{3,}"),
    )

    _ABBREV_BEFORE_PERIOD = re.compile(
        r"\b(?:[A-Z]|"
        r"Dr|Mr|Mrs|Ms|Prof|Sr|Jr|St|Ave|No|Dept|"
        r"(?i:eg|ie|vs|etc))"
        r"\.$"
    )

    def __init__(self, tokenizer, max_chunk_size: int = 2048):
        """Store the tokenizer and maximum token count allowed per chunk."""
        self.tokenizer = tokenizer
        self.max_chunk_size = max_chunk_size

    def chunk_input(self, text: str) -> list[str]:
        """Pack whole sentences into chunks using exact tokenizer.encode counts.

        Raises ValueError if a single sentence exceeds max_chunk_size.
        """
        if not text:
            return []

        sentences = self._split_sentences(text)
        chunks: list[str] = []
        current = ""

        for sentence in sentences:
            sentence_tokens = self._token_count(sentence)
            if sentence_tokens > self.max_chunk_size:
                raise ValueError(
                    "Sentence exceeds max_chunk_size "
                    f"({sentence_tokens} > {self.max_chunk_size})"
                )

            candidate = current + sentence
            if current and self._token_count(candidate) > self.max_chunk_size:
                chunks.append(current)
                current = sentence
            else:
                current = candidate

        if current:
            chunks.append(current)
        return chunks

    def _token_count(self, text: str) -> int:
        """Return the exact token count for text."""
        return len(self.tokenizer.encode(text))

    def _split_sentences(self, text: str) -> list[str]:
        """Split text into sentences without breaking protected spans."""
        if not text:
            return []

        protected = self._protected_ranges(text)
        boundaries: list[int] = []
        for index, ch in enumerate(text):
            if ch in ".!?" and self._is_sentence_end(text, index, protected):
                end = index + 1
                while end < len(text) and text[end] in " \t\n\r":
                    end += 1
                boundaries.append(end)

        sentences: list[str] = []
        start = 0
        for end in boundaries:
            sentences.append(text[start:end])
            start = end
        if start < len(text):
            sentences.append(text[start:])
        return sentences

    def _protected_ranges(self, text: str) -> list[tuple[int, int]]:
        """Return merged character spans that must not be split."""
        ranges: list[tuple[int, int]] = []
        for pattern in self._PROTECTED_PATTERNS:
            for match in pattern.finditer(text):
                ranges.append(self._trim_range_end(text, *match.span()))
        return self._merge_ranges(ranges)

    def _merge_ranges(self, ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
        """Merge overlapping (start, end) spans."""
        if not ranges:
            return []
        ranges = sorted(ranges)
        merged = [ranges[0]]
        for start, end in ranges[1:]:
            last_start, last_end = merged[-1]
            if start <= last_end:
                merged[-1] = (last_start, max(last_end, end))
            else:
                merged.append((start, end))
        return merged

    def _trim_range_end(self, text: str, start: int, end: int) -> tuple[int, int]:
        """Drop a trailing period from a span when it ends a sentence."""
        while end > start and text[end - 1] == ".":
            if end < len(text) and text[end] not in " \t\n\r":
                break
            end -= 1
        return start, end

    def _in_range(self, index: int, ranges: list[tuple[int, int]]) -> bool:
        """Return True when index falls inside any protected span."""
        return any(start <= index < end for start, end in ranges)

    def _word_before(self, text: str, period_index: int) -> str:
        """Return the word immediately before a period."""
        end = period_index
        start = end
        while start > 0 and text[start - 1] not in " \t\n\r":
            start -= 1
        return text[start:end]

    def _is_abbreviation_period(self, text: str, period_index: int) -> bool:
        """Return True when a period belongs to a title or abbreviation."""
        word = self._word_before(text, period_index)
        if not word or any(ch in word for ch in "/:") or "." in word:
            return False
        return bool(self._ABBREV_BEFORE_PERIOD.search(word + "."))

    def _is_sentence_end(
        self, text: str, index: int, protected: list[tuple[int, int]]
    ) -> bool:
        """Return True when punctuation at index ends a sentence."""
        if self._in_range(index, protected):
            return False

        ch = text[index]
        next_index = index + 1
        while next_index < len(text) and text[next_index] in " \t":
            next_index += 1

        if ch in "!?":
            return (
                next_index == len(text)
                or text[next_index] in "\n\r"
                or next_index > index + 1
            )

        if ch != ".":
            return False
        if next_index == len(text):
            return True
        if text[next_index] in "\n\r":
            return True
        if next_index > index + 1:
            next_ch = text[next_index]
            if next_ch.isupper() or next_ch in "\"'([{" or next_ch.isdigit():
                if self._is_abbreviation_period(text, index):
                    return False
                return True
        return False


if __name__ == "__main__":
    class _CharTokenizer:
        def encode(self, text: str) -> list[int]:
            return list(range(len(text)))

    tokenizer = _CharTokenizer()
    chunker = ProofreadChunker(tokenizer)
    small_chunker = ProofreadChunker(tokenizer, max_chunk_size=10)

    assert chunker.chunk_input("") == []
    short = "Hello world. Goodbye world."
    assert "".join(chunker.chunk_input(short)) == short
    assert chunker._split_sentences("Visit https://example.com/a.b. Then leave.") == [
        "Visit https://example.com/a.b. ",
        "Then leave.",
    ]
    assert chunker._split_sentences("Open config.json. Save changes.") == [
        "Open config.json. ",
        "Save changes.",
    ]
    assert chunker._split_sentences("U.S. policy shifted. Markets reacted.") == [
        "U.S. policy shifted. ",
        "Markets reacted.",
    ]
    assert chunker._split_sentences("Try e.g. apples. Or pears.") == [
        "Try e.g. apples. ",
        "Or pears.",
    ]
    assert chunker._split_sentences("One!\nTwo?\nThree.") == [
        "One!\n",
        "Two?\n",
        "Three.",
    ]
    packed = small_chunker.chunk_input("One. Two. Three. Four. Five.")
    assert packed == ["One. Two. ", "Three. ", "Four. ", "Five."]
    assert "".join(packed) == "One. Two. Three. Four. Five."
    try:
        small_chunker.chunk_input("x" * 20)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for oversized sentence")
