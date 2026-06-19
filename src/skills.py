import json
from types import SimpleNamespace

from input_chunker import ProofreadChunker
from model import MLXModel
from proofread_diff import proofread_changes

PROOFREAD_SYSTEM = (
    "You are an expert proofreader. The user will provide you the text to proofread. "
    "Your task is to proofread the given text and return only the corrected version of that text. "
    "Do not include any commentary or explanation in your response. "
    "Do not rewrite the text, or insert any additional text, except if it is necessary to correct the text."
    "Ignore links, file paths, code blocks, or other non-text content."
)

class Skill:
    system_prompt: str = ""

    def __init__(self, model: MLXModel, system_prompt: str | None = None):
        self.model = model
        if system_prompt is not None:
            self.system_prompt = system_prompt

    @property
    def max_input_size(self) -> int:
        return self.model.max_input_size

    def can_process_prompt(self, user_prompt: str) -> bool:
        return self.model.can_process_prompt(user_prompt, system_prompt=self.system_prompt)

    def generate(self, prompt: str, verbose: bool = False) -> str:
        return self.model.generate(prompt, system_prompt=self.system_prompt, verbose=verbose)

    def stream(self, prompt: str):
        yield from self.model.stream(prompt, system_prompt=self.system_prompt)

class ProofreadSkill(Skill):
    system_prompt = PROOFREAD_SYSTEM

    def __init__(self, model: MLXModel, system_prompt: str | None = None):
        super().__init__(model, system_prompt)
        probe = "X"
        overhead = (
            len(model._tokenizer.encode(model._build_prompt(probe, self.system_prompt)))
            - len(model._tokenizer.encode(probe))
        )
        self._chunker = ProofreadChunker(
            model._tokenizer,
            max_chunk_size=model.max_input_size - overhead,
        )

    def _chunks(self, prompt: str) -> list[str]:
        if not prompt:
            return []
        if self.model.can_process_prompt(prompt, system_prompt=self.system_prompt):
            return [prompt]
        return self._chunker.chunk_input(prompt)

    def can_process_prompt(self, user_prompt: str) -> bool:
        if not user_prompt:
            return True
        if self.model.can_process_prompt(user_prompt, system_prompt=self.system_prompt):
            return True
        try:
            chunks = self._chunker.chunk_input(user_prompt)
        except ValueError:
            return False
        return bool(chunks) and all(
            self.model.can_process_prompt(chunk, system_prompt=self.system_prompt)
            for chunk in chunks
        )

    def _format_payload(self, response: str, changes: list[dict[str, object]]) -> str:
        return json.dumps(
            {"ProofreadText": response, "Changes": changes},
            indent=2,
        )

    def _json_prefix(self) -> str:
        return '{\n  "ProofreadText": "'

    def _indent_changes(self, changes: list[dict[str, object]]) -> str:
        dumped = json.dumps(changes, indent=2)
        lines = dumped.splitlines()
        if len(lines) <= 1:
            return dumped
        return lines[0] + "\n" + "\n".join(f"  {line}" for line in lines[1:])

    def _json_suffix(self, changes: list[dict[str, object]]) -> str:
        return '",\n  "Changes": ' + self._indent_changes(changes) + "\n}"

    def _escaped_json_string_delta(self, text: str, emitted_len: int) -> tuple[str, int]:
        escaped = json.dumps(text)[1:-1]
        return escaped[emitted_len:], len(escaped)

    def generate(self, prompt: str, verbose: bool = False) -> str:
        response_parts: list[str] = []
        for chunk_text in self._chunks(prompt):
            response_parts.append(
                self.model.generate(
                    chunk_text,
                    system_prompt=self.system_prompt,
                    verbose=verbose,
                )
            )
        response = "".join(response_parts)
        changes = proofread_changes(prompt, response)
        return self._format_payload(response, changes)

    def stream(self, prompt: str):
        yield SimpleNamespace(text=self._json_prefix())

        response_parts: list[str] = []
        escaped_len = 0
        for chunk_text in self._chunks(prompt):
            for chunk in self.model.stream(
                chunk_text, system_prompt=self.system_prompt
            ):
                response_parts.append(chunk.text)
                delta, escaped_len = self._escaped_json_string_delta(
                    "".join(response_parts), escaped_len
                )
                if delta:
                    yield SimpleNamespace(text=delta)

        response = "".join(response_parts)
        changes = proofread_changes(prompt, response)
        yield SimpleNamespace(text=self._json_suffix(changes))

SKILLS: dict[str, type[Skill]] = {
    "proofread": ProofreadSkill,
}
