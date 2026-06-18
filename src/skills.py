import json
from types import SimpleNamespace

from model import MLXModel
from proofread_diff import proofread_changes

PROOFREAD_SYSTEM = (
    "You are an expert proofreader. The user will provide you the text to proofread. "
    "Your task is to proofread the given text and return only the corrected version of that text. "
    "Do not include any commentary or explanation in your response. "
    "Do not rewrite the text, or insert any additional text, except if it is necessary to correct the text."
)

class ProofreadSkill(MLXModel):
    def __init__(self, model_path: str, **kwargs):
        super().__init__(model_path, system_prompt=PROOFREAD_SYSTEM, **kwargs)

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

    def generate(self, prompt: str, verbose: bool = False):
        response = super().generate(prompt, verbose)
        changes = proofread_changes(prompt, response)
        return self._format_payload(response, changes)

    def stream(self, prompt: str):
        yield SimpleNamespace(text=self._json_prefix())

        response_parts: list[str] = []
        escaped_len = 0
        for chunk in super().stream(prompt):
            response_parts.append(chunk.text)
            delta, escaped_len = self._escaped_json_string_delta(
                "".join(response_parts), escaped_len
            )
            if delta:
                yield SimpleNamespace(text=delta)

        response = "".join(response_parts)
        changes = proofread_changes(prompt, response)
        yield SimpleNamespace(text=self._json_suffix(changes))

SKILLS: dict[str, type[MLXModel]] = {
    "proofread": ProofreadSkill,
}
