from mlx_lm import generate, load, stream_generate

DEFAULT_MAX_CONTEXT_SIZE = 4096
DEFAULT_MAX_INPUT_SIZE = 2048
DEFAULT_MAX_OUTPUT_SIZE = 2048

class MLXModel:
    def __init__(
        self,
        model_path: str,
        max_context_size: int = DEFAULT_MAX_CONTEXT_SIZE,
        max_input_size: int = DEFAULT_MAX_INPUT_SIZE,
        max_output_size: int = DEFAULT_MAX_OUTPUT_SIZE,
    ):
        if max_input_size > max_context_size:
            raise ValueError(
                "max_input_size cannot exceed max_context_size "
                f"({max_input_size} > {max_context_size})"
            )
        if max_output_size > max_context_size:
            raise ValueError(
                "max_output_size cannot exceed max_context_size "
                f"({max_output_size} > {max_context_size})"
            )
        if max_input_size + max_output_size > max_context_size:
            raise ValueError(
                "max_input_size plus max_output_size cannot exceed max_context_size "
                f"({max_input_size} + {max_output_size} > {max_context_size})"
            )

        self._model, self._tokenizer = load(model_path)
        if not self._tokenizer.has_chat_template:
            raise ValueError("Model tokenizer must have a chat template.")

        self.max_context_size = max_context_size
        self.max_input_size = max_input_size
        self.max_output_size = max_output_size

    def _build_prompt(self, user_prompt: str, system_prompt: str = ""):
        messages = [{"role": "user", "content": user_prompt}]
        if system_prompt:
            messages.insert(0, {"role": "system", "content": system_prompt})
        return self._tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

    def can_process_prompt(self, user_prompt: str, system_prompt: str = ""):
        return len(self._tokenizer.encode(self._build_prompt(user_prompt, system_prompt))) <= self.max_input_size

    def generate(self, prompt: str, system_prompt: str = "", verbose: bool = False):
        return generate(
            self._model,
            self._tokenizer,
            self._build_prompt(prompt, system_prompt),
            max_tokens=self.max_output_size,
            verbose=verbose,
        )

    def stream(self, prompt: str, system_prompt: str = ""):
        yield from stream_generate(
            self._model,
            self._tokenizer,
            self._build_prompt(prompt, system_prompt),
            max_tokens=self.max_output_size,
        )
