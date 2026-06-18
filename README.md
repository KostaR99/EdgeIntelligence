# EdgeIntelligence

Local terminal chat for MLX language models.

![Chat interface](images/chat_interface.png)

## What it does

- Downloads Hugging Face models into `.models/`.
- Runs a fullscreen terminal chat UI with streaming responses.
- Supports a `proofread` skill that returns only corrected text.
- Treats every message independently; chat history is not sent to the model.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Download a model

The default chat command expects this model path:

```bash
python3 src/model_downloader.py \
  --model-name mlx-community/Qwen2.5-0.5B-Instruct-4bit
```

To use another MLX model:

```bash
python3 src/model_downloader.py \
  --model-name mlx-community/Qwen2.5-1.5B-Instruct-4bit
```

## Run chat

```bash
python3 src/chat.py
```

With a custom model path:

```bash
python3 src/chat.py --model-path .models/mlx-community--Qwen2.5-1.5B-Instruct-4bit
```

With a system prompt:

```bash
python3 src/chat.py --system "Answer briefly."
```

With the proofread skill:

```bash
python3 src/chat.py --skill proofread
```

## Controls

- `Enter`: send message
- `quit` or `exit`: close chat
- `Ctrl-C`: close chat

## Checks

```bash
python3 src/chat.py --check-layout
python3 src/chat.py --check-skills
python3 -m py_compile src/chat.py src/model.py src/model_downloader.py src/skills.py src/proofread_diff.py src/proofread_classifier.py
python3 src/proofread_classifier.py
python3 src/proofread_diff.py
```
