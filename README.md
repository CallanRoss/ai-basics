# ai-basics

Learning log and practice projects for building with LLM APIs in Python.
Everything runs locally with [Ollama](https://ollama.com) (`qwen3.5:4b`).

## Projects

| File | What it does |
|---|---|
| `hello_ollama.py` | First script: send one message to a local model |
| `chat.py` | Chat loop that keeps conversation history in a list |
| `chat_memory.py` | Same chatbot, with history saved to JSON between runs |
| `extract.py` | Structured extraction with Pydantic (customer message to typed fields) |
| `eval_extract.py` | Eval harness: repeated runs, pass rates, dev set and hold-out set |

## What I learned from the extraction eval

Task: classify the urgency (`low`, `medium`, `high`) of a customer message.

| Prompt version | Dev set (11 cases x 5 runs) |
|---|---|
| Loose wording ("within days", "a month or two") | 90% |
| Numeric ranges plus examples | 100% |

On a hold-out set of 6 messages the prompt had never seen, it scored
**83% (25/30)**. The one miss was a message with no stated timeframe
("looking at AI tools for next term"), so the expected label was
ambiguous, not clearly the model's error.

Takeaways:
- A prompt that passes once is not proven; I run each case several times.
- Vague rules gave inconsistent results; numbers and examples fixed them.
- A dev-set score overstates quality once you tune against it, so I keep a
  separate hold-out set.
- Some failures are ambiguous requirements, not model errors.

Settings used for comparisons: `temperature=0`, `seed=42`, `think=False`.

## Setup

```
python -m venv .venv
.venv\Scripts\activate
pip install ollama
ollama pull qwen3.5:4b
python eval_extract.py
```
