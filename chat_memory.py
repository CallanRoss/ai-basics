import json
import os
import ollama

MODEL = "qwen3.5:4b"
HISTORY_FILE = "history.json"

SYSTEM_MESSAGE = {
    "role": "system",
    "content": "You are a patient teacher. Keep answers short and clear.",
}


def load_history():
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return [SYSTEM_MESSAGE]


def save_history(messages):
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(messages, f, indent=2)


messages = load_history()
print(f"Loaded {len(messages) - 1} earlier messages. Type 'quit' to exit.")

while True:
    user_input = input("You: ")
    if user_input.lower() == "quit":
        break

    messages.append({"role": "user", "content": user_input})

    response = ollama.chat(model=MODEL, messages=messages)
    reply = response["message"]["content"]

    print("Bot:", reply)
    messages.append({"role": "assistant", "content": reply})
    save_history(messages)