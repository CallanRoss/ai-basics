import ollama

MODEL = "qwen3.5:4b"

messages = [
    {"role": "system", "content": "You are a patient teacher. Keep answers short and clear."}
]

print("Chat started. Type 'quit' to exit.")

while True:
    user_input = input("You: ")
    if user_input.lower() == "quit":
        break

    messages.append({"role": "user", "content": user_input})

    response = ollama.chat(model=MODEL, messages=messages)
    reply = response["message"]["content"]

    print("Bot:", reply)
    messages.append({"role": "assistant", "content": reply})