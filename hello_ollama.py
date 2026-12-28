import ollama

response = ollama.chat(
    model="qwen3.5:4b",
    messages=[
        {"role": "user", "content": "Explain what an API is in two sentences."}
    ],
)

print(response["message"]["content"])