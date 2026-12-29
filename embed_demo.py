import math
import ollama

EMBED_MODEL = "nomic-embed-text"

sentences = [
    "Students can get a full refund within 14 days of the course start.",
    "Can I get my money back if I quit?",
    "Evening classes run Monday to Thursday from 18:00 to 20:00.",
    "What is the capital of France?",
]


def embed(texts):
    return ollama.embed(model=EMBED_MODEL, input=texts)["embeddings"]


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))

doc = "search_document: " + sentences[0]
doc_vector = embed([doc])[0]

print("Similarity of each sentence (as a query) to the refund document:")
for sentence in sentences[1:]:
    q_vector = embed(["search_query: " + sentence])[0]
    print(f"  {cosine(doc_vector, q_vector):.3f}  {sentence}")