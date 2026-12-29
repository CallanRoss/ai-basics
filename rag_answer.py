import math
import ollama
import re

CHAT_MODEL = "qwen3.5:4b"
EMBED_MODEL = "nomic-embed-text"

DOCS = {
    "refunds": "Students can request a full refund within 14 days of the course start date. After 14 days, no refunds are given.",
    "certificates": "A certificate is issued once a student completes all modules and passes the final assessment with at least 60 percent.",
    "schedule": "Evening classes run Monday to Thursday from 18:00 to 20:00. Weekend classes run on Saturdays from 09:00 to 13:00.",
    "payment": "Fees can be paid in full upfront or in three monthly instalments. Late instalments incur a 5 percent fee.",
    "support": "Student support is available by email on weekdays and replies within one business day.",
    "laptops": "Students need their own laptop with at least 8 GB of RAM. Software is free and installed in the first lesson.",
}


def embed(texts):
    return ollama.embed(model=EMBED_MODEL, input=texts)["embeddings"]


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


doc_ids = list(DOCS)
doc_vectors = embed([DOCS[i] for i in doc_ids])


def retrieve(question, k=1):
    q_vector = embed([question])[0]
    ranked = sorted(
        ((cosine(q_vector, v), i) for v, i in zip(doc_vectors, doc_ids)),
        reverse=True,
    )
    return ranked[:k]

def invalid_citations(reply):
    """Citations that point at a source id which does not exist."""
    cited = re.findall(r"\[([^\]]+)\]", reply)
    return [c for c in cited if c not in DOCS]


def answer(question, verbose=True):
    hits = retrieve(question)
    if verbose:
        print("  Retrieved:", ", ".join(f"{i} ({s:.3f})" for s, i in hits))

    sources = "\n".join(f"[{i}] {DOCS[i]}" for _, i in hits)
    response = ollama.chat(
        model=CHAT_MODEL,
        messages=[
            {
                "role": "system",
                                "content": (
                    "Answer the question using ONLY the sources below. "
                    "After each claim, cite the id shown in square brackets at "
                    "the start of the source you used, copied exactly. "
                    "If the sources only partly answer the question, state what "
                    "they do say, with its citation, instead of refusing. "
                    "If the sources do not contain the answer at all, "
                    "reply exactly: I don't know based on the available documents.\n\n"
                    "Sources:\n" + sources
                ),
            },
            {"role": "user", "content": question},
        ],
        think=False,
    )
    reply = response["message"]["content"]
    bad = invalid_citations(reply)
    if bad:
        reply += f"\n[WARNING: citations that do not exist: {', '.join(bad)}]"
    return reply


QUESTIONS = [
    "Can I get my money back if I quit after three weeks?",
    "What time are the Saturday classes?",
    "Do you offer a cooking course?",
    "If I pay late, what happens, and can I still pay in instalments?",
]

if __name__ == "__main__":
    for q in QUESTIONS:
        print("\nQ:", q)
        print("A:", answer(q))