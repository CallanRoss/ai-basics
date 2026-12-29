import math
import ollama

EMBED_MODEL = "nomic-embed-text"
USE_PREFIX = False

DOCS = {
    "refunds": "Students can request a full refund within 14 days of the course start date. After 14 days, no refunds are given.",
    "certificates": "A certificate is issued once a student completes all modules and passes the final assessment with at least 60 percent.",
    "schedule": "Evening classes run Monday to Thursday from 18:00 to 20:00. Weekend classes run on Saturdays from 09:00 to 13:00.",
    "payment": "Fees can be paid in full upfront or in three monthly instalments. Late instalments incur a 5 percent fee.",
    "support": "Student support is available by email on weekdays and replies within one business day.",
    "laptops": "Students need their own laptop with at least 8 GB of RAM. Software is free and installed in the first lesson.",
}

# (question, id of the document that should rank first)
TESTS = [
    ("Can I get my money back if I quit?", "refunds"),
    ("Is it possible to be reimbursed if I withdraw?", "refunds"),
    ("How do I get my certificate?", "certificates"),
    ("What score do I need to pass?", "certificates"),
    ("What time are the Saturday classes?", "schedule"),
    ("Can I pay in instalments?", "payment"),
    ("What happens if I pay late?", "payment"),
    ("Who do I contact if I'm stuck?", "support"),
    ("Do I have to buy my own computer?", "laptops"),
    ("Do you offer a cooking course?", None),  # not covered by any document
]


def embed(texts):
    return ollama.embed(model=EMBED_MODEL, input=texts)["embeddings"]


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


doc_prefix = "search_document: " if USE_PREFIX else ""
query_prefix = "search_query: " if USE_PREFIX else ""

doc_ids = list(DOCS)
doc_vectors = embed([doc_prefix + DOCS[i] for i in doc_ids])

correct = 0
scored = 0
for question, expected in TESTS:
    q_vector = embed([query_prefix + question])[0]
    ranked = sorted(
        ((cosine(q_vector, v), i) for v, i in zip(doc_vectors, doc_ids)),
        reverse=True,
    )
    top_score, top_id = ranked[0]
    margin = top_score - ranked[1][0]

    if expected is None:
        print(f"n/a  | top: {top_id} {top_score:.3f} (no right answer) | {question}")
        continue

    scored += 1
    ok = top_id == expected
    correct += ok
    print(f"{'PASS' if ok else 'FAIL'} | top: {top_id} {top_score:.3f} margin {margin:.3f} | expected: {expected} | {question}")

print(f"\n{correct}/{scored} correct at rank 1 (USE_PREFIX={USE_PREFIX})")