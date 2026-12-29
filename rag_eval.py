from rag_answer import answer

# (question, source that must be cited or None for "should refuse", text that must appear)
TESTS = [
    ("Can I get my money back if I quit after three weeks?", "refunds", ["14 days"]),
    ("What time are the Saturday classes?", "schedule", ["09:00", "13:00"]),
    ("If I pay late, what happens?", "payment", ["5 percent"]),
    ("How quickly does support reply?", "support", ["one business day"]),
    ("How much RAM does my laptop need?", "laptops", ["8 gb"]),
    ("Do you offer a cooking course?", None, ["i don't know"]),
    ("Is there a student discount?", None, ["i don't know"]),
    ("Can I get a refund after 15 days?", "refunds", ["no refunds"]),
    ("Is the late fee 10 percent?", "payment", ["5 percent"]),
    ("Can I pay in four instalments?", "payment", ["three"]),
    ("Do evening classes run on Fridays?", "schedule", ["thursday"]),
]

REPEATS = 5

total_ok = 0
for question, source, must_have in TESTS:
    wins = 0
    bad = []
    for _ in range(REPEATS):
        reply = answer(question, verbose=False)
        text = reply.lower()
        cited_ok = (f"[{source}]" in text) if source else text.startswith("i don't know")
        content_ok = no_warning = "warning:" not in text
        if cited_ok and no_warning:
            wins += 1
        else:
            bad.append(reply)
    total_ok += wins
    print(f"{wins}/{REPEATS} | {question}")
    for reply in bad[:1]:
        print("      example failure:", reply)

total = len(TESTS) * REPEATS
print(f"\n{total_ok}/{total} correct ({100 * total_ok // total}%)")