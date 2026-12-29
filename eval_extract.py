import ollama
from pydantic import BaseModel
from typing import Literal

MODEL = "qwen3.5:4b"


class Enquiry(BaseModel):
    name: str
    interest: str
    budget_mentioned: bool
    urgency: Literal["low", "medium", "high"]


SYSTEM = (
    "Extract the requested fields from the customer message. "
    "urgency is based on when the customer wants to start or get help. "
    "high: they want it within the next few days, or say urgent/ASAP. "
    "Examples: 'tomorrow', 'by Friday', 'this week', 'start on Monday'. "
    "medium: they want it in roughly 2 to 8 weeks, or want to talk soon. "
    "Examples: 'next week', 'this month', 'in about six weeks'. "
    "low: more than 2 months away, no deadline, or only 'someday' or "
    "'maybe this year'. Examples: 'Q3', 'next year', 'no rush'. "
    "If the message mixes signals, judge by the timeframe they give "
    "rather than by words like 'not urgent'."
)

# (message, expected urgency)
HOLDOUT = [
    ("hey is anyone there?? need help w my website before the weekend", "high"),
    ("We're a school in Durban looking at AI tools for next term.", "medium"),
    ("Not sure yet, still comparing providers, will revert in a few months.", "low"),
    ("Our system is down right now!!", "high"),
    ("Thinking about starting in six weeks, can you send a proposal?", "medium"),
    ("No timeline, just curious what this costs.", "low"),
]
TESTS = [
    ("I need this done by Friday, it's urgent!", "high"),
    ("Just exploring, no rush at all.", "low"),
    ("I'd like to start this month, no budget set yet.", "medium"),
    ("Our system broke today and we need help tomorrow.", "high"),
    ("Maybe next year we'll look at automation.", "low"),
    ("Can we talk next week? It's not urgent but I'd like to get going soon.", "medium"),
    ("Please call me ASAP!!! Our competitor just launched.", "high"),
    ("We might want automation at some point, maybe this year.", "low"),
    ("I'd like a quote this week so we can start on Monday.", "high"),
    ("We're planning for Q3, nothing before then.", "low"),
    ("Could you send details? We're hoping to begin in about six weeks.", "medium"),
]
    
# Choose which set to run: TESTS or HOLDOUT
CASES = HOLDOUT

def extract(text):
    response = ollama.chat(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": text},
        ],
        format=Enquiry.model_json_schema(),
        think=False,
        options={"temperature": 0, "seed": 42},
    )
    raw = response["message"]["content"]
    try:
        return Enquiry.model_validate_json(raw), raw
    except Exception:
        return None, raw


REPEATS = 5

total_passed = 0
for text, expected in CASES:
    results = []
    for _ in range(REPEATS):
        result, raw = extract(text)
        results.append(result.urgency if result else "ERROR")
    correct = results.count(expected)
    total_passed += correct
    print(f"{correct}/{REPEATS} | expected: {expected} | got: {results} | {text}")

total = len(CASES) * REPEATS
print(f"\n{total_passed}/{total} correct ({100 * total_passed // total}%)")