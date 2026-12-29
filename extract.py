import ollama
from pydantic import BaseModel
from typing import Literal

MODEL = "qwen3.5:4b"


class Enquiry(BaseModel):
    name: str
    interest: str
    budget_mentioned: bool
    urgency: Literal["low", "medium", "high"]


text = (
    "Hi, I'm Sipho. I run a small bakery and I'd like to learn how "
    "to automate my orders. I need to get started this month, "
    "but I haven't set a budget yet."
)

response = ollama.chat(
    model=MODEL,
    messages=[
        {
            "role": "system",
            "content": (
                "Extract the requested fields from the customer message. "
                "urgency is high if they need help within days or say urgent, "
                "medium if they want to start within a month or two, "
                "and low if there is no time pressure."
            ),
        },
        {"role": "user", "content": text},
    ],
    format=Enquiry.model_json_schema(),
     think=False,
)

enquiry = Enquiry.model_validate_json(response["message"]["content"])

print(enquiry)
print("Name:", enquiry.name)
print("High urgency?", enquiry.urgency == "high")