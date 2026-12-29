import ollama

MODEL = "qwen3.5:4b"

ORDERS = {"1001": "shipped", "1002": "being packed", "1003": "delivered"}


def get_order_status(order_id: str) -> str:
    """Look up the status of an order by its order ID."""
    return ORDERS.get(order_id, "order not found")


def multiply(a: float, b: float) -> float:
    """Multiply two numbers."""
    return a * b


TOOLS = {"get_order_status": get_order_status, "multiply": multiply}

messages = [
    {
        "role": "user",
        "content": "What's the status of order 1002, and what is 37 times 49?",
    }
]

response = ollama.chat(
    model=MODEL,
    messages=messages,
    tools=list(TOOLS.values()),
    think=False,
    options={"temperature": 0, "seed": 42},
)
messages.append(response["message"])

for call in response["message"].tool_calls or []:
    name = call.function.name
    args = call.function.arguments
    print("Model wants to call:", name, args)
    result = TOOLS[name](**args)
    messages.append({"role": "tool", "tool_name": name, "content": str(result)})

final = ollama.chat(
    model=MODEL,
    messages=messages,
    tools=list(TOOLS.values()),
    think=False,
    options={"temperature": 0, "seed": 42},
)
print("\nAnswer:", final["message"]["content"])