import ollama

MODEL = "qwen3.5:4b"

ORDERS = {"1001": "shipped", "1002": "being packed", "1003": "delivered"}


def get_order_status(order_id: str) -> str:
    """Look up the status of an order by its order ID."""
    return ORDERS.get(order_id, "order not found")


def multiply(a: float, b: float) -> float:
    """Multiply two numbers."""
    return a * b

def get_course_price(course: str) -> str:
    """Get the price of a course by name."""
    prices = {"python": "R2500", "excel": "R1800"}
    price = prices.get(course.lower())
    return f"Price of the {course} course: {price}" if price else "course not found"


def get_course_duration(course: str) -> str:
    """Get how long a course takes, by course name."""
    durations = {"python": "8 weeks", "excel": "4 weeks"}
    duration = durations.get(course.lower())
    return f"Duration of the {course} course: {duration}" if duration else "course not found"


TOOLS = {
    "get_order_status": get_order_status,
    "multiply": multiply,
    "get_course_price": get_course_price,
    "get_course_duration": get_course_duration,
}

messages = [
    {
        "role": "user",
        "content": "How long is the Python course?"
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

tool_calls = response["message"].tool_calls or []

if not tool_calls:
    # The model answered directly, no tool needed
    print("Answer (no tool used):", response["message"]["content"])
else:
    for call in tool_calls:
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