import ollama

MODEL = "qwen3.5:4b"
MAX_STEPS = 5

ORDERS = {"1001": "shipped", "1002": "being packed", "1003": "delivered"}


def get_order_status(order_id: str) -> str:
    """Look up the status of an order by its order ID."""
    status = ORDERS.get(order_id)
    return f"Status of order {order_id}: {status}" if status else "order not found"


def multiply(a: float, b: float) -> str:
    """Multiply two numbers."""
    return f"{a} times {b} equals {a * b}"


def get_course_price(course: str) -> str:
    """Get the price of a course by name."""
    prices = {"python": "R1976.78", "excel": "R1809.10"}
    price = prices.get(course.lower())
    return f"Price of the {course} course: {price}" if price else "course not found"


def get_course_duration(course: str) -> str:
    """Get how long a course takes, by course name."""
    durations = {"python": "8 weeks", "excel": "4 weeks"}
    duration = durations.get(course.lower())
    return f"Duration of the {course} course: {duration}" if duration else "course not found"

def subtract(a: float, b: float) -> str:
    """Subtract b from a."""
    return f"{a} minus {b} equals {round(a - b, 2)}"


TOOLS = {
    "get_order_status": get_order_status,
    "multiply": multiply,
    "get_course_price": get_course_price,
    "get_course_duration": get_course_duration,
    "subtract": subtract,
}


def run_agent(question):
    messages = [
        {
            "role": "system",
             "content":
                "Use the tools to answer. Never guess values a tool can provide. "
                "Never do arithmetic yourself: for any addition, subtraction or "
                "multiplication, you must call the matching tool, even for "
                "simple sums. Use the numbers from earlier tool results."
        },
        {"role": "user", "content": question},
    ]

    for step in range(1, MAX_STEPS + 1):
        response = ollama.chat(
            model=MODEL,
            messages=messages,
            tools=list(TOOLS.values()),
            think=False,
            options={"temperature": 0, "seed": 42},
        )
        message = response["message"]
        messages.append(message)

        if not message.tool_calls:
            return message["content"]

        for call in message.tool_calls:
            name = call.function.name
            args = call.function.arguments
            print(f"Step {step}: calling {name} {args}")
            if name not in TOOLS:
                result = f"Unknown tool: {name}"
            else:
                try:
                    result = TOOLS[name](**args)
                except Exception as error:
                    result = f"Tool error: {error}"
            messages.append({"role": "tool", "tool_name": name, "content": str(result)})

    return "Stopped: reached the step limit without a final answer."


question = (
    "Which costs more, the Python or the Excel course, and by how much?"
)
print("\nFinal answer:", run_agent(question))