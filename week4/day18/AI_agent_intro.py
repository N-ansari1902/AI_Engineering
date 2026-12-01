"""
AI Agent with Groq (openai/gpt-oss-120b) + two tools
====================================================
Tools
  1. web_search  -> Tavily web search, returns an answer / top results.
  2. calculate   -> safe evaluator for basic math expressions, e.g. "2*2".

Flow
  user query -> Groq chat.completions (tool_choice="auto")
             -> model picks zero or more tools
             -> we run the Python function(s) and return results to the model
             -> model writes the final answer.

Run:
  python AI_agent_intro.py "What is 12 * 8 and who won the 2024 Nobel Peace Prize?"
  (or just run it and type the query at the prompt)
"""

import ast
import json
import operator
import os
import sys

from dotenv import load_dotenv
from groq import Groq
from tavily import TavilyClient

# ---------------------------------------------------------------------------
# Setup: load keys from .env and build the clients
# ---------------------------------------------------------------------------
load_dotenv()

groq = Groq(api_key=os.getenv("GROQ_API_KEY"))
tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

MODEL = "openai/gpt-oss-120b"


# ---------------------------------------------------------------------------
# Tool 1: web search (Tavily)
# ---------------------------------------------------------------------------
def web_search(query: str) -> str:
    """Search the web with Tavily and return an answer / top results."""
    response = tavily.search(query=query, max_results=3, include_answer=True)

    answer = response.get("answer")
    results = response.get("results", [])

    # Prefer Tavily's generated answer, then fall back to raw snippets.
    lines = []
    if answer:
        lines.append(f"Answer: {answer}")
    for r in results:
        title = r.get("title", "")
        content = r.get("content", "")
        url = r.get("url", "")
        lines.append(f"- {title}: {content} ({url})")

    return "\n".join(lines) if lines else "No results found."


# ---------------------------------------------------------------------------
# Tool 2: calculate (safe basic-math evaluator)
# ---------------------------------------------------------------------------
# Only these operators are allowed -- no names, calls, or attributes,
# so arbitrary code can never run.
_ALLOWED_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _eval_node(node):
    """Recursively evaluate a whitelisted AST node."""
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](
            _eval_node(node.left), _eval_node(node.right)
        )
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError(f"Unsupported expression element: {type(node).__name__}")


def calculate(expression: str) -> str:
    """Evaluate a basic math expression like '2*2' or '(3+5)/4'."""
    try:
        tree = ast.parse(expression, mode="eval")
        result = _eval_node(tree)
        return str(result)
    except Exception as exc:  # noqa: BLE001 - surface a readable message
        return f"Error: could not evaluate '{expression}': {exc}"


# ---------------------------------------------------------------------------
# Standard tool schema (OpenAI / Groq function-calling format)
# ---------------------------------------------------------------------------
tools = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Search the web using Tavily. Use this for current events, "
                "facts, people, news, definitions, or anything that needs "
                "up-to-date information from the internet."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query to look up on the web.",
                    }
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": (
                "Evaluate a basic arithmetic expression and return the "
                "numeric result. Supports + - * / // % ** and parentheses. "
                "Use this for any math calculation."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": (
                            "A math expression to evaluate, e.g. '2*2' or '(3+5)/4'."
                        ),
                    }
                },
                "required": ["expression"],
            },
        },
    },
]

# Map tool name -> Python function to execute.
AVAILABLE_TOOLS = {
    "web_search": web_search,
    "calculate": calculate,
}


# ---------------------------------------------------------------------------
# Agent loop
# ---------------------------------------------------------------------------
def run_agent(query: str) -> str:
    """Give the query to the LLM; it decides which tool(s) to call."""
    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful assistant with tools. "
                "Call 'web_search' for factual or current info from the internet, "
                "and 'calculate' for any math. "
                "If no tool is needed, answer directly and concisely."
            ),
        },
        {"role": "user", "content": query},
    ]

    while True:
        response = groq.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=tools,
            tool_choice="auto",
        )

        message = response.choices[0].message
        messages.append(message)

        # No tool requested -> this is the final answer.
        if not message.tool_calls:
            return message.content or ""

        # Execute every requested tool call and feed the results back.
        for tool_call in message.tool_calls:
            name = tool_call.function.name
            try:
                args = json.loads(tool_call.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}

            func = AVAILABLE_TOOLS.get(name)
            result = func(**args) if func else f"Unknown tool: {name}"

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": str(result),
                }
            )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    user_query = " ".join(sys.argv[1:]).strip() or input("Ask me anything: ")
    print("\n--- Query ---")
    print(user_query)
    print("\n--- Answer ---")
    print(run_agent(user_query))
