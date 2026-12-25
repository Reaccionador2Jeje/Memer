"""Native, bounded tools for Memer agents. No external API required."""
from __future__ import annotations
import ast
import json
import math
import operator
from dataclasses import dataclass
from typing import Callable, Any

OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: operator.truediv, ast.Mod: operator.mod, ast.FloorDiv: operator.floordiv}

def calculate(expression: str) -> float:
    if not isinstance(expression, str) or len(expression) > 256:
        raise ValueError("Invalid expression")
    tree = ast.parse(expression, mode="eval")
    if sum(1 for _ in ast.walk(tree)) > 64:
        raise ValueError("Expression too complex")
    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            value = node.value
        elif isinstance(node, ast.UnaryOp) and type(node.op) in (ast.UAdd, ast.USub):
            value = visit(node.operand) * (-1 if isinstance(node.op, ast.USub) else 1)
        elif isinstance(node, ast.BinOp) and type(node.op) in OPS:
            value = OPS[type(node.op)](visit(node.left), visit(node.right))
        else:
            raise ValueError("Unsupported expression")
        if abs(value) > 1e100 or not math.isfinite(value):
            raise ValueError("Numeric limit exceeded")
        return value
    return visit(tree.body)

@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict
    handler: Callable[..., Any]

class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool):
        if tool.name in self._tools:
            raise ValueError("Duplicate tool")
        self._tools[tool.name] = tool

    def definitions(self):
        return [{"type": "function", "function": {"name": t.name,
                 "description": t.description, "parameters": t.parameters}}
                for t in self._tools.values()]

    def execute(self, name: str, arguments: dict):
        try:
            if name not in self._tools:
                raise ValueError("Unknown tool")
            if not isinstance(arguments, dict) or len(json.dumps(arguments)) > 8192:
                raise ValueError("Invalid arguments")
            tool = self._tools[name]
            props = tool.parameters.get("properties", {})
            if set(arguments) - set(props) or set(tool.parameters.get("required", [])) - set(arguments):
                raise ValueError("Unexpected or missing arguments")
            for key, value in arguments.items():
                if props[key].get("type") == "string" and not isinstance(value, str):
                    raise ValueError("Expected string")
            result = tool.handler(**arguments)
            if len(json.dumps(result)) > 32768:
                raise ValueError("Result too large")
            return {"ok": True, "result": result}
        except Exception as exc:
            return {"ok": False, "error": str(exc)[:256]}

def default_registry():
    registry = ToolRegistry()
    registry.register(Tool("calculate", "Evaluate basic arithmetic safely",
        {"type": "object", "properties": {"expression": {"type": "string"}},
         "required": ["expression"], "additionalProperties": False}, calculate))
    registry.register(Tool("text_stats", "Count characters, words and lines",
        {"type": "object", "properties": {"text": {"type": "string"}},
         "required": ["text"], "additionalProperties": False},
        lambda text: {"characters": len(text), "words": len(text.split()),
                      "lines": len(text.splitlines())}))
    return registry

def run_agent(generate, messages, registry=None, max_steps=4):
    """Provider-neutral agent loop. generate(messages, tools) returns a dict."""
    if not 1 <= max_steps <= 8:
        raise ValueError("Invalid step limit")
    registry = registry or default_registry()
    history = list(messages)
    for _ in range(max_steps):
        reply = generate(history, registry.definitions())
        calls = reply.get("tool_calls", [])
        if not calls:
            return {"status": "complete", "message": reply, "history": history}
        if len(calls) > 4:
            raise ValueError("Too many tool calls")
        history.append(reply)
        for call in calls:
            fn = call["function"]
            try:
                args = fn["arguments"]
                if isinstance(args, str):
                    args = json.loads(args)
                result = registry.execute(fn["name"], args)
            except (ValueError, KeyError, TypeError):
                result = {"ok": False, "error": "Invalid tool call"}
            history.append({"role": "tool", "tool_call_id": call["id"],
                            "content": json.dumps(result, ensure_ascii=False)})
    return {"status": "step_limit", "history": history}
