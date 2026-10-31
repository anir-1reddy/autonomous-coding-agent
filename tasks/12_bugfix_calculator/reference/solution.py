def calculate(expression: str) -> float:
    return float(eval(expression, {"__builtins__": {}}, {}))
