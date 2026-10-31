def calculate(expression: str) -> float:
    # BUG: forces integer division everywhere
    return float(eval(expression.replace("/", "//"), {"__builtins__": {}}, {}))
