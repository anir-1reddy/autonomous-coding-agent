def c_to_f(c: float) -> float:
    return c * 9 / 5 + 32


def f_to_c(f: float) -> float:
    # BUG: wrong formula
    return f * 5 / 9 - 32
