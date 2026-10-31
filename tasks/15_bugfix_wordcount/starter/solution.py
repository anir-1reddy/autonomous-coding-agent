def word_count(text: str) -> int:
    # BUG: splits only on single spaces
    return len(text.split(" "))
