import re

_TOKEN = re.compile(r"[A-Za-z0-9]+|[^A-Za-z0-9\s]")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text)
