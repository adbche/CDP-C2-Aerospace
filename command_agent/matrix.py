"""Experiment matrix helpers: seed injection and variant parsing."""

from __future__ import annotations

import re
from pathlib import Path


SEED_RE = re.compile(r"(?m)^(\s*random_seed\s+)\d+\s*$")


def materialize_scenario(source: str | Path, seed: int, output: str | Path) -> Path:
    """Copy a scenario and replace its random_seed line."""
    if type(seed) is not int or seed < 1:
        raise ValueError("INVALID_SEED")
    source = Path(source)
    output = Path(output)
    text = source.read_text(encoding="utf-8")
    if SEED_RE.search(text):
        text = SEED_RE.sub(lambda match: f"{match.group(1)}{seed}", text, count=1)
    else:
        text = text.rstrip() + f"\n\nrandom_seed {seed}\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text, encoding="utf-8")
    return output


def parse_variant(name: str) -> tuple[str, bool]:
    value = name.strip()
    knowledge = value.endswith("+kb")
    if knowledge:
        value = value[:-3]
    if value not in {"rule", "deepseek"}:
        raise ValueError(f"INVALID_VARIANT:{name}")
    return value, knowledge
