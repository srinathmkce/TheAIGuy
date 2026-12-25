"""Skills: folders with a SKILL.md (frontmatter name/description + instructions), loaded on demand.

Progressive disclosure: only name+description go into the system prompt; the body is read via load_skill.
MLflow side: `register_local_skills()` publishes them to the MLflow Skill Registry (see notebook 10).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from ..config import get_settings


@dataclass
class Skill:
    name: str
    description: str
    body: str
    path: Path


def parse_skill(path: Path) -> Skill:
    text = path.read_text(encoding="utf-8")
    m = re.match(r"---\n(.*?)\n---\n(.*)", text, re.S)
    meta = dict(line.split(": ", 1) for line in m.group(1).splitlines())
    return Skill(meta["name"], meta["description"], m.group(2).strip(), path.parent)


def load_skills(skills_dir: Path | None = None) -> dict[str, Skill]:
    d = skills_dir or get_settings().skills_dir
    return {s.name: s for s in (parse_skill(p) for p in sorted(d.glob("*/SKILL.md")))}


def skills_prompt(skills: dict[str, Skill]) -> str:
    return "\n".join(f"- {s.name}: {s.description}" for s in skills.values())


def register_local_skills(skills_dir: Path | None = None):
    """Register every local skill folder in the MLflow Skill Registry (new version only if content changed)."""
    import mlflow

    out = []
    for s in load_skills(skills_dir).values():
        out.append(mlflow.genai.register_skill(source=str(s.path)))
    return out
