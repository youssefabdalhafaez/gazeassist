"""Loads config/vocabulary.yaml (shared by detector prompts, recognizer labels and speech)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from gaze_object_recognition.config import REPO_ROOT

VOCAB_PATH = REPO_ROOT / "config" / "vocabulary.yaml"


@dataclass(frozen=True)
class VocabEntry:
    name: str
    detect: tuple[str, ...]
    clip: tuple[str, ...]
    ar: str = ""

    @property
    def negative(self) -> bool:
        return self.name.startswith("_")


class Vocabulary:
    def __init__(self, entries: list[VocabEntry], templates: list[str]) -> None:
        self.entries = entries
        self.templates = templates
        self._by_name = {e.name.lstrip("_").lower(): e for e in entries}

    @classmethod
    def load(cls, path: Path = VOCAB_PATH) -> "Vocabulary":
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        entries = [
            VocabEntry(str(o["name"]), tuple(o.get("detect") or ()), tuple(o.get("clip") or ()), str(o.get("ar") or ""))
            for o in data["objects"]
        ]
        return cls(entries, list(data.get("clip_templates") or ["a photo of {}."]))

    def detector_prompts(self) -> tuple[list[str], list[str]]:
        """(prompts, names) aligned lists for the detector export."""
        prompts, names = [], []
        for e in self.entries:
            for p in e.detect:
                prompts.append(p)
                names.append(e.name)
        return prompts, names

    def spoken(self, label: str, language: str = "en") -> str:
        e = self._by_name.get(label.lower())
        if language.startswith("ar") and e is not None and e.ar:
            return e.ar
        return label
