"""Формат голден-сета: одна новость на строку JSONL с размеченными тезисами."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Verdict = Literal["supports", "refutes", "insufficient_data"]
Kind = Literal["fact", "opinion", "unverifiable"]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Source(Record):
    kind: Literal["web", "telegram", "constructed"]
    url: str | None = None
    outlet: str | None = None


class Evidence(Record):
    url: str = Field(min_length=8)
    quote: str = Field(min_length=1)
    stance: Literal["supports", "refutes"]
    publisher: str | None = None


class GoldClaim(Record):
    quote: str = Field(min_length=1)
    span: tuple[int, int]
    kind: Kind
    label: Verdict | None
    origin: Literal["natural", "perturbed", "constructed"] = "natural"
    evidence: list[Evidence] = Field(default_factory=list)
    note: str | None = None

    @model_validator(mode="after")
    def label_matches_kind(self):
        if self.kind != "fact" and self.label is not None:
            raise ValueError("мнение и непроверяемое не получают вердикт")
        if self.kind == "fact" and self.label is None:
            raise ValueError("у факта должен быть вердикт")
        if self.label in ("supports", "refutes"):
            if not any(e.stance == self.label for e in self.evidence):
                raise ValueError("для supports/refutes нужна ссылка с той же позицией")
        if self.label == "insufficient_data" and self.evidence:
            raise ValueError("у insufficient_data не бывает решающих ссылок")
        return self


class Annotation(Record):
    status: Literal["draft", "labeled", "checked", "excluded"] = "draft"
    labeled_by: str | None = None
    checked_by: list[str] = Field(default_factory=list)
    excluded_reason: str | None = None


class Task(Record):
    id: str = Field(pattern=r"^[a-z0-9_]+$")
    split: Literal["dev", "test"]
    event_group: str = Field(min_length=1)
    text: str = Field(min_length=1, max_length=16000)
    published_at: str | None = None
    source: Source
    claims: list[GoldClaim]
    annotation: Annotation = Field(default_factory=Annotation)

    @model_validator(mode="after")
    def spans_match_text(self):
        for claim in self.claims:
            start, end = claim.span
            if not 0 <= start < end <= len(self.text) or self.text[start:end] != claim.quote:
                raise ValueError(f"span {claim.span} не совпадает с quote «{claim.quote[:40]}»")
        return self
