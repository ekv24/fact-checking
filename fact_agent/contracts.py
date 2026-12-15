from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Claim(Contract):
    quote: str = Field(min_length=1)
    text: str = Field(min_length=1)
    kind: Literal["fact", "opinion", "unverifiable"]
    slots: list[str]


class Extraction(Contract):
    claims: list[Claim]


class Query(Contract):
    q: str = Field(min_length=1, max_length=300)
    intent: str


class WebQueryPlan(Contract):
    yandex: list[Query] = Field(min_length=1)


class QueryPlan(WebQueryPlan):
    telegram: list[Query] = Field(min_length=1)


class Decision(Contract):
    candidate_id: str = Field(max_length=8)
    decision: Literal["keep", "reject", "uncertain"]
    reason: str = Field(min_length=1, max_length=250)


class Critique(Contract):
    decisions: list[Decision]


class Passage(Contract):
    candidate_id: str = Field(max_length=8)
    quote: str = Field(min_length=1, max_length=700)
    stance: Literal["supports", "refutes", "context"]
    direct: bool
    covers_conditions: bool
    rationale: str = Field(min_length=1, max_length=300)


class EvidenceBatch(Contract):
    passages: list[Passage]


class Candidate(Contract):
    id: str
    source_id: str
    url: str
    text: str
    published_at: str | None = None
    text_offset: int = 0
    edited_at: str | None = None
    forwarded: bool = False
    excerpt_info: dict = Field(default_factory=dict)


class SearchResult(Contract):
    candidates: list[Candidate] = Field(default_factory=list)
    steps: list[dict] = Field(default_factory=list)

    @property
    def complete(self):
        return bool(self.steps) and all(s["status"] in {"ok", "empty", "filtered"} for s in self.steps)

    @property
    def only_read_failures(self):
        failures = [s for s in self.steps if s["status"] not in {"ok", "empty", "filtered"}]
        return bool(failures) and all(s.get("operation") == "read" for s in failures)
