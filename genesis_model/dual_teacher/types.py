from __future__ import annotations
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

@dataclass(frozen=True)
class TaskRequest:
    prompt: str
    category: str = "general"
    task_id: str = ""
    data_classification: str = "public"
    max_output_tokens: int = 2048
    estimated_input_tokens: int = 0

    def __post_init__(self) -> None:
        if not self.prompt.strip(): raise ValueError("prompt must not be empty")
        if self.data_classification not in {"public", "internal", "private", "restricted"}:
            raise ValueError("unsupported data_classification")
        if type(self.max_output_tokens) is not int or self.max_output_tokens < 1:
            raise ValueError("max_output_tokens must be a positive integer")
        if type(self.estimated_input_tokens) is not int or self.estimated_input_tokens < 0:
            raise ValueError("estimated_input_tokens must be a non-negative integer")

@dataclass
class TeacherAnswer:
    provider: str
    model_id: str
    text: str
    request_id: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_ms: int | None = None
    status: str = "success"
    error: str | None = None
    created_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]: return asdict(self)

@dataclass
class ValidationResult:
    accepted: bool
    reasons: list[str] = field(default_factory=list)
    checks: dict[str, bool] = field(default_factory=dict)
    quality_score: float = 0.0

    def to_dict(self) -> dict[str, Any]: return asdict(self)
