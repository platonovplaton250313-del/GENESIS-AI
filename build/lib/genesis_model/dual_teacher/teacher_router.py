from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .types import TaskRequest, TeacherAnswer


@dataclass
class RoutePolicy:
    allow_remote: bool = False
    allow_fallback: bool = True
    max_input_tokens: int = 20000
    max_output_tokens: int = 4096
    estimated_cost_limit_usd: float = 0.0
    # Cost estimates are intentionally unavailable unless the caller supplies current rates.
    input_usd_per_million: dict[str, float] | None = None
    output_usd_per_million: dict[str, float] | None = None


class TeacherRouter:
    def __init__(self, claude: Any, openai: Any, policy: RoutePolicy | None = None):
        self.providers = {"claude": claude, "openai": openai}
        self.policy = policy or RoutePolicy()

    def healthcheck(self) -> dict:
        return {name: provider.healthcheck() for name, provider in self.providers.items()}

    def _estimate_cost(self, provider: str, task: TaskRequest) -> float | None:
        policy = self.policy
        if policy.input_usd_per_million is None or policy.output_usd_per_million is None:
            return None
        if provider not in policy.input_usd_per_million or provider not in policy.output_usd_per_million:
            return None
        return (
            task.estimated_input_tokens * policy.input_usd_per_million[provider] / 1e6
            + task.max_output_tokens * policy.output_usd_per_million[provider] / 1e6
        )

    def _eligible(self, provider: str, task: TaskRequest) -> bool:
        policy = self.policy
        if provider not in self.providers or not policy.allow_remote:
            return False
        if task.data_classification != "public":
            return False
        if task.estimated_input_tokens > policy.max_input_tokens:
            return False
        if task.max_output_tokens > policy.max_output_tokens:
            return False
        if policy.estimated_cost_limit_usd <= 0:
            return False
        cost = self._estimate_cost(provider, task)
        if cost is None or cost > policy.estimated_cost_limit_usd:
            return False
        try:
            health = self.providers[provider].healthcheck()
        except Exception:
            return False
        return isinstance(health, dict) and health.get("available") is True

    def choose(self, task: TaskRequest) -> list[str]:
        preferred = (
            ["openai", "claude"]
            if task.category in {"math", "reasoning", "programming", "engineering"}
            else ["claude", "openai"]
        )
        return [name for name in preferred if self._eligible(name, task)]

    def run(self, name: str, task: TaskRequest) -> TeacherAnswer:
        if name not in self.providers:
            raise ValueError(f"unknown provider: {name}")
        # Enforce the same policy for direct calls as for routed calls. This
        # prevents callers from bypassing opt-in, classification, token and cost gates.
        if not self._eligible(name, task):
            raise PermissionError("Provider call blocked by remote-access, privacy, availability, token or cost policy")
        answer = self.providers[name].answer(task)
        if not isinstance(answer, TeacherAnswer):
            raise TypeError("provider answer() must return TeacherAnswer")
        adapter_identity = getattr(self.providers[name], "provider", name)
        if answer.provider not in {name, adapter_identity}:
            raise ValueError("provider answer identity does not match the selected adapter")
        if not answer.text.strip():
            raise ValueError("provider returned an empty answer")
        return answer
