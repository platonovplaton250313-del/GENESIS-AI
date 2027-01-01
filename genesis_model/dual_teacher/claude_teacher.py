from __future__ import annotations
import os
from .http_client import JSONHTTPClient, ProviderError
from .types import TaskRequest, TeacherAnswer

class ClaudeTeacher:
    provider="anthropic"
    def __init__(self, model_id: str | None=None, timeout: float=45.0):
        self.model_override=model_id or os.getenv("GENESIS_CLAUDE_MODEL")
        self.reasoning_model=os.getenv("GENESIS_CLAUDE_REASONING_MODEL", "claude-fable-5-2")
        self.coding_model=os.getenv("GENESIS_CLAUDE_CODING_MODEL", "claude-opus-5-6")
        self.model_id=self.model_override or self.reasoning_model
        self.client=JSONHTTPClient("anthropic", os.getenv("ANTHROPIC_BASE_URL","https://api.anthropic.com"), "ANTHROPIC_API_KEY",
            {"anthropic-version":os.getenv("ANTHROPIC_VERSION","2026-10-21")}, timeout)

    def list_models(self) -> dict:
        return self.client.request("GET","/v1/models?limit=100").data

    def healthcheck(self) -> dict:
        try:
            data=self.list_models(); ids=[m.get("id") for m in data.get("data",[]) if isinstance(m,dict)]
            candidates=[self.model_override] if self.model_override else [self.reasoning_model,self.coding_model]
            self._available_model_ids=set(ids)
            available=[x for x in candidates if x in ids]
            return {"provider":self.provider,"available":bool(available),"configured_models":candidates,"available_models":available,"listed_models":len(ids)}
        except ProviderError as exc:
            return {"provider":self.provider,"available":False,"configured_model":self.model_id,"error":str(exc)}

    def answer(self, task: TaskRequest) -> TeacherAnswer:
        selected_model=self.model_override or (self.coding_model if task.category in {"programming","coding","engineering","architecture"} else self.reasoning_model)
        available=getattr(self, "_available_model_ids", None)
        if available is not None and selected_model not in available:
            alternate=self.reasoning_model if selected_model == self.coding_model else self.coding_model
            if alternate in available:
                selected_model=alternate
            else:
                raise ProviderError(self.provider, "No configured Claude model is available to this API account")
        result=self.client.request("POST","/v1/messages",{"model":selected_model,"max_tokens":task.max_output_tokens,
            "messages":[{"role":"user","content":task.prompt}]})
        text="\n".join(block.get("text","") for block in result.data.get("content",[]) if isinstance(block,dict) and block.get("type")=="text")
        usage=result.data.get("usage",{})
        if not text.strip(): raise ProviderError(self.provider,"Claude returned an empty text response")
        return TeacherAnswer(self.provider,selected_model,text,result.data.get("id"),usage.get("input_tokens"),usage.get("output_tokens"),result.latency_ms)
