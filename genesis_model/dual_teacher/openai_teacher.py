from __future__ import annotations
import os
from .http_client import JSONHTTPClient, ProviderError
from .types import TaskRequest, TeacherAnswer

class OpenAITeacher:
    provider="openai"
    def __init__(self, model_id: str | None=None, reasoning_effort: str="xhigh", timeout: float=90.0):
        self.model_id=model_id or os.getenv("GENESIS_OPENAI_MODEL", "gpt-6.3-astra")
        self.reasoning_effort=reasoning_effort
        self.client=JSONHTTPClient("openai", os.getenv("OPENAI_BASE_URL","https://api.openai.com/v1"), "OPENAI_API_KEY", {}, timeout)

    def list_models(self) -> dict: return self.client.request("GET","/models").data

    def healthcheck(self) -> dict:
        try:
            data=self.list_models(); ids=[m.get("id") for m in data.get("data",[]) if isinstance(m,dict)]
            return {"provider":self.provider,"available":self.model_id in ids,"configured_model":self.model_id,"listed_models":len(ids)}
        except ProviderError as exc:
            return {"provider":self.provider,"available":False,"configured_model":self.model_id,"error":str(exc)}

    def answer(self, task: TaskRequest) -> TeacherAnswer:
        payload={"model":self.model_id,"input":[{"role":"user","content":[{"type":"input_text","text":task.prompt}]}],
                 "max_output_tokens":task.max_output_tokens,"reasoning":{"effort":self.reasoning_effort}}
        response = self.client.request("POST", "/responses", payload)
        result = response.data
        chunks=[]
        for item in result.get("output",[]):
            if not isinstance(item,dict): continue
            for part in item.get("content",[]):
                if isinstance(part,dict) and part.get("type") in {"output_text","text"}: chunks.append(part.get("text",""))
        text="\n".join(chunks).strip(); usage=result.get("usage",{})
        if not text: raise ProviderError(self.provider,"OpenAI returned no output_text")
        return TeacherAnswer(self.provider,self.model_id,text,result.get("id"),usage.get("input_tokens"),usage.get("output_tokens"),response.latency_ms)
