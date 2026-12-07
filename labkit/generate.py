"""Two ways to ask a model for its next message, with one output shape.

  HFBackend      transformers (+ optional LoRA adapter): before export
  ServerBackend  llama-server's OpenAI-compatible API: after export, and the N20 harness path

Both return Reply(text, tool_calls, prompt_tokens, completion_tokens). Tool calls are parsed from the
`<tool_call>{...}</tool_call>` blocks Qwen3 writes (HF), or taken from the server's parsed
`tool_calls` field when llama-server runs with --jinja.
"""
from __future__ import annotations

import json
import re
import time
import urllib.request
from dataclasses import dataclass, field

from . import prompts
from .data import render

TOOL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)


@dataclass
class Reply:
    text: str
    tool_calls: list[dict] = field(default_factory=list)   # [{"name":..., "arguments": {...}}]
    malformed: bool = False                                 # a <tool_call> block that is not valid JSON
    prompt_tokens: int = 0
    completion_tokens: int = 0


def parse(text: str) -> Reply:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    calls, bad = [], False
    for block in TOOL_RE.findall(text):
        try:
            obj = json.loads(block)
            if not isinstance(obj, dict) or "name" not in obj:
                raise ValueError
            args = obj.get("arguments", {})
            if isinstance(args, str):
                args = json.loads(args)
            calls.append({"name": obj["name"], "arguments": args})
        except ValueError:
            bad = True
    if "<tool_call>" in text and not calls:
        bad = True
    content = TOOL_RE.sub("", text).strip()
    return Reply(text=content, tool_calls=calls, malformed=bad)


class HFBackend:
    name = "hf"

    def __init__(self, model_id: str = "Qwen/Qwen3-0.6B", adapter: str | None = None, device: str | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from .device import pick
        self.dev = device or pick().device
        # Qwen3 weights are bf16. Ampere+ runs them in bf16; anything else (T4, MPS, CPU) evaluates in fp32:
        # fp16 can overflow on bf16-trained activations, and 0.6B in fp32 is only 2.4 GB.
        dtype = torch.float32
        if self.dev == "cuda" and torch.cuda.get_device_capability()[0] >= 8:
            dtype = torch.bfloat16
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.tok.padding_side = "left"
        if self.tok.pad_token_id is None:       # some free-track models ship without a pad token
            self.tok.pad_token = self.tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(self.dev)
        if adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, adapter)
        self.model = model.eval()
        self.label = model_id + (f" + {adapter}" if adapter else "")

    def chat(self, batch: list[list[dict]], contract: str, temperature: float = 0.0,
             max_new_tokens: int = 160, seed: int = 0, tools="auto") -> list[Reply]:
        import torch
        texts = [render(self.tok, msgs, contract, add_generation_prompt=True, tools=tools) for msgs in batch]
        enc = self.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.dev)
        torch.manual_seed(seed)
        stops = [self.tok.eos_token_id] + [i for i in [self.tok.convert_tokens_to_ids("<|im_end|>")]
                                           if isinstance(i, int) and i != self.tok.unk_token_id]
        kw = dict(max_new_tokens=max_new_tokens, pad_token_id=self.tok.pad_token_id, eos_token_id=stops)
        kw.update(dict(do_sample=True, temperature=temperature, top_p=0.8, top_k=20) if temperature > 0
                  else dict(do_sample=False, temperature=None, top_p=None, top_k=None))
        with torch.no_grad():
            out = self.model.generate(**enc, **kw)
        replies = []
        n_in = enc["input_ids"].shape[1]
        for i in range(len(batch)):
            gen = out[i, n_in:]
            n_gen = int((gen != self.tok.pad_token_id).sum())
            r = parse(self.tok.decode(gen, skip_special_tokens=True))
            r.prompt_tokens = int(enc["attention_mask"][i].sum())
            r.completion_tokens = n_gen
            replies.append(r)
        return replies


def _to_openai(msgs: list[dict]) -> list[dict]:
    out = []
    for i, m in enumerate(msgs):
        if m.get("tool_calls"):
            out.append({"role": "assistant", "content": m.get("content") or "", "tool_calls": [
                {"id": f"call_{i}", "type": "function",
                 "function": {"name": c["function"]["name"],
                              "arguments": json.dumps(c["function"]["arguments"], ensure_ascii=False)}}
                for c in m["tool_calls"]]})
        elif m["role"] == "tool":
            out.append({"role": "tool", "tool_call_id": f"call_{i - 1}", "content": m["content"]})
        else:
            out.append({"role": m["role"], "content": m["content"]})
    return out


class ServerBackend:
    """llama-server started with --jinja so it applies the chat template stored in the GGUF."""
    name = "server"

    def __init__(self, url: str = "http://127.0.0.1:8090", label: str = "gguf", max_workers: int = 4):
        self.url, self.label, self.max_workers = url.rstrip("/"), label, max_workers

    def _one(self, msgs, contract, temperature, max_new_tokens, seed, tools="auto"):
        body = {"messages": _to_openai(msgs), "temperature": temperature, "max_tokens": max_new_tokens,
                "seed": seed, "chat_template_kwargs": prompts.chat_kwargs()}
        if temperature > 0:
            body.update(top_p=0.8, top_k=20)
        tools = prompts.tools_for(contract) if tools == "auto" else tools
        if tools:
            body["tools"] = tools
        req = urllib.request.Request(self.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=300) as resp:
                    j = json.loads(resp.read())
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(2)
        msg = j["choices"][0]["message"]
        if msg.get("tool_calls"):
            r = Reply(text=(msg.get("content") or "").strip())
            for c in msg["tool_calls"]:
                try:
                    args = c["function"]["arguments"]
                    r.tool_calls.append({"name": c["function"]["name"],
                                         "arguments": json.loads(args) if isinstance(args, str) else args})
                except ValueError:
                    r.malformed = True
        else:
            r = parse(msg.get("content") or "")
        u = j.get("usage", {})
        r.prompt_tokens, r.completion_tokens = u.get("prompt_tokens", 0), u.get("completion_tokens", 0)
        return r

    def chat(self, batch, contract, temperature=0.0, max_new_tokens=160, seed=0, tools="auto"):
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=self.max_workers) as ex:
            # a different seed per request: the k trials of a task must be independent samples, or
            # llama-server returns the same answer k times and pass^k looks better than it is
            return list(ex.map(lambda im: self._one(im[1], contract, temperature, max_new_tokens, seed * 1009 + im[0], tools),
                               enumerate(batch)))
