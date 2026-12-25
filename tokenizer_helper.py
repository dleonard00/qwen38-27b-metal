#!/usr/bin/env python3
"""Lightweight prompt-only Jinja chat template + HF BPE encoder sidecar for qwen38-http.
Never touched during decode or SSE streaming (0% CPU & 0 GIL during generation).
Move 37 R6: Exact full-prompt + <|im_end|>\n<|im_start|> turn-boundary LRU tokenizer cache (100% bit-exact!).
Supports OpenAI /v1/chat/completions, OpenAI /v1/completions, and Anthropic /v1/messages.
"""
from collections import OrderedDict
import json
import sys
from pathlib import Path
from transformers import AutoTokenizer

TOK_THINK_OPEN = 248068
TOK_THINK_CLOSE = 248069
MAX_CACHE = 16
MAX_CACHE_ITEM_TOKENS = 65536
MAX_CACHE_TOTAL_TOKENS = 262144


def main():
    model_dir = Path(sys.argv[1])
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    full_cache = OrderedDict()   # rendered_str -> list[int]
    pref_cache = OrderedDict()   # prefix_str (ending at <|im_end|>\n or <|im_end|>) -> list[int]

    def put_lru(cache, key, val):
        if len(val) > MAX_CACHE_ITEM_TOKENS:
            return
        cache[key] = val
        cache.move_to_end(key)
        total_toks = sum(len(v) for v in cache.values())
        while len(cache) > MAX_CACHE or (total_toks > MAX_CACHE_TOTAL_TOKENS and len(cache) > 1):
            _, ev = cache.popitem(last=False)
            total_toks -= len(ev)

    def encode_cached(text):
        hit = full_cache.get(text)
        if hit is not None:
            full_cache.move_to_end(text)
            return hit
        best_p = None
        best_ids = None
        for p_str, p_ids in pref_cache.items():
            if text.startswith(p_str) and (best_p is None or len(p_str) > len(best_p)):
                best_p = p_str
                best_ids = p_ids
        if best_p is not None:
            pref_cache.move_to_end(best_p)
            tail = text[len(best_p):]
            ids = best_ids + (tok.encode(tail, add_special_tokens=False) if tail else [])
        else:
            ids = tok.encode(text, add_special_tokens=False)
        put_lru(full_cache, text, ids)
        if 256 <= len(ids) <= MAX_CACHE_ITEM_TOKENS:
            # Cache exact turn-boundary prefix ending at last <|im_end|>\n (before <|im_start|>)
            sp = text.rfind("<|im_end|>\n<|im_start|>")
            if sp > 0:
                sp_end = sp + len("<|im_end|>\n")
                p_str = text[:sp_end]
                if p_str not in pref_cache:
                    # Also check if we can split from an earlier cached prefix
                    p_ids = tok.encode(p_str, add_special_tokens=False)
                    if len(p_ids) <= len(ids) and ids[:len(p_ids)] == p_ids:
                        put_lru(pref_cache, p_str, p_ids)
        return ids

    sys.stdout.write("READY\n")
    sys.stdout.flush()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            body = json.loads(line)
            endpoint = body.get("_endpoint", "openai")
            temperature = float(body.get("temperature", 0.0) or 0.0)
            default_top_p = 0.95 if temperature > 0.0 else 1.0
            default_top_k = 20 if temperature > 0.0 else 0
            top_p = float(body.get("top_p") if body.get("top_p") is not None else default_top_p)
            top_k = int(body.get("top_k") if body.get("top_k") is not None else default_top_k)

            if endpoint == "completions":
                prompt = body.get("prompt", "")
                if isinstance(prompt, list):
                    prompt = prompt[0] if prompt else ""
                ids = encode_cached(str(prompt))
                in_thinking = False
            else:
                messages = list(body.get("messages") or [])
                if endpoint == "anthropic":
                    sys_prompt = body.get("system")
                    if sys_prompt:
                        if isinstance(sys_prompt, list):
                            sys_text = "".join(
                                p.get("text", "") for p in sys_prompt if isinstance(p, dict)
                            )
                        else:
                            sys_text = str(sys_prompt)
                        messages = [{"role": "system", "content": sys_text}] + messages
                norm_msgs = []
                for m in messages:
                    role = m.get("role", "user")
                    content = m.get("content", "")
                    if isinstance(content, list):
                        content = "".join(
                            p.get("text", "") if isinstance(p, dict) else str(p) for p in content
                        )
                    norm_msgs.append({"role": role, "content": content})

                kw = dict(body.get("chat_template_kwargs") or {})
                if endpoint == "anthropic":
                    enable_thinking = bool((body.get("thinking") or {}).get("type") == "enabled")
                else:
                    if body.get("enable_thinking") is not None and "enable_thinking" not in kw:
                        kw["enable_thinking"] = bool(body.get("enable_thinking"))
                    if isinstance(body.get("thinking"), dict):
                        t_type = body["thinking"].get("type", "enabled")
                        kw["enable_thinking"] = (t_type != "disabled")
                    enable_thinking = kw.pop("enable_thinking", True)
                if "reasoning_effort" not in kw:
                    re_val = body.get("reasoning_effort")
                    if re_val is None and isinstance(body.get("reasoning"), dict):
                        re_val = body["reasoning"].get("effort")
                    if re_val is not None:
                        kw["reasoning_effort"] = re_val
                tools = body.get("tools")
                if tools:
                    kw["tools"] = tools

                rendered = tok.apply_chat_template(
                    norm_msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=enable_thinking,
                    **kw,
                )
                ids = encode_cached(rendered)
                tail = ids[-4:] if len(ids) >= 4 else ids
                in_thinking = (TOK_THINK_OPEN in tail and TOK_THINK_CLOSE not in tail)

            stop = body.get("stop_sequences" if endpoint == "anthropic" else "stop") or []
            if isinstance(stop, str):
                stop = [stop]
            max_toks = int(body.get("max_completion_tokens") or body.get("max_tokens") or (1024 if endpoint == "anthropic" else 2048))
            out = {
                "ids": ids,
                "in_thinking": in_thinking,
                "stream": bool(body.get("stream", False)),
                "max_tokens": max_toks,
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k,
                "seed": body.get("seed"),
                "stop": stop,
                "model": body.get("model") or "",
            }
            sys.stdout.write(json.dumps(out) + "\n")
            sys.stdout.flush()
        except Exception as e:
            sys.stdout.write(json.dumps({"error": str(e)}) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
