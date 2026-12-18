#!/usr/bin/env python3
"""Production Bare-Metal Metal 4.1 HTTP Server for ddalcu/Qwen3.8-27B-MLX-Serve-8bit (MLX8 g64 + Q4_0 DFlash2 + 4-Branch Adaptive Tree + Batched c2..c4)."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import ctypes
import json
import os
import queue
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from transformers import AutoTokenizer

STOP_IDS = {248044, 248046}
TOK_THINK_OPEN = 248068
TOK_THINK_CLOSE = 248069


class Qwen38MetalLib:
    def __init__(self, dylib_path: str, model_dir: str, metallib_path: str,
                 dflash_dir: str = "", solospec_dir: str = "", max_ctx: int = 32768):
        self.lib = ctypes.CDLL(dylib_path)

        self.lib.qwen38_set_qos_interactive.argtypes = []
        self.lib.qwen38_set_qos_interactive.restype = None

        self.lib.qwen38_create_v2.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32]
        self.lib.qwen38_create_v2.restype = ctypes.c_void_p

        self.lib.qwen38_destroy.argtypes = [ctypes.c_void_p]
        self.lib.qwen38_destroy.restype = None

        self.lib.qwen38_slot_prefill.argtypes = [
            ctypes.c_void_p, ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32), ctypes.c_uint32,
            ctypes.c_float, ctypes.c_int32, ctypes.c_float, ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int32),
        ]
        self.lib.qwen38_slot_prefill.restype = ctypes.c_int32

        self.lib.qwen38_slot_save_prefix.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        self.lib.qwen38_slot_save_prefix.restype = None

        self.lib.qwen38_slot_release.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        self.lib.qwen38_slot_release.restype = None

        self.lib.qwen38_step_c1.argtypes = [
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ]
        self.lib.qwen38_step_c1.restype = ctypes.c_int32

        self.lib.qwen38_step_batch.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ]
        self.lib.qwen38_step_batch.restype = ctypes.c_int32

        self.lib.qwen38_get_dflash_stats.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ]
        self.lib.qwen38_get_dflash_stats.restype = None

        self.handle = self.lib.qwen38_create_v2(
            model_dir.encode("utf-8"),
            metallib_path.encode("utf-8"),
            dflash_dir.encode("utf-8"),
            solospec_dir.encode("utf-8"),
            ctypes.c_uint32(max_ctx),
        )
        if not self.handle:
            raise RuntimeError("qwen38_create_v2 failed!")

    def stats(self) -> Dict[str, Any]:
        c, p, a, e = ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint64(0)
        if self.handle:
            self.lib.qwen38_get_dflash_stats(
                self.handle, ctypes.byref(c), ctypes.byref(p), ctypes.byref(a), ctypes.byref(e)
            )
        return {
            "cycles": c.value,
            "proposed": p.value,
            "accepted": a.value,
            "emitted": e.value,
            "mean_emit": round(e.value / c.value, 3) if c.value else 0.0,
            "accept_pct": round(100.0 * a.value / p.value, 2) if p.value else 0.0,
        }

    def close(self):
        if self.handle:
            self.lib.qwen38_destroy(self.handle)
            self.handle = None


@dataclass
class ActiveReq:
    req_id: str
    prompt_ids: List[int]
    max_tokens: int
    temperature: float
    top_k: int
    top_p: float
    seed: int
    starts_in_think: bool
    loop: asyncio.AbstractEventLoop
    out_q: asyncio.Queue
    slot: int = -1
    cached_tokens: int = 0
    gen_count: int = 0
    finished: bool = False
    finish_reason: str = "length"


class Scheduler:
    MAX_SLOTS = 4

    def __init__(self, engine: Qwen38MetalLib, model_name: str):
        self.engine = engine
        self.model_name = model_name
        self.pending: queue.Queue[ActiveReq] = queue.Queue()
        self.stop_event = threading.Event()
        self.worker = threading.Thread(target=self._run_loop, daemon=True)
        self.worker.start()

    def submit(self, req: ActiveReq):
        self.pending.put(req)

    def stop(self):
        self.stop_event.set()
        self.worker.join(timeout=10.0)

    def _emit_token(self, req: ActiveReq, tok_id: int) -> bool:
        if tok_id in STOP_IDS:
            req.finished = True
            req.finish_reason = "stop"
            return True
        req.gen_count += 1
        req.loop.call_soon_threadsafe(req.out_q.put_nowait, ("tok", tok_id))
        if req.gen_count >= req.max_tokens:
            req.finished = True
            req.finish_reason = "length"
            return True
        return False

    def _finish_req(self, req: ActiveReq, active_map: Dict[int, ActiveReq]):
        if req.slot >= 0:
            self.engine.lib.qwen38_slot_release(self.engine.handle, req.slot)
            active_map.pop(req.slot, None)
            req.slot = -1
        usage = {
            "prompt_tokens": len(req.prompt_ids),
            "completion_tokens": req.gen_count,
            "total_tokens": len(req.prompt_ids) + req.gen_count,
            "prompt_tokens_details": {"cached_tokens": req.cached_tokens},
        }
        req.loop.call_soon_threadsafe(req.out_q.put_nowait, ("done", (req.finish_reason, usage)))

    def _admit_pending(self, active: Dict[int, ActiveReq]):
        while len(active) < self.MAX_SLOTS:
            try:
                req = self.pending.get_nowait()
            except queue.Empty:
                break
            free_slot = next(s for s in range(self.MAX_SLOTS) if s not in active)
            req.slot = free_slot
            arr = (ctypes.c_int32 * len(req.prompt_ids))(*req.prompt_ids)
            cached = ctypes.c_uint32(0)
            pf_ms = ctypes.c_double(0.0)
            first_tok = ctypes.c_int32(0)
            rc = self.engine.lib.qwen38_slot_prefill(
                self.engine.handle, free_slot, arr, len(req.prompt_ids),
                ctypes.c_float(req.temperature), ctypes.c_int32(req.top_k),
                ctypes.c_float(req.top_p), ctypes.c_uint64(req.seed),
                ctypes.byref(cached), ctypes.byref(pf_ms), ctypes.byref(first_tok),
            )
            if rc != 0:
                req.finished = True
                req.slot = -1
                req.loop.call_soon_threadsafe(req.out_q.put_nowait, ("err", f"prefill error rc={rc}"))
                continue
            req.cached_tokens = cached.value
            active[free_slot] = req
            finished_on_first = self._emit_token(req, first_tok.value)
            if len(req.prompt_ids) >= 128:
                self.engine.lib.qwen38_slot_save_prefix(self.engine.handle, free_slot)
            if finished_on_first:
                self._finish_req(req, active)

    def _run_loop(self):
        # Pin Metal scheduler & CPU verify thread to M5 Ultra P-cores (QOS_CLASS_USER_INTERACTIVE)!
        self.engine.lib.qwen38_set_qos_interactive()
        active: Dict[int, ActiveReq] = {}
        out_c1 = (ctypes.c_int32 * 32)()
        cnt_c1 = ctypes.c_int32(0)
        slot_arr = (ctypes.c_int32 * self.MAX_SLOTS)()
        out_batch = (ctypes.c_int32 * (self.MAX_SLOTS * 8))()
        cnt_batch = (ctypes.c_int32 * self.MAX_SLOTS)()

        while not self.stop_event.is_set():
            if not active:
                try:
                    first = self.pending.get(timeout=0.02)
                except queue.Empty:
                    continue
                self.pending.put(first)
                time.sleep(0.001)

            self._admit_pending(active)
            if not active:
                continue

            if len(active) == 1:
                slot, req = next(iter(active.items()))
                rem = req.max_tokens - req.gen_count
                rc = self.engine.lib.qwen38_step_c1(
                    self.engine.handle, slot, rem, out_c1, ctypes.byref(cnt_c1)
                )
                if rc != 0:
                    req.finished = True
                    self._finish_req(req, active)
                    continue
                for i in range(cnt_c1.value):
                    if self._emit_token(req, out_c1[i]):
                        self._finish_req(req, active)
                        break
            else:
                slots = sorted(active.keys())
                B = len(slots)
                for i, s in enumerate(slots):
                    slot_arr[i] = s
                rc = self.engine.lib.qwen38_step_batch(
                    self.engine.handle, slot_arr, B, out_batch, cnt_batch
                )
                if rc != 0:
                    for s in list(slots):
                        req = active[s]
                        req.finished = True
                        self._finish_req(req, active)
                    continue
                for i, s in enumerate(slots):
                    req = active[s]
                    cnt = cnt_batch[i]
                    for k in range(cnt):
                        if self._emit_token(req, out_batch[i * 8 + k]):
                            self._finish_req(req, active)
                            break


class IncrementalThinkDecoder:
    def __init__(self, tok: Any, starts_in_think: bool):
        self.tok = tok
        self.in_think = starts_in_think
        self.think_ids: List[int] = []
        self.content_ids: List[int] = []
        self.think_text = ""
        self.content_text = ""

    def push(self, tok_id: int) -> tuple[str, str]:
        if tok_id == TOK_THINK_OPEN:
            self.in_think = True
            return "", ""
        if tok_id == TOK_THINK_CLOSE:
            self.in_think = False
            return "", ""
        if self.in_think:
            self.think_ids.append(tok_id)
            full = self.tok.decode(self.think_ids, skip_special_tokens=True)
            delta = full[len(self.think_text):]
            self.think_text = full
            return delta, ""
        else:
            self.content_ids.append(tok_id)
            full = self.tok.decode(self.content_ids, skip_special_tokens=True)
            delta = full[len(self.content_text):]
            self.content_text = full
            return "", delta


def create_app(model_dir: str, dylib_path: str, metallib_path: str,
               dflash_dir: str, solospec_dir: str, max_ctx: int, model_name: str) -> FastAPI:
    state: Dict[str, Any] = {}

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
        eng = Qwen38MetalLib(dylib_path, model_dir, metallib_path,
                             dflash_dir=dflash_dir, solospec_dir=solospec_dir, max_ctx=max_ctx)
        sched = Scheduler(eng, model_name)
        state["tok"] = tok
        state["eng"] = eng
        state["sched"] = sched
        state["model_name"] = model_name
        state["model_dir"] = model_dir
        yield
        sched.stop()
        eng.close()

    app = FastAPI(lifespan=lifespan)

    @app.get("/health")
    async def health():
        return {"status": "ok", "engine": "qwen38-27b-metal", "dflash2": state["eng"].stats()}

    @app.get("/stats")
    async def stats():
        return {"engine": "qwen38-27b-metal", "dflash2": state["eng"].stats()}

    @app.get("/v1/models")
    async def list_models():
        return {
            "object": "list",
            "data": [
                {"id": state["model_name"], "object": "model", "owned_by": "qwen38-27b-metal"},
                {"id": "sabicap/qwen3.8-27b", "object": "model", "owned_by": "qwen38-27b-metal"},
            ],
        }

    def format_messages(messages: List[Dict[str, Any]], chat_template_kwargs: Optional[Dict[str, Any]],
                        tools: Optional[List[Any]]) -> tuple[List[int], bool]:
        tok = state["tok"]
        norm_msgs = []
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "")
            if isinstance(content, list):
                content = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
            norm_msgs.append({"role": role, "content": content})
        kw = dict(chat_template_kwargs or {})
        enable_thinking = kw.pop("enable_thinking", True)
        if tools:
            kw["tools"] = tools
        prompt_str = tok.apply_chat_template(
            norm_msgs, tokenize=False, add_generation_prompt=True,
            enable_thinking=enable_thinking, **kw
        )
        ids = tok.encode(prompt_str, add_special_tokens=False)
        tail = ids[-4:] if len(ids) >= 4 else ids
        starts_in_think = (TOK_THINK_OPEN in tail and TOK_THINK_CLOSE not in tail)
        return ids, starts_in_think

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        body = await request.json()
        messages = body.get("messages") or []
        if not messages:
            raise HTTPException(status_code=400, detail="messages required")
        max_tokens = int(body.get("max_completion_tokens") or body.get("max_tokens") or 2048)
        temperature = float(body.get("temperature", 0.0))
        top_p = float(body.get("top_p", 0.95 if temperature > 0 else 1.0))
        top_k = int(body.get("top_k", 20 if temperature > 0 else 0))
        seed = int(body.get("seed") or (time.time_ns() & 0xFFFFFFFFFFFF))
        stream = bool(body.get("stream", False))
        model_id = body.get("model") or state["model_name"]

        prompt_ids, starts_in_think = format_messages(
            messages, body.get("chat_template_kwargs"), body.get("tools")
        )
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()
        req_id = f"chatcmpl-{uuid.uuid4().hex[:20]}"
        req = ActiveReq(
            req_id=req_id, prompt_ids=prompt_ids, max_tokens=max_tokens,
            temperature=temperature, top_k=top_k, top_p=top_p, seed=seed,
            starts_in_think=starts_in_think, loop=loop, out_q=q,
        )
        state["sched"].submit(req)

        if not stream:
            dec = IncrementalThinkDecoder(state["tok"], starts_in_think)
            finish_reason = "length"
            usage = {}
            while True:
                kind, payload = await q.get()
                if kind == "tok":
                    dec.push(payload)
                elif kind == "done":
                    finish_reason, usage = payload
                    break
                elif kind == "err":
                    raise HTTPException(status_code=500, detail=str(payload))
            msg: Dict[str, Any] = {"role": "assistant", "content": dec.content_text}
            if dec.think_text:
                msg["reasoning_content"] = dec.think_text
            return JSONResponse({
                "id": req_id, "object": "chat.completion", "created": int(time.time()),
                "model": model_id,
                "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
                "usage": usage,
            })

        async def sse_gen():
            dec = IncrementalThinkDecoder(state["tok"], starts_in_think)
            created = int(time.time())
            first = True
            while True:
                kind, payload = await q.get()
                if kind == "tok":
                    dr, dc = dec.push(payload)
                    delta: Dict[str, Any] = {}
                    if first:
                        delta["role"] = "assistant"
                        first = False
                    if dr:
                        delta["reasoning_content"] = dr
                    if dc:
                        delta["content"] = dc
                    if delta:
                        chunk = {
                            "id": req_id, "object": "chat.completion.chunk",
                            "created": created, "model": model_id,
                            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                        }
                        yield f"data: {json.dumps(chunk)}\n\n"
                elif kind == "done":
                    finish_reason, usage = payload
                    chunk = {
                        "id": req_id, "object": "chat.completion.chunk",
                        "created": created, "model": model_id,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                        "usage": usage,
                    }
                    yield f"data: {json.dumps(chunk)}\n\n"
                    yield "data: [DONE]\n\n"
                    break
                elif kind == "err":
                    yield f"data: {json.dumps({'error': str(payload)})}\n\n"
                    break

        return StreamingResponse(sse_gen(), media_type="text/event-stream")

    @app.post("/v1/messages")
    async def anthropic_messages(request: Request):
        body = await request.json()
        msgs = []
        sys_txt = body.get("system")
        if isinstance(sys_txt, str) and sys_txt:
            msgs.append({"role": "system", "content": sys_txt})
        elif isinstance(sys_txt, list):
            msgs.append({"role": "system", "content": "".join(p.get("text", "") for p in sys_txt if isinstance(p, dict))})
        for m in body.get("messages") or []:
            msgs.append(m)
        max_tokens = int(body.get("max_tokens", 1024))
        temperature = float(body.get("temperature", 0.0))
        top_p = float(body.get("top_p", 0.95 if temperature > 0 else 1.0))
        top_k = int(body.get("top_k", 20 if temperature > 0 else 0))
        model_id = body.get("model") or state["model_name"]
        enable_thinking = bool(body.get("thinking", {}).get("type") == "enabled")
        stream = bool(body.get("stream", False))

        prompt_ids, starts_in_think = format_messages(msgs, {"enable_thinking": enable_thinking}, None)
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()
        req_id = f"msg_{uuid.uuid4().hex[:20]}"
        req = ActiveReq(
            req_id=req_id, prompt_ids=prompt_ids, max_tokens=max_tokens,
            temperature=temperature, top_k=top_k, top_p=top_p,
            seed=(time.time_ns() & 0xFFFFFFFFFFFF),
            starts_in_think=starts_in_think, loop=loop, out_q=q,
        )
        state["sched"].submit(req)

        if not stream:
            dec = IncrementalThinkDecoder(state["tok"], starts_in_think)
            finish_reason = "length"
            usage = {}
            while True:
                kind, payload = await q.get()
                if kind == "tok":
                    dec.push(payload)
                elif kind == "done":
                    finish_reason, usage = payload
                    break
                elif kind == "err":
                    raise HTTPException(status_code=500, detail=str(payload))
            blocks = []
            if dec.think_text:
                blocks.append({"type": "thinking", "thinking": dec.think_text})
            blocks.append({"type": "text", "text": dec.content_text})
            return JSONResponse({
                "id": req_id, "type": "message", "role": "assistant", "model": model_id,
                "content": blocks,
                "stop_reason": "end_turn" if finish_reason == "stop" else "max_tokens",
                "usage": {"input_tokens": usage.get("prompt_tokens", 0), "output_tokens": usage.get("completion_tokens", 0)},
            })

        async def anth_sse():
            dec = IncrementalThinkDecoder(state["tok"], starts_in_think)
            msg_start = {
                "type": "message_start",
                "message": {
                    "id": req_id, "type": "message", "role": "assistant", "model": model_id,
                    "content": [], "usage": {"input_tokens": len(prompt_ids), "output_tokens": 0},
                },
            }
            yield f"event: message_start\ndata: {json.dumps(msg_start)}\n\n"
            block_idx = -1
            cur_type: Optional[str] = None
            while True:
                kind, payload = await q.get()
                if kind == "tok":
                    dr, dc = dec.push(payload)
                    if dr:
                        if cur_type != "thinking":
                            if cur_type is not None:
                                yield f"event: content_block_stop\ndata: {json.dumps({'type': 'content_block_stop', 'index': block_idx})}\n\n"
                            block_idx += 1
                            cur_type = "thinking"
                            yield f"event: content_block_start\ndata: {json.dumps({'type': 'content_block_start', 'index': block_idx, 'content_block': {'type': 'thinking', 'thinking': ''}})}\n\n"
                        yield f"event: content_block_delta\ndata: {json.dumps({'type': 'content_block_delta', 'index': block_idx, 'delta': {'type': 'thinking_delta', 'thinking': dr}})}\n\n"
                    if dc:
                        if cur_type != "text":
                            if cur_type is not None:
                                yield f"event: content_block_stop\ndata: {json.dumps({'type': 'content_block_stop', 'index': block_idx})}\n\n"
                            block_idx += 1
                            cur_type = "text"
                            yield f"event: content_block_start\ndata: {json.dumps({'type': 'content_block_start', 'index': block_idx, 'content_block': {'type': 'text', 'text': ''}})}\n\n"
                        yield f"event: content_block_delta\ndata: {json.dumps({'type': 'content_block_delta', 'index': block_idx, 'delta': {'type': 'text_delta', 'text': dc}})}\n\n"
                elif kind == "done":
                    finish_reason, usage = payload
                    if cur_type is not None:
                        yield f"event: content_block_stop\ndata: {json.dumps({'type': 'content_block_stop', 'index': block_idx})}\n\n"
                    stop_r = "end_turn" if finish_reason == "stop" else "max_tokens"
                    yield f"event: message_delta\ndata: {json.dumps({'type': 'message_delta', 'delta': {'stop_reason': stop_r}, 'usage': {'output_tokens': usage.get('completion_tokens', 0)}})}\n\n"
                    yield f"event: message_stop\ndata: {json.dumps({'type': 'message_stop'})}\n\n"
                    break
                elif kind == "err":
                    yield f"event: error\ndata: {json.dumps({'type': 'error', 'error': {'message': str(payload)}})}\n\n"
                    break

        return StreamingResponse(anth_sse(), media_type="text/event-stream")

    return app


def main():
    default_model_dir = (
        os.environ.get("QWEN38_MODEL_DIR")
        or os.environ.get("MODEL_DIR")
        or os.path.expanduser("~/models/ddalcu/Qwen3.8-27B-MLX-Serve-8bit")
    )
    default_dflash_dir = (
        os.environ.get("QWEN38_DFLASH_DIR")
        or os.environ.get("DRAFT_DIR")
        or os.path.expanduser("~/models/incoai/Qwen3.8-27B-DFlash2")
    )
    default_solospec_dir = (
        os.environ.get("QWEN38_SOLOSPEC_DIR")
        or os.path.expanduser("~/apps/ai/models/nvidia/Qwen3.8-27B-SoloSpec")
    )
    p = argparse.ArgumentParser(
        description="Bare-metal C++20 / Metal 4.1 + NAX server for ddalcu/Qwen3.8-27B-MLX-Serve-8bit + SoloSpec / DFlash2."
    )
    p.add_argument("--host", default=os.environ.get("QWEN38_HOST", os.environ.get("HOST", "0.0.0.0")), help="Bind host (default: 0.0.0.0, env: HOST or QWEN38_HOST)")
    p.add_argument("--port", type=int, default=int(os.environ.get("QWEN38_PORT", os.environ.get("PORT", "8111"))), help="Bind port (default: 8111, env: PORT or QWEN38_PORT)")
    p.add_argument("--model-dir", default=default_model_dir, help="Path to target model weights (env: MODEL_DIR or QWEN38_MODEL_DIR)")
    p.add_argument("--dflash-dir", default=default_dflash_dir, help="Path to DFlash2 drafter weights; empty string disables DFlash2 (env: DRAFT_DIR or QWEN38_DFLASH_DIR)")
    p.add_argument("--solospec-dir", default=default_solospec_dir, help="Path to SoloSpec adapter+LiteTree weights; empty string disables SoloSpec (env: QWEN38_SOLOSPEC_DIR)")
    p.add_argument("--draft-mode", default=os.environ.get("QWEN38_DRAFT_MODE", "auto"), choices=["auto", "solospec", "dflash2", "none"], help="Draft mode: auto (SoloSpec+N-gram c1 / DFlash2 c2..c4), solospec, dflash2, none")
    p.add_argument("--max-ctx", type=int, default=int(os.environ.get("QWEN38_MAX_CTX", os.environ.get("MAX_CTX", "32768"))), help="Max context length per slot (default: 32768, env: MAX_CTX or QWEN38_MAX_CTX)")
    p.add_argument("--model-name", default=os.environ.get("QWEN38_MODEL_NAME", "qwen3.8-27b"), help="Reported OpenAI/Anthropic model ID (default: qwen3.8-27b)")
    args = p.parse_args()
    os.environ["QWEN38_DRAFT_MODE"] = args.draft_mode

    here = Path(__file__).resolve().parent
    mlib = here / "build" / "qwen38.metallib"
    metal_src = here / "metal" / "kernels_qwen38.metal"
    shader_path = str(mlib) if mlib.exists() else str(metal_src)
    solo_dir = args.solospec_dir if (args.solospec_dir and Path(args.solospec_dir).is_dir() and args.draft_mode in ("auto", "solospec")) else ""
    df_dir = args.dflash_dir if (args.dflash_dir and Path(args.dflash_dir).is_dir() and args.draft_mode in ("auto", "dflash2")) else ""
    app = create_app(
        model_dir=args.model_dir,
        dylib_path=str(here / "build" / "libqwen38_metal.dylib"),
        metallib_path=shader_path,
        dflash_dir=df_dir,
        solospec_dir=solo_dir,
        max_ctx=args.max_ctx,
        model_name=args.model_name,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
