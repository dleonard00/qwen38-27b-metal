#!/usr/bin/env python3
"""Full live HTTP Qualification Gate + Exact AR Parity Verifier for qwen38-27b-metal on bottom (port 8111)."""
import argparse
import asyncio
import json
import os
import shutil
import statistics
import subprocess
import time
import httpx

PROMPTS_C1 = [
    ("code_fib", "Write a clean, well-documented Python function that computes the n-th Fibonacci number using fast doubling in O(log n) time, and briefly explain why it works."),
    ("math_dp", "Solve the 0/1 knapsack dynamic programming problem step by step for items (w=2,v=6),(w=2,v=10),(w=3,v=12) with capacity 5, showing the DP table."),
    ("prose_sys", "Explain how modern operating systems implement virtual memory, page tables, TLBs, and copy-on-write fork in three concise paragraphs."),
    ("logic_grid", "Three friends Alice, Bob, and Carol each own a different pet (cat, dog, parrot) and live in red, blue, or green houses. Alice does not live in the red house. The dog owner lives in the blue house. Carol owns the parrot. Bob does not live in the green house. Who owns which pet and lives in which house? Give the final answer clearly."),
    ("json_api", "Write a valid JSON OpenAPI 3.0 snippet for a POST /v1/orders endpoint accepting item_id, quantity, and customer_email with HTTP 201 and 400 responses."),
    ("sql_opt", "Given a PostgreSQL table events(id bigint, user_id int, created_at timestamptz, payload jsonb) with 500M rows, explain how to optimize a query filtering by user_id and the last 7 days of created_at, including exact CREATE INDEX statements."),
]

PROMPT_FILE_EDIT = (
    "Refactor the following Python module by renaming `OrderProcessor` to `OrderEngine` and adding a `discount_pct: float = 0.0` parameter to `compute_total`, keeping every other function, docstring, type annotation, and comment identical. Output ONLY the complete updated Python code.\n\n"
    "```python\n"
    "from dataclasses import dataclass\n"
    "from typing import List, Optional\n\n"
    "@dataclass\n"
    "class LineItem:\n"
    "    sku: str\n"
    "    unit_price_cents: int\n"
    "    quantity: int\n\n"
    "class OrderProcessor:\n"
    "    \"\"\"Handles validation, subtotal calculation, tax, and receipt formatting.\"\"\"\n\n"
    "    def __init__(self, tax_rate: float = 0.0825, currency: str = \"USD\") -> None:\n"
    "        self.tax_rate = tax_rate\n"
    "        self.currency = currency\n\n"
    "    def validate_items(self, items: List[LineItem]) -> None:\n"
    "        if not items:\n"
    "            raise ValueError(\"Order must contain at least one line item.\")\n"
    "        for item in items:\n"
    "            if item.quantity <= 0:\n"
    "                raise ValueError(f\"Invalid quantity for {item.sku}: {item.quantity}\")\n"
    "            if item.unit_price_cents < 0:\n"
    "                raise ValueError(f\"Negative price for {item.sku}: {item.unit_price_cents}\")\n\n"
    "    def compute_subtotal_cents(self, items: List[LineItem]) -> int:\n"
    "        self.validate_items(items)\n"
    "        return sum(item.unit_price_cents * item.quantity for item in items)\n\n"
    "    def compute_total(self, items: List[LineItem]) -> int:\n"
    "        subtotal = self.compute_subtotal_cents(items)\n"
    "        tax = round(subtotal * self.tax_rate)\n"
    "        return subtotal + tax\n\n"
    "    def format_receipt(self, items: List[LineItem], customer_name: Optional[str] = None) -> str:\n"
    "        lines = [f\"Receipt for {customer_name or 'Guest'} ({self.currency})\"]\n"
    "        for item in items:\n"
    "            line_total = item.unit_price_cents * item.quantity\n"
    "            lines.append(f\"- {item.sku} x{item.quantity}: {line_total / 100:.2f}\")\n"
    "        total_cents = self.compute_total(items)\n"
    "        lines.append(f\"TOTAL: {total_cents / 100:.2f} {self.currency}\")\n"
    "        return \"\\n\".join(lines)\n"
    "```\n"
)


def get_rss_gib(port: int) -> float:
    try:
        pids = subprocess.check_output(["lsof", "-t", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN"], text=True).strip().splitlines()
        if not pids:
            return 0.0
        kb = int(subprocess.check_output(["ps", "-o", "rss=", "-p", pids[0]], text=True).strip())
        return kb / (1024.0 * 1024.0)
    except Exception:
        return 0.0


def get_swap_mb() -> float:
    try:
        out = subprocess.check_output(["sysctl", "vm.swapusage"], text=True)
        part = out.split("used =")[1].strip().split()[0]
        if part.endswith("M"):
            return float(part[:-1])
        if part.endswith("G"):
            return float(part[:-1]) * 1024.0
        return float(part)
    except Exception:
        return 0.0


def get_free_ssd_gib() -> float:
    du = shutil.disk_usage("/")
    return round(du.free / (1024.0 ** 3), 2)


async def stream_chat(client: httpx.AsyncClient, url: str, model: str, messages, max_tokens=256, temperature=0.0, enable_thinking=False, seed=42):
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
        "seed": seed,
    }
    if not enable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    else:
        payload["chat_template_kwargs"] = {"enable_thinking": True}

    t0 = time.perf_counter()
    ttft = None
    chunks = 0
    content_parts = []
    reason_parts = []
    usage = {}
    async with client.stream("POST", f"{url}/v1/chat/completions", json=payload, timeout=240.0) as r:
        r.raise_for_status()
        async for line in r.aiter_lines():
            if not line.startswith("data: "):
                continue
            data = line[6:].strip()
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if obj.get("usage"):
                usage = obj["usage"]
            ch = (obj.get("choices") or [{}])[0]
            delta = ch.get("delta") or {}
            c = delta.get("content") or ""
            rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
            if c or rc:
                if ttft is None:
                    ttft = time.perf_counter() - t0
                chunks += 1
                if c:
                    content_parts.append(c)
                if rc:
                    reason_parts.append(rc)
    wall = time.perf_counter() - t0
    ttft = ttft if ttft is not None else wall
    comp_toks = int(usage.get("completion_tokens") or chunks)
    ptoks = int(usage.get("prompt_tokens") or 0)
    cached = int(((usage.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0)
    dec_s = max(wall - ttft, 1e-4)
    dec_tps = max(comp_toks - 1, 1) / dec_s if comp_toks > 1 else comp_toks / max(wall, 1e-4)
    return {
        "toks": comp_toks,
        "ptoks": ptoks,
        "cached": cached,
        "ttft_s": ttft,
        "wall_s": wall,
        "dec_tps": dec_tps,
        "e2e_tps": comp_toks / max(wall, 1e-4),
        "content": "".join(content_parts),
        "reasoning": "".join(reason_parts),
    }


def make_haystack(target_chars: int, depth_pct: int, code: str):
    filler = (
        "Archive log entry: distributed telemetry sensor array recorded nominal thermal, acoustic, and barometric "
        "readings across redundant storage sectors with checksum verification passed and zero packet loss.\n"
    )
    n_lines = max(20, target_chars // len(filler))
    pos = max(1, min(n_lines - 2, int(n_lines * depth_pct / 100)))
    lines = []
    for i in range(n_lines):
        if i == pos:
            lines.append(f"CRITICAL ARCHIVE RECORD: The Sector 9 authorization code is {code}. Remember this exact code.\n")
        else:
            lines.append(f"[{i:05d}] {filler}")
    return "You are a precise assistant. Answer using only the archive below.\n\n" + "".join(lines)


async def run_all(args):
    url = f"http://127.0.0.1:{args.port}"
    swap_start = get_swap_mb()
    cold_start_s = 0.0
    if not args.no_start:
        subprocess.run(["./start.sh", "stop"], check=False)
        time.sleep(2.0)
        t0 = time.perf_counter()
        subprocess.run(["./start.sh", "start"], check=True)
        cold_start_s = time.perf_counter() - t0
    rss_start = get_rss_gib(args.port)

    ref_data = None
    if args.parity_ref and os.path.isfile(args.parity_ref):
        with open(args.parity_ref) as f:
            ref_data = json.load(f)

    async with httpx.AsyncClient() as cl:
        ms = (await cl.get(f"{url}/v1/models", timeout=10.0)).json()
        model_ids = [m["id"] for m in ms.get("data", [])]
        model = args.model or (model_ids[0] if model_ids else "qwen3.8-27b")
        print(f"[1/9] Cold start: {cold_start_s:.2f}s | RSS={rss_start:.2f} GiB | swap={swap_start:.1f} MB | SSD_free={get_free_ssd_gib()} GiB", flush=True)

        # Warmup
        await stream_chat(cl, url, model, [{"role": "user", "content": "What is 6 * 7? Reply with just the number."}], max_tokens=16, temperature=0.0)

        # [2/9] c1 T=0.0 (6 standard prompts)
        print("[2/9] c1 T=0.0 (6 standard prompts, 256 tok)...", flush=True)
        c1_t0 = {}
        c1_t0_speeds = []
        c1_parity_pass = 0
        for name, p in PROMPTS_C1:
            res = await stream_chat(cl, url, model, [{"role": "user", "content": p}], max_tokens=256, temperature=0.0)
            entry = {"dec": round(res["dec_tps"], 2), "e2e": round(res["e2e_tps"], 2), "ttft_ms": round(res["ttft_s"]*1e3, 1), "toks": res["toks"], "content": res["content"]}
            if ref_data and name in ref_data.get("c1_t0", {}):
                ref_c = ref_data["c1_t0"][name]["content"]
                exact = (res["content"] == ref_c)
                entry["ar_exact"] = exact
                if exact:
                    c1_parity_pass += 1
                else:
                    di = 0
                    while di < min(len(res["content"]), len(ref_c)) and res["content"][di] == ref_c[di]:
                        di += 1
                    entry["first_diff_char"] = di
                    entry["diff_got"] = res["content"][di:di+40]
                    entry["diff_ref"] = ref_c[di:di+40]
            c1_t0[name] = entry
            c1_t0_speeds.append(res["dec_tps"])
            tag = ""
            if "ar_exact" in entry:
                tag = f" ar_exact={entry['ar_exact']}"
                if not entry["ar_exact"]:
                    tag += f" (diff@{entry['first_diff_char']}: {entry['diff_got']!r} vs {entry['diff_ref']!r})"
            print(f"      {name:10s}: dec={res['dec_tps']:6.2f} tok/s  e2e={res['e2e_tps']:6.2f}  ttft={res['ttft_s']*1e3:5.1f}ms  toks={res['toks']:3d}{tag}", flush=True)
        c1_t0_med = statistics.median(c1_t0_speeds)
        c1_t0_max = max(c1_t0_speeds)
        print(f"      => MEDIAN c1 T=0.0: {c1_t0_med:.2f} tok/s (peak {c1_t0_max:.2f})", flush=True)

        # [3/9] File-Edit / Code-Refactor N-Gram Hybrid Benchmark
        print("[3/9] File-Edit / Code-Refactor N-Gram Hybrid (T=0.0, 384 tok)...", flush=True)
        r_edit = await stream_chat(cl, url, model, [{"role": "user", "content": PROMPT_FILE_EDIT}], max_tokens=384, temperature=0.0)
        edit_exact = None
        if ref_data and "file_edit" in ref_data:
            edit_exact = (r_edit["content"] == ref_data["file_edit"]["content"])
        file_edit_res = {"dec": round(r_edit["dec_tps"], 2), "e2e": round(r_edit["e2e_tps"], 2), "toks": r_edit["toks"], "content": r_edit["content"]}
        if edit_exact is not None:
            file_edit_res["ar_exact"] = edit_exact
        print(f"      file_edit : dec={r_edit['dec_tps']:6.2f} tok/s  e2e={r_edit['e2e_tps']:6.2f}  toks={r_edit['toks']:3d}" + (f" ar_exact={edit_exact}" if edit_exact is not None else ""), flush=True)

        if args.capture_ar_only:
            out = {"c1_t0": c1_t0, "file_edit": file_edit_res}
            with open(args.out, "w") as f:
                json.dump(out, f, indent=2)
            print(f"=== CAPTURED PURE AR REFERENCE TO {args.out} ===", flush=True)
            return

        # [4/9] c1 T=0.6
        print("[4/9] c1 T=0.6 (6 standard prompts, 256 tok)...", flush=True)
        c1_t06 = {}
        c1_t06_speeds = []
        for name, p in PROMPTS_C1:
            res = await stream_chat(cl, url, model, [{"role": "user", "content": p}], max_tokens=256, temperature=0.6)
            c1_t06[name] = {"dec": round(res["dec_tps"], 2), "toks": res["toks"]}
            c1_t06_speeds.append(res["dec_tps"])
            print(f"      {name:10s}: dec={res['dec_tps']:6.2f} tok/s  toks={res['toks']:3d}", flush=True)
        c1_t06_med = statistics.median(c1_t06_speeds)
        print(f"      => MEDIAN c1 T=0.6: {c1_t06_med:.2f} tok/s", flush=True)

        # [5/9] c4 Concurrent T=0.0 & T=0.6 + 4/4 c4 greedy parity check!
        print("[5/9] c4 Concurrent (T=0.0 & T=0.6, 4 simultaneous streams x 256 tok)...", flush=True)
        c4_names = [PROMPTS_C1[0][0], PROMPTS_C1[1][0], PROMPTS_C1[2][0], PROMPTS_C1[4][0]]
        c4_prompts = [PROMPTS_C1[0][1], PROMPTS_C1[1][1], PROMPTS_C1[2][1], PROMPTS_C1[4][1]]
        t0 = time.perf_counter()
        res_c4_0 = await asyncio.gather(*[stream_chat(cl, url, model, [{"role": "user", "content": p}], max_tokens=256, temperature=0.0) for p in c4_prompts])
        w4_0 = time.perf_counter() - t0
        c4_t0_tot = sum(x["toks"] for x in res_c4_0)
        c4_t0_sum_dec = sum(x["dec_tps"] for x in res_c4_0)
        c4_t0_agg = c4_t0_tot / max(w4_0, 1e-4)
        c4_parity = 0
        c4_diffs = {}
        for nm, r in zip(c4_names, res_c4_0):
            ref_c = c1_t0[nm]["content"]
            if r["content"] == ref_c:
                c4_parity += 1
            else:
                di = 0
                while di < min(len(r["content"]), len(ref_c)) and r["content"][di] == ref_c[di]:
                    di += 1
                c4_diffs[nm] = f"diff@{di}: {r['content'][di:di+32]!r} vs {ref_c[di:di+32]!r}"
        print(f"      c4 T=0.0: agg_e2e={c4_t0_agg:.2f} tok/s | sum_dec={c4_t0_sum_dec:.2f} tok/s | toks={c4_t0_tot} wall={w4_0:.2f}s | parity={c4_parity}/4" + (f" diffs={c4_diffs}" if c4_diffs else ""), flush=True)

        t0 = time.perf_counter()
        res_c4_6 = await asyncio.gather(*[stream_chat(cl, url, model, [{"role": "user", "content": p}], max_tokens=256, temperature=0.6) for p in c4_prompts])
        w4_6 = time.perf_counter() - t0
        c4_t06_tot = sum(x["toks"] for x in res_c4_6)
        c4_t06_sum_dec = sum(x["dec_tps"] for x in res_c4_6)
        c4_t06_agg = c4_t06_tot / max(w4_6, 1e-4)
        print(f"      c4 T=0.6: agg_e2e={c4_t06_agg:.2f} tok/s | sum_dec={c4_t06_sum_dec:.2f} tok/s | toks={c4_t06_tot} wall={w4_6:.2f}s", flush=True)

        # [6/9] 4K Cold + Needle + 4K Warm Prefix Cache
        print("[6/9] 4K Cold Prefill + Needle & 4K Warm Prefix Cache...", flush=True)
        sys4 = make_haystack(21500, 50, "ZIRCON-8842-NOVA")
        r4c = await stream_chat(cl, url, model, [{"role": "system", "content": sys4}, {"role": "user", "content": "What is the Sector 9 authorization code? Reply with ONLY the code."}], max_tokens=64, temperature=0.0)
        n4_pass = "ZIRCON-8842-NOVA" in (r4c["content"] + r4c["reasoning"])
        pf4_tps = (r4c["ptoks"] or 4096) / max(r4c["ttft_s"], 1e-4)
        print(f"      4K Cold : {pf4_tps:.1f} tok/s (ttft={r4c['ttft_s']:.3f}s, ptoks={r4c['ptoks']}) needle={n4_pass} got={r4c['content'].strip()!r}", flush=True)
        r4w = await stream_chat(cl, url, model, [{"role": "system", "content": sys4}, {"role": "user", "content": "Repeat the exact Sector 9 code from the archive."}], max_tokens=64, temperature=0.0)
        n4w_pass = "ZIRCON-8842-NOVA" in (r4w["content"] + r4w["reasoning"])
        print(f"      4K Warm (sys+new Q): ttft={r4w['ttft_s']*1e3:.1f}ms cached={r4w['cached']}/{r4w['ptoks']} pass={n4w_pass}", flush=True)

        # [7/9] 16K Cold + 3/3 16K Needle + 16K Warm Prefix Cache
        print("[7/9] 16K Cold Prefill + 3/3 16K Needle (10%, 50%, 90%) + 16K Warm...", flush=True)
        needles_16k = []
        last_sys16 = None
        for depth, code in [(10, "COBALT-4193-APEX"), (50, "QUARTZ-7721-LYRA"), (90, "AMBER-5508-ORION")]:
            sys16 = make_haystack(84000, depth, code)
            last_sys16 = sys16
            r16 = await stream_chat(cl, url, model, [{"role": "system", "content": sys16}, {"role": "user", "content": "What is the Sector 9 authorization code? Reply with ONLY the code."}], max_tokens=64, temperature=0.0)
            ok = code in (r16["content"] + r16["reasoning"])
            tps16 = (r16["ptoks"] or 16200) / max(r16["ttft_s"], 1e-4)
            needles_16k.append({"depth": depth, "code": code, "pass": ok, "ptoks": r16["ptoks"], "ttft_s": round(r16["ttft_s"], 3), "toks_s": round(tps16, 1), "got": r16["content"].strip()[:80]})
            print(f"      16K Needle @{depth}%: {tps16:.1f} tok/s (ttft={r16['ttft_s']:.3f}s, ptoks={r16['ptoks']}) pass={ok} got={r16['content'].strip()[:40]!r}", flush=True)
        r16w = await stream_chat(cl, url, model, [{"role": "system", "content": last_sys16}, {"role": "user", "content": "State the Sector 9 code only."}], max_tokens=64, temperature=0.0)
        n16w_pass = "AMBER-5508-ORION" in (r16w["content"] + r16w["reasoning"])
        print(f"      16K Warm (sys+new Q): ttft={r16w['ttft_s']*1e3:.1f}ms cached={r16w['cached']}/{r16w['ptoks']} pass={n16w_pass}", flush=True)

        # [8/9] Thinking Mode + OpenAI Non-Stream
        print("[8/9] Thinking Mode + OpenAI Non-Stream...", flush=True)
        rth = await stream_chat(cl, url, model, [{"role": "user", "content": "Compute 17 * 23 + 9 carefully and show the final answer."}], max_tokens=256, temperature=0.0, enable_thinking=True)
        th_pass = "400" in (rth["content"] + rth["reasoning"])
        r_oai_ns = await cl.post(f"{url}/v1/chat/completions", json={
            "model": model, "max_tokens": 64, "temperature": 0.0, "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": "What is 29 * 31? Reply with just the number."}]
        }, timeout=60.0)
        oai_ns_pass = (r_oai_ns.status_code == 200 and "899" in r_oai_ns.json()["choices"][0]["message"]["content"])
        print(f"      Thinking: dec={rth['dec_tps']:.2f} tok/s | toks={rth['toks']} think_chars={len(rth['reasoning'])} pass={th_pass} | OAI_NS={oai_ns_pass}", flush=True)

        # [9/9] Anthropic /v1/messages (non-stream + stream)
        print("[9/9] Anthropic /v1/messages (non-stream & stream)...", flush=True)
        ant_ns_pass = False
        ant_st_pass = False
        r_ns = await cl.post(f"{url}/v1/messages", json={
            "model": model, "max_tokens": 128, "temperature": 0.0,
            "messages": [{"role": "user", "content": "What is 29 * 31? Reply briefly."}]
        }, timeout=60.0)
        if r_ns.status_code == 200:
            d = r_ns.json()
            txt = " ".join(b.get("text", "") + b.get("thinking", "") for b in d.get("content", []))
            ant_ns_pass = "899" in txt
            print(f"      Anthropic non-stream: status=200 pass={ant_ns_pass} text={txt[:80]!r}", flush=True)
        ev = 0
        st_txt = []
        async with cl.stream("POST", f"{url}/v1/messages", json={
            "model": model, "max_tokens": 64, "temperature": 0.0, "stream": True,
            "messages": [{"role": "user", "content": "Say hello in five words."}]
        }, timeout=60.0) as r_st:
            if r_st.status_code == 200:
                async for line in r_st.aiter_lines():
                    if line.startswith("event:"):
                        ev += 1
                    elif line.startswith("data: "):
                        try:
                            obj = json.loads(line[6:])
                            delta = obj.get("delta") or {}
                            if delta.get("text"):
                                st_txt.append(delta["text"])
                            elif delta.get("thinking"):
                                st_txt.append(delta["thinking"])
                        except Exception:
                            pass
                ant_st_pass = ev >= 4 and len("".join(st_txt).strip()) > 0
                print(f"      Anthropic stream    : status=200 events={ev} pass={ant_st_pass} text={''.join(st_txt)[:60]!r}", flush=True)

        st_json = (await cl.get(f"{url}/stats", timeout=10.0)).json()

    rss_end = get_rss_gib(args.port)
    swap_delta = max(0.0, round(get_swap_mb() - swap_start, 1))
    ssd_free = get_free_ssd_gib()
    n16_ok = sum(1 for x in needles_16k if x["pass"])
    c1_par_ok = (c1_parity_pass == 6) if ref_data else True
    edit_par_ok = (edit_exact is True) if (ref_data and "file_edit" in ref_data) else True
    all_pass = bool(
        n4_pass and n4w_pass and n16_ok == 3 and n16w_pass and th_pass and oai_ns_pass
        and ant_ns_pass and ant_st_pass and c4_parity == 4 and c1_par_ok and edit_par_ok
        and swap_delta == 0.0 and rss_end < 430.0 and ssd_free >= 120.0
    )

    c1_t0_slim = {k: {kk: vv for kk, vv in v.items() if kk != "content"} for k, v in c1_t0.items()}
    file_edit_slim = {kk: vv for kk, vv in file_edit_res.items() if kk != "content"}

    out = {
        "host": "bottom",
        "engine": args.label,
        "model": model,
        "port": args.port,
        "all_pass": all_pass,
        "cold_start_s": round(cold_start_s, 2),
        "rss_start_gib": round(rss_start, 2),
        "rss_end_gib": round(rss_end, 2),
        "swap_delta_mb": swap_delta,
        "ssd_free_gib": ssd_free,
        "c1_ar_parity": f"{c1_parity_pass}/6" if ref_data else "untested",
        "c4_parity": f"{c4_parity}/4",
        "c1_t0_med": round(c1_t0_med, 2),
        "c1_t0_max": round(c1_t0_max, 2),
        "c1_t0": c1_t0_slim,
        "file_edit": file_edit_slim,
        "c1_t06_med": round(c1_t06_med, 2),
        "c1_t06": c1_t06,
        "c4_t0": {"agg_e2e": round(c4_t0_agg, 2), "sum_dec": round(c4_t0_sum_dec, 2), "toks": c4_t0_tot, "wall_s": round(w4_0, 2), "parity": f"{c4_parity}/4"},
        "c4_t06": {"agg_e2e": round(c4_t06_agg, 2), "sum_dec": round(c4_t06_sum_dec, 2), "toks": c4_t06_tot, "wall_s": round(w4_6, 2)},
        "pf_4k_cold": {"toks_s": round(pf4_tps, 1), "ttft_s": round(r4c["ttft_s"], 3), "ptoks": r4c["ptoks"], "needle_pass": n4_pass},
        "pf_4k_warm": {"ttft_ms": round(r4w["ttft_s"]*1e3, 1), "cached": f"{r4w['cached']}/{r4w['ptoks']}", "pass": n4w_pass},
        "pf_16k_cold_med": round(statistics.median([x["toks_s"] for x in needles_16k]), 1),
        "pf_16k_needles": needles_16k,
        "needle_16k_pass": f"{n16_ok}/3",
        "pf_16k_warm": {"ttft_ms": round(r16w["ttft_s"]*1e3, 1), "cached": f"{r16w['cached']}/{r16w['ptoks']}", "pass": n16w_pass},
        "thinking": {"dec": round(rth["dec_tps"], 2), "toks": rth["toks"], "think_chars": len(rth["reasoning"]), "content_chars": len(rth["content"]), "pass": th_pass},
        "openai_ns_pass": oai_ns_pass,
        "anthropic": {"non_stream_pass": ant_ns_pass, "stream_pass": ant_st_pass},
        "spec_stats": st_json.get("dflash2", {}),
    }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"=== FINAL: RSS={rss_start:.2f}->{rss_end:.2f} GiB | swap_delta={swap_delta:.1f} MB | SSD={ssd_free} GiB | c1_par={out['c1_ar_parity']} c4_par={c4_parity}/4 | ALL_PASS={all_pass} ===", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8111)
    ap.add_argument("--model", default="qwen3.8-27b")
    ap.add_argument("--label", default="qwen38-27b-metal-prompt4")
    ap.add_argument("--no-start", action="store_true")
    ap.add_argument("--capture-ar-only", action="store_true")
    ap.add_argument("--parity-ref", default="")
    ap.add_argument("--out", default="qual_result.json")
    asyncio.run(run_all(ap.parse_args()))
