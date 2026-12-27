import argparse
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests

API_URL = os.environ.get("NVIDIA_API_URL", "https://integrate.api.nvidia.com/v1/chat/completions")
MODEL = os.environ.get("NVIDIA_MODEL", "minimaxai/minimax-m3.1-flash")
MAX_STEPS = int(os.environ.get("MAX_STEPS", "6"))
TIMEOUT_SEC = float(os.environ.get("TOOL_TIMEOUT_SEC", "60"))
MAX_OUTPUT_CHARS = int(os.environ.get("MAX_TOOL_OUTPUT_CHARS", "4000"))
ENABLE_DUP_GUARD = os.environ.get("ENABLE_DUP_GUARD", "1") == "1"

BASE_DIR = Path.cwd().resolve()
DEFAULT_TRACE = os.environ.get("TRACE_FILE", str(BASE_DIR / "demo.jsonl"))
BLOCKED_HOSTS = {"localhost", "127.0.0.1", "0.0.0.0", "::1"}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_text_file",
            "description": "Read a UTF-8 text file inside the project directory.",
            "parameters": {
                "type": "object",
                "properties": {"rel_path": {"type": "string"}},
                "required": ["rel_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "http_get",
            "description": "Fetch a public HTTP/HTTPS URL.",
            "parameters": {
                "type": "object",
                "properties": {"url": {"type": "string"}},
                "required": ["url"],
            },
        },
    },
]


def write_trace(trace_path: Path, record: dict[str, Any]) -> None:
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    record.setdefault("ts", round(time.time(), 3))
    with trace_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def check_guardrail(name: str, args: dict[str, Any]) -> tuple[bool, str]:
    if name == "read_text_file":
        rel = (args.get("rel_path") or "").strip()
        if not rel:
            return False, "missing rel_path"
        target = (BASE_DIR / rel).resolve()
        if target != BASE_DIR and BASE_DIR not in target.parents:
            return False, f"path outside BASE_DIR: {rel}"
        return True, "ok"

    if name == "http_get":
        url = (args.get("url") or "").strip()
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"}:
            return False, f"disallowed scheme: {parsed.scheme}"
        host = (parsed.hostname or "").lower()
        if not host or host in BLOCKED_HOSTS:
            return False, f"blocked host: {host}"
        return True, "ok"

    return False, f"unsupported tool: {name}"


def run_tool(name: str, args: dict[str, Any]) -> str:
    if name == "read_text_file":
        target = (BASE_DIR / args["rel_path"]).resolve()
        if not target.is_file():
            raise FileNotFoundError(f"file not found: {args['rel_path']}")
        return target.read_text(encoding="utf-8", errors="replace")[:MAX_OUTPUT_CHARS]

    if name == "http_get":
        resp = requests.get(args["url"], timeout=TIMEOUT_SEC)
        resp.raise_for_status()
        return resp.text[:MAX_OUTPUT_CHARS]

    raise ValueError(f"unknown tool: {name}")


def dry_run(prompt: str, tool: str | None, arg: str, trace_path: Path) -> str:
    run_id = uuid.uuid4().hex[:10]
    args = {"rel_path": arg} if tool == "read_text_file" else ({"url": arg} if tool == "http_get" else {})
    write_trace(trace_path, {"run_id": run_id, "step": 0, "event": "dry_run_start", "prompt": prompt[:200]})
    if tool:
        allowed, reason = check_guardrail(tool, args)
        write_trace(trace_path, {
            "run_id": run_id,
            "step": 1,
            "event": "dry_run_plan",
            "tool": tool,
            "args": args,
            "allowed": allowed,
            "reason": reason,
        })
        return f"[DRY-RUN] {tool}({args}) -> allowed={allowed} ({reason})"
    write_trace(trace_path, {"run_id": run_id, "step": 1, "event": "dry_run_end", "model": MODEL, "max_steps": MAX_STEPS})
    return f"[DRY-RUN] model={MODEL}, max_steps={MAX_STEPS}, no API/tool executed"


def run_agent(prompt: str, trace_path: Path) -> str:
    api_key = os.environ.get("NVIDIA_API_KEY")
    if not api_key:
        raise RuntimeError("Missing NVIDIA_API_KEY")

    run_id = uuid.uuid4().hex[:10]
    seen_calls: set[tuple[str, str]] = set()
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": "You are a helpful CLI agent. Use tools to solve tasks. If a tool fails, adapt and try another tool instead of repeating the exact same failed call.",
        },
        {"role": "user", "content": prompt},
    ]
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    write_trace(trace_path, {
        "run_id": run_id,
        "step": 0,
        "event": "run_start",
        "model": MODEL,
        "dup_guard": ENABLE_DUP_GUARD,
        "prompt": prompt[:200],
    })

    for step in range(1, MAX_STEPS + 1):
        t0 = time.perf_counter()
        resp = requests.post(
            API_URL,
            headers=headers,
            json={"model": MODEL, "messages": messages, "tools": TOOLS},
            timeout=TIMEOUT_SEC,
        )
        resp.raise_for_status()
        msg = resp.json()["choices"][0]["message"]
        tool_calls = msg.get("tool_calls") or []
        write_trace(trace_path, {
            "run_id": run_id,
            "step": step,
            "event": "model_response",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
            "tool_calls": len(tool_calls),
            "content_preview": (msg.get("content") or "")[:200],
        })

        if not tool_calls:
            reply = msg.get("content") or ""
            write_trace(trace_path, {"run_id": run_id, "step": step, "event": "run_end", "status": "ok"})
            return reply

        messages.append(msg)
        for tc in tool_calls:
            name = tc["function"]["name"]
            try:
                args = json.loads(tc["function"].get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}

            call_sig = (name, json.dumps(args, sort_keys=True, ensure_ascii=False))
            if ENABLE_DUP_GUARD and call_sig in seen_calls:
                output = "BLOCKED_DUP: duplicate tool call prevented; try another approach or finish."
                write_trace(trace_path, {
                    "run_id": run_id,
                    "step": step,
                    "event": "tool_dup_blocked",
                    "tool": name,
                    "args": args,
                    "reason": "duplicate tool call",
                })
            else:
                seen_calls.add(call_sig)
                allowed, reason = check_guardrail(name, args)
                if not allowed:
                    output = f"BLOCKED: {reason}"
                    write_trace(trace_path, {
                        "run_id": run_id,
                        "step": step,
                        "event": "tool_blocked",
                        "tool": name,
                        "args": args,
                        "reason": reason,
                    })
                else:
                    try:
                        output = run_tool(name, args)
                        write_trace(trace_path, {
                            "run_id": run_id,
                            "step": step,
                            "event": "tool_ok",
                            "tool": name,
                            "args": args,
                            "output_preview": output[:200],
                        })
                    except Exception as exc:
                        output = f"ERROR: {exc}"
                        write_trace(trace_path, {
                            "run_id": run_id,
                            "step": step,
                            "event": "tool_error",
                            "tool": name,
                            "args": args,
                            "error": str(exc),
                        })

            messages.append({"role": "tool", "tool_call_id": tc["id"], "content": output})

    write_trace(trace_path, {"run_id": run_id, "step": MAX_STEPS, "event": "run_end", "status": "max_steps"})
    return "已達 MAX_STEPS 上限，已停止。"


def main() -> None:
    parser = argparse.ArgumentParser(description="Week 6 Integrated Agent Runtime")
    parser.add_argument("prompt", help="要交給 Agent 的任務描述")
    parser.add_argument("--dry-run", action="store_true", help="只預覽預計動作與護欄判定")
    parser.add_argument("--tool", choices=["read_text_file", "http_get"])
    parser.add_argument("--arg", default="")
    parser.add_argument("--trace", default=DEFAULT_TRACE, help="JSONL 紀錄檔路徑")
    args = parser.parse_args()

    trace_path = Path(args.trace)
    if args.dry_run:
        print(dry_run(args.prompt, args.tool, args.arg, trace_path))
    else:
        print(run_agent(args.prompt, trace_path))


if __name__ == "__main__":
    main()
