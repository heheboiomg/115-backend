import json
import os
import time
from pathlib import Path
from urllib.parse import urlparse
import requests

API_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
MODEL = "minimaxai/minimax-m3.1-flash"
BASE_DIR = Path.cwd().resolve()
BLOCKED_HOSTS = {"localhost", "127.0.0.1", "0.0.0.0", "::1"}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "http_get",
            "description": "Fetch a public HTTP/HTTPS URL safely and return status code and body preview.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "Public URL starting with http:// or https://",
                    }
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_text_file",
            "description": "Safely read a non-sensitive UTF-8 text file inside the project directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative file path within project directory",
                    },
                    "max_chars": {
                        "type": "integer",
                        "description": "Max characters to return (100 to 4000, default 1500)",
                    },
                },
                "required": ["path"],
            },
        },
    },
]


def safe_http_get(url: str, timeout: int = 10) -> dict:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        return {"ok": False, "error": f"Unsupported URL scheme: {parsed.scheme}"}
    host = (parsed.hostname or "").lower()
    if not host or host in BLOCKED_HOSTS:
        return {"ok": False, "error": f"Blocked target host: {host}"}

    try:
        resp = requests.get(url, timeout=timeout)
        text = resp.text
        return {
            "ok": resp.status_code < 400,
            "url": url,
            "status_code": resp.status_code,
            "body_preview": text[:800],
            "body_length": len(text),
        }
    except requests.Timeout:
        return {"ok": False, "error": f"Request timed out after {timeout}s", "url": url}
    except requests.RequestException as exc:
        return {"ok": False, "error": f"HTTP request failed: {exc}", "url": url}


def safe_read_text_file(path: str, max_chars: int = 1500) -> dict:
    if not path or Path(path).is_absolute():
        return {"ok": False, "error": "Absolute paths are not allowed"}

    target = (BASE_DIR / path).resolve()
    if BASE_DIR not in target.parents and target != BASE_DIR:
        return {"ok": False, "error": "Path traversal outside project directory is blocked"}

    lower_name = target.name.lower()
    if lower_name == ".env" or "secret" in lower_name or "token" in lower_name:
        return {"ok": False, "error": f"Access to sensitive file '{target.name}' is blocked"}

    if not target.exists() or not target.is_file():
        return {"ok": False, "error": f"File not found: {path}"}

    clamped_chars = max(100, min(int(max_chars), 4000))
    try:
        content = target.read_text(encoding="utf-8")
        return {
            "ok": True,
            "path": str(target.relative_to(BASE_DIR)),
            "content": content[:clamped_chars],
            "truncated": len(content) > clamped_chars,
        }
    except UnicodeDecodeError:
        return {"ok": False, "error": f"File is not valid UTF-8 text: {path}"}
    except OSError as exc:
        return {"ok": False, "error": f"File read error: {exc}"}


def dispatch_safely(name: str, arguments_json: str) -> str:
    try:
        args = json.loads(arguments_json)
        if not isinstance(args, dict):
            return json.dumps({"ok": False, "error": "Tool arguments must be a JSON object"}, ensure_ascii=False)
    except json.JSONDecodeError as exc:
        return json.dumps({"ok": False, "error": f"Invalid JSON arguments: {exc}"}, ensure_ascii=False)

    if name == "http_get":
        if "url" not in args or not isinstance(args["url"], str):
            res = {"ok": False, "error": "Missing or invalid 'url' parameter"}
        else:
            res = safe_http_get(args["url"])
    elif name == "read_text_file":
        if "path" not in args or not isinstance(args["path"], str):
            res = {"ok": False, "error": "Missing or invalid 'path' parameter"}
        else:
            res = safe_read_text_file(args["path"], args.get("max_chars", 1500))
    else:
        res = {"ok": False, "error": f"Unknown tool: {name}"}

    return json.dumps(res, ensure_ascii=False)


def call_chat(messages: list, tools: list | None = None) -> dict:
    api_key = os.environ.get("NVIDIA_API_KEY")
    if not api_key:
        raise ValueError("請先設定 NVIDIA_API_KEY 環境變數！")

    payload = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": 1024,
        "temperature": 1,
        "top_p": 0.95,
    }
    if tools is not None:
        payload["tools"] = tools

    resp = requests.post(
        API_URL,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()


def run_resilient_agent(prompt: str, max_steps: int = 6) -> str:
    start_all = time.perf_counter()
    total_tokens = 0
    tool_calls_count = 0
    tool_errors_count = 0

    messages = [
        {
            "role": "system",
            "content": (
                "你是穩健的後端 Agent。遇到工具回傳 ok=false 時，"
                "請根據錯誤原因調整策略或清楚向使用者說明，不要捏造資料。"
            ),
        },
        {"role": "user", "content": prompt},
    ]

    for step in range(1, max_steps + 1):
        step_start = time.perf_counter()
        try:
            data = call_chat(messages, tools=TOOLS)
        except requests.RequestException as exc:
            return f"API 呼叫發生網路/HTTP 錯誤：{exc}"

        usage = data.get("usage") or {}
        total_tokens += usage.get("total_tokens", 0)
        elapsed_ms = (time.perf_counter() - step_start) * 1000

        msg = data["choices"][0]["message"]
        tool_calls = msg.get("tool_calls") or []
        print(f"[Step {step}] {elapsed_ms:.0f} ms | tool_calls={len(tool_calls)} | step_tokens={usage.get('total_tokens', 0)}")

        if not tool_calls:
            total_ms = (time.perf_counter() - start_all) * 1000
            print(
                f"\n=== 觀測摘要 ===\n"
                f"總耗時: {total_ms:.0f} ms | 總步數: {step} | "
                f"工具呼叫次數: {tool_calls_count} | 工具錯誤數: {tool_errors_count} | "
                f"累計 Tokens: {total_tokens}"
            )
            return msg.get("content") or ""

        messages.append(msg)

        for tc in tool_calls:
            tool_calls_count += 1
            tc_id = tc["id"]
            fn_name = tc["function"]["name"]
            fn_args = tc["function"]["arguments"]

            tool_output = dispatch_safely(fn_name, fn_args)
            parsed_out = json.loads(tool_output)
            if parsed_out.get("ok") is False:
                tool_errors_count += 1

            print(f"  -> {fn_name}: ok={parsed_out.get('ok')} | {tool_output[:160]}")
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "content": tool_output,
                }
            )

    return f"已達最大步數上限（max_steps={max_steps}），任務尚未完成。"


if __name__ == "__main__":
    result = run_resilient_agent(
        "請先嘗試讀取不存在的檔案 missing_note.txt，接著讀取 week2_tool_dispatch.py 的前幾行，"
        "最後用繁體中文簡要說明發生了什麼事與你看到的內容。"
    )
    print("\n=== 最終回覆 ===")
    print(result)
