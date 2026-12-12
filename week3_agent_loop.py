import json
import os
import requests

API_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
MODEL = "minimaxai/minimax-m3.1-flash"

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "http_get",
            "description": "Send an HTTP GET request to a URL and return status code and body preview.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "Target URL starting with http:// or https://",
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
            "description": "Read a UTF-8 text file from the local working directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative file path, e.g. week1_single_call.py",
                    },
                    "max_chars": {
                        "type": "integer",
                        "description": "Maximum characters to return (default 1500)",
                    },
                },
                "required": ["path"],
            },
        },
    },
]


def http_get(url: str, timeout: int = 10) -> dict:
    resp = requests.get(url, timeout=timeout)
    text = resp.text
    return {
        "url": url,
        "status_code": resp.status_code,
        "body_preview": text[:800],
        "body_length": len(text),
    }


def read_text_file(path: str, max_chars: int = 1500) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()
    return {
        "path": path,
        "content": content[:max_chars],
        "truncated": len(content) > max_chars,
    }


def dispatch(name: str, arguments_json: str) -> str:
    args = json.loads(arguments_json)
    if name == "http_get":
        result = http_get(url=args["url"])
    elif name == "read_text_file":
        result = read_text_file(
            path=args["path"],
            max_chars=args.get("max_chars", 1500),
        )
    else:
        result = {"error": f"Unknown tool: {name}"}
    return json.dumps(result, ensure_ascii=False)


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


def run_agent_loop(prompt: str, max_steps: int = 6) -> str:
    messages = [
        {
            "role": "system",
            "content": "你是一個精準的後端 Agent，需要呼叫提供的工具取得真實資料後再回答。",
        },
        {"role": "user", "content": prompt},
    ]

    for step in range(1, max_steps + 1):
        print(f"\n--- Step {step}/{max_steps} ---")
        data = call_chat(messages, tools=TOOLS)
        msg = data["choices"][0]["message"]
        tool_calls = msg.get("tool_calls") or []

        if not tool_calls:
            final_text = msg.get("content") or ""
            print("模型完成推理，輸出最終回覆。")
            return final_text

        messages.append(msg)

        for tc in tool_calls:
            tc_id = tc["id"]
            fn_name = tc["function"]["name"]
            fn_args = tc["function"]["arguments"]
            print(f"[Tool Call] {fn_name}({fn_args})")

            tool_output = dispatch(fn_name, fn_args)
            print(f"[Tool Result] {tool_output[:240]}{'...' if len(tool_output) > 240 else ''}")

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "content": tool_output,
                }
            )

    return f"已達最大步數上限（max_steps={max_steps}），尚未取得最終文字回覆。"


if __name__ == "__main__":
    answer = run_agent_loop(
        "請先讀取本機的 week1_single_call.py 看看它用的是哪個 MODEL，"
        "再抓取 https://example.com 的內容，最後用繁體中文彙整這兩項資訊。"
    )
    print("\n=== 最終回覆 ===")
    print(answer)
