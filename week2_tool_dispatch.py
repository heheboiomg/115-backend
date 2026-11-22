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
                        "description": "Target URL starting with http:// or https://"
                    }
                },
                "required": ["url"]
            }
        }
    }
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


def dispatch(name: str, arguments_json: str) -> str:
    args = json.loads(arguments_json)
    if name == "http_get":
        result = http_get(url=args["url"])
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


def run_two_step_demo(prompt: str):
    messages = [{"role": "user", "content": prompt}]

    # Step 1：帶入 tools 呼叫模型
    print("=== Step 1: 呼叫模型（帶 tools）===")
    data1 = call_chat(messages, tools=TOOLS)
    msg1 = data1["choices"][0]["message"]
    print("Assistant message 1:", json.dumps(msg1, ensure_ascii=False, indent=2))

    tool_calls = msg1.get("tool_calls") or []
    if not tool_calls:
        print("模型沒有提出 tool_calls，直接回覆：")
        print(msg1.get("content"))
        return

    # 重要：把模型這則含 tool_calls 的訊息加入對話紀錄
    messages.append(msg1)

    # 逐一執行模型建議的工具，並回填 role="tool" 訊息
    for tc in tool_calls:
        tc_id = tc["id"]
        fn_name = tc["function"]["name"]
        fn_args = tc["function"]["arguments"]

        print(f"\n=== 程式執行工具: {fn_name} ===")
        print("模型建議的參數:", fn_args)

        tool_output = dispatch(fn_name, fn_args)
        print("程式實際得到的結果:", tool_output)

        messages.append({
            "role": "tool",
            "tool_call_id": tc_id,
            "content": tool_output,
        })

    # Step 2：把工具結果回填後再次呼叫模型取得最終回答
    print("\n=== Step 2: 回填工具結果並再次呼叫模型 ===")
    data2 = call_chat(messages, tools=TOOLS)
    msg2 = data2["choices"][0]["message"]
    print("最終回覆:", msg2.get("content"))


if __name__ == "__main__":
    run_two_step_demo(
        "請用 http_get 工具抓取 https://example.com 的內容，並用繁體中文簡述這個網頁在講什麼。"
    )
