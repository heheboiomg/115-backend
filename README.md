# 115-backend Agent Runtime（六週整合）

本儲存庫整合第 1～6 週實作，提供單一命令列入口 harness.py，支援工具呼叫、錯誤回填、護欄限制、--dry-run 預覽與 JSONL 執行紀錄。

## 檔案說明
- week1_single_call.py ~ week4_resilient_agent.py：各週階段性實作
- week5_traced_agent.py：第 5 週執行紀錄、環境變數設定與護欄實作
- harness.py：第 6 週整合入口（單次啟動完成多步任務）
- trace.jsonl：第 5 週工具執行、護欄拒絕與 dry-run 紀錄範例
- demo.jsonl：第 6 週完整任務紀錄（讀檔失敗 → 改用網路工具 → 完成回覆）
- GUARDRAILS.md：第 5 週設定與護欄說明

## 安裝與執行
1. pip install requests
2. export NVIDIA_API_KEY="YOUR_API_KEY"
3. export NVIDIA_MODEL="qwen/qwen4-35b-a3b"
4. export TOOL_TIMEOUT_SEC=60
5. export MAX_STEPS=6

預覽模式（不實際呼叫 API 或工具）：
python3 harness.py --dry-run --tool read_text_file --arg "../etc/passwd" "test"

完整任務執行：
python3 harness.py --trace demo.jsonl "請先用 read_text_file 讀取 not_exist_note.txt；如果失敗，請改用 http_get 讀取 [https://example.com](https://example.com) 並簡短總結標題與用途。"

## 工具與限制
- read_text_file：僅允許讀取專案目錄 BASE_DIR 內的 UTF-8 文字檔，阻擋 ../ 越界存取。
- http_get：僅允許 http/https，封鎖 localhost、127.0.0.1、0.0.0.0、::1。
- 執行邊界：MAX_STEPS（預設 6）、TOOL_TIMEOUT_SEC（預設 60）、MAX_TOOL_OUTPUT_CHARS（預設 4000）。

## 自己的設計：防止重複呼叫相同工具（Duplicate Tool Guard）
- 以 seen_calls 記錄本次 run_id 已執行過的 (tool_name, args)；若 ENABLE_DUP_GUARD=1（預設開啟）且再次出現相同呼叫，直接攔截並寫入 event: "tool_dup_blocked"。
- 改進前後差異：關閉（ENABLE_DUP_GUARD=0）時可能重複送出相同失敗呼叫直到 MAX_STEPS；開啟（ENABLE_DUP_GUARD=1）時可在紀錄中看到 tool_dup_blocked，促使模型改用其他工具或停止。
