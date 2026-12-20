# Week 5 設定與護欄說明
- 環境變數：`NVIDIA_API_KEY`（必填）、`NVIDIA_MODEL`（預設 `minimaxai/minimax-m3.1-flash`）、`MAX_STEPS`（預設 `5`）、`TOOL_TIMEOUT_SEC`（預設 `10`）、`MAX_TOOL_OUTPUT_CHARS`（預設 `4000`）、`TRACE_FILE`（預設 `./trace.jsonl`）。
- 檔案護欄：`read_text_file` 僅允許解析後仍在 `BASE_DIR` 內的路徑，阻擋 `../` 等越界存取。
- 網路護欄：`http_get` 僅允許 `http/https`，並封鎖 `localhost`、`127.0.0.1`、`0.0.0.0`、`::1`。
- 觀測性：`--dry-run` 只記錄預計動作與護欄判定；正式執行以 `run_id` + `step` 寫入 JSONL 並截斷輸出預覽。
