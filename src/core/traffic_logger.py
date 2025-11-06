import json
import os
import datetime
from typing import Dict, Any, Optional
import threading
import uuid

SP_SUMMARY = "Summarize this coding conversation in under 50 characters.\nCapture the main task, key files, problems addressed, and current status."
SP_IS_NEW_TOPIC = "Analyze if this message indicates a new conversation topic. If it does, extract a 2-3 word title that captures the new topic. Format your response as a JSON object with two fields: 'isNewTopic' (boolean) and 'title' (string, or null if isNewTopic is false). Only include these fields, no other text."
SP_MAIN_TASK = "You are Claude Code, Anthropic's official CLI for Claude."


class TrafficLogger:
    def __init__(self, traffic_log_path: str):
        self.traffic_log_path = traffic_log_path
        os.makedirs(os.path.dirname(os.path.abspath(traffic_log_path)), exist_ok=True)
        self._lock = threading.Lock()  # 线程锁，确保多线程环境下的文件写入安全

    def log_request(self, request_data: Dict[str, Any], request_id: str) -> str:
        model = "unknown"
        sub_type = "unknown"
        if "model" in request_data.get("body", {}):
            model = request_data["body"]["model"]
        system_prompt = request_data.get("body", {}).get("system", [])
        if len(system_prompt) == 1 and system_prompt[0]['text'] == SP_SUMMARY:
            sub_type = "summary"
        elif len(system_prompt) == 1 and system_prompt[0]['text'] == SP_IS_NEW_TOPIC:
            sub_type = "is_new_topic"
        elif len(system_prompt) == 2 and system_prompt[0]['text'] == SP_MAIN_TASK:
            sub_type = "main_task"
        log_entry = {
            "type": "request",
            "sub_type": sub_type,
            "model": model,
            "request_id": request_id,
            "timestamp": datetime.datetime.now().isoformat(),
            "data": request_data,
        }

        # 写入文件（JSON Lines格式）
        with self._lock:
            with open(self.traffic_log_path, "a", encoding="utf-8") as f:
                json.dump(log_entry, f, ensure_ascii=False)
                f.write("\n")
        return request_id

    def log_response(self, response_data: Dict[str, Any], request_id: str):
        log_entry = {
            "type": "response",
            "request_id": request_id or str(uuid.uuid4()),
            "timestamp": datetime.datetime.now().isoformat(),
            "data": response_data,
        }
        with self._lock:
            with open(self.traffic_log_path, "a", encoding="utf-8") as f:
                json.dump(log_entry, f, ensure_ascii=False)
                f.write("\n")
