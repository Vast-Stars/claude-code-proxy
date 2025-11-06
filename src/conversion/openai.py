from fastapi import APIRouter, HTTPException, Request, Header, Depends
from fastapi.responses import JSONResponse, StreamingResponse
from datetime import datetime
import json
import asyncio
import traceback
import uuid
from typing import Optional, Dict, Any, AsyncGenerator, Union
from src.core.traffic_logger import TrafficLogger
from src.core.logging import logger

from src.core.client import OpenAIClient
from src.models.claude import ClaudeMessagesRequest, ClaudeTokenCountRequest
from src.conversion.request_converter import convert_claude_to_openai
from src.conversion.response_converter import (
    convert_openai_to_claude_response,
    convert_openai_streaming_to_claude_with_cancellation,
)


async def query_openai(request: ClaudeMessagesRequest,http_request: Request,
    request_id: Optional[str] = None,) -> dict:
    """
    convert CC request to OpenAI request, query server and return as ClaudeCode response
    """
    config = http_request.app.state.config
    traffic_logger :TrafficLogger = http_request.app.state.traffic_logger
    model_manager = http_request.app.state.model_manager

    client_key = f"{config.openai_api_key}:{config.openai_base_url}:{config.request_timeout}:{config.azure_api_version}"
    if client_key not in http_request.app.state.clients:
        from src.core.client import OpenAIClient

        custom_headers = config.get_custom_headers()
        http_request.app.state.clients[client_key] = OpenAIClient(
            config.openai_api_key or "",
            config.openai_base_url or "",
            config.request_timeout,
            api_version=config.azure_api_version,
            custom_headers=custom_headers,
        )

    # 实现转换逻辑
    openai_client = http_request.app.state.clients[client_key]
    openai_request = convert_claude_to_openai(request, model_manager, config)
    # Check if client disconnected before processing
    if await http_request.is_disconnected():
        raise HTTPException(status_code=499, detail="Client disconnected")

    # 检查是否为流式请求
    if request.stream:
        # 处理流式响应
        openai_stream = None
        try:
            
            openai_stream = openai_client.create_chat_completion_stream(
                openai_request, request_id
            )
            # 包装转换函数以收集响应数据
            async def wrapped_stream_generator() -> AsyncGenerator[str, None]:
                full_response: Dict[str, Any] = {}
                try:
                    # 使用原始转换函数处理流
                    async for (
                        chunk
                    ) in convert_openai_streaming_to_claude_with_cancellation(
                        openai_stream,
                        request,
                        logger,
                        http_request,
                        openai_client,
                        request_id,
                    ):
                        yield chunk
                        try:
                            # 处理SSE格式的chunk（可能包含多行）
                            lines = chunk.strip().split('\n')
                            chunk_data = None
                            for line in lines:
                                line = line.strip()
                                if line.startswith("data: "):
                                    chunk_data = line[6:]
                                    break
                            
                            if chunk_data and chunk_data != "[DONE]":
                                chunk_json = json.loads(chunk_data)
                                if "type" in chunk_json:
                                    if (
                                        chunk_json["type"]
                                        == "content_block_delta"
                                    ):
                                        if "content" not in full_response:
                                            full_response["content"] = []
                                        if "delta" in chunk_json and "text" in chunk_json["delta"]:
                                            delta_text = chunk_json["delta"]["text"]
                                            if not full_response["content"]:
                                                full_response["content"].append({"text": ""})
                                            # 追加新的文本内容
                                            full_response["content"][0]["text"] += delta_text
                                        # 保留其他可能的content信息
                                        elif "content" in chunk_json:
                                            existing_content = full_response.get("content", [])
                                            new_content = chunk_json.get("content", [])
                                            # 合并内容信息而不是简单替换
                                            for i, new_item in enumerate(new_content):
                                                if i < len(existing_content):
                                                    # 合并已有内容
                                                    existing_content[i].update(new_item)
                                                else:
                                                    # 添加新内容
                                                    existing_content.append(new_item)
                                            full_response["content"] = existing_content
                                    elif chunk_json["type"] == "message_start":
                                        # 记录消息元数据
                                        if "message" in chunk_json:
                                            full_response["message"] = (
                                                chunk_json["message"]
                                            )
                                    elif chunk_json["type"] == "message_delta":
                                        # 处理消息结束或其他delta更新
                                        if "delta" in chunk_json:
                                            delta = chunk_json["delta"]
                                            # 更新stop_reason等信息
                                            if "stop_reason" in delta:
                                                if "message" not in full_response:
                                                    full_response["message"] = {}
                                                full_response["message"]["stop_reason"] = delta["stop_reason"]
                                            # 保存usage信息
                                            if "usage" in chunk_json:
                                                full_response["usage"] = chunk_json["usage"]
                            else:
                                logger.warning(f"Unhandled chunk type: {chunk_json.get('type')}")
                        except (json.JSONDecodeError, KeyError, TypeError):
                            # 忽略解析错误，继续处理流
                            logger.exception(f"Error parsing chunk: {chunk}")
                except Exception as e:
                    # 记录流处理错误
                    logger.exception(f"Error processing chunk: {chunk}")
                    if config.record_traffic:
                        error_info = {
                            "status_code": 500,
                            "error": {"type": "stream_error", "message": str(e)},
                        }
                        asyncio.create_task(
                            asyncio.to_thread(
                                traffic_logger.log_response, error_info, request_id
                            )
                        )
                    raise
                finally:
                    # 流处理完成后记录完整响应
                    if config.record_traffic and full_response:
                        response_info = {
                            "status_code": 200,
                            "body": full_response,
                            "streaming": True,
                        }
                        # 使用asyncio.to_thread避免阻塞事件循环
                        await asyncio.to_thread(
                            traffic_logger.log_response, response_info, request_id
                        )

            return StreamingResponse(
                wrapped_stream_generator(),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "Access-Control-Allow-Origin": "*",
                    "Access-Control-Allow-Headers": "*",
                },
            )
        except HTTPException as http_error:
            # Convert to proper error response for streaming
            logger.error(f"Streaming error: {http_error.detail}")
            logger.error(traceback.format_exc())
            error_message = http_error.detail
            if hasattr(openai_client, "classify_openai_error"):
                try:
                    error_message = openai_client.classify_openai_error(
                        http_error.detail
                    )
                except Exception:
                    error_message = http_error.detail
            error_response = {
                "type": "error",
                "error": {"type": "api_error", "message": error_message},
            }
            # 记录流错误响应
            if config.record_traffic:
                error_info = {
                    "status_code": http_error.status_code,
                    "error": {"type": "stream_api_error", "message": error_message},
                }
                asyncio.create_task(
                    asyncio.to_thread(
                        traffic_logger.log_response, error_info, request_id
                    )
                )
            return JSONResponse(
                status_code=http_error.status_code, content=error_response
            )
    else:
        # 处理非流式响应
        openai_response = await openai_client.create_chat_completion(
            openai_request, request_id
        )
        claude_response = convert_openai_to_claude_response(
            openai_response, request
        )
        # 记录响应数据

        if config.record_traffic:
            response_info = {"status_code": 200, "body": claude_response}
            # 使用异步方式记录，避免阻塞请求处理
            asyncio.create_task(
                asyncio.to_thread(
                    traffic_logger.log_response, response_info, request_id
                )
            )
        return claude_response