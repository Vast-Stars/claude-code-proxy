from fastapi import APIRouter, HTTPException, Request, Header, Depends
from fastapi.responses import JSONResponse, StreamingResponse
from datetime import datetime
import json
import asyncio
import traceback
import uuid
from typing import Optional, Dict, Any, AsyncGenerator, Union

from src.core.logging import logger

from src.core.client import OpenAIClient
from src.models.claude import ClaudeMessagesRequest, ClaudeTokenCountRequest
from src.conversion.request_converter import convert_claude_to_openai
from src.conversion.response_converter import (
    convert_openai_to_claude_response,
    convert_openai_streaming_to_claude_with_cancellation,
)
from src.conversion.openai import query_openai

router = APIRouter()


async def validate_api_key(
    x_api_key: Optional[str] = Header(None),
    authorization: Optional[str] = Header(None),
    request: Request = None,
) -> None:
    """Validate the client's API key from either x-api-key header or Authorization header."""
    # 从请求中获取配置
    config = request.app.state.config

    client_api_key = None

    # Extract API key from headers
    if x_api_key:
        client_api_key = x_api_key
    elif authorization and authorization.startswith("Bearer "):
        client_api_key = authorization.replace("Bearer ", "")
    print(
        "debug0 client_api_key: ",
        client_api_key,
        "x_api_key:",
        x_api_key,
        "authorization:",
        authorization,
    )
    # Skip validation if ANTHROPIC_API_KEY is not set in the environment
    if not config.anthropic_api_key:
        return

    # Validate the client API key
    if not client_api_key or not config.validate_client_api_key(client_api_key):
        logger.warning(f"Invalid API key provided by client")
        raise HTTPException(
            status_code=401,
            detail="Invalid API key. Please provide a valid Anthropic API key.",
        )


@router.post("/v1/messages", response_model=None)
async def create_message(
    request: ClaudeMessagesRequest,
    http_request: Request,
    request_id: Optional[str] = None,
) -> Any:
    try:
        # 从应用状态获取所有需要的实例
        config = http_request.app.state.config
        traffic_logger = http_request.app.state.traffic_logger
        logger.debug(f"Request received: {request.model_dump(mode='json')}")

        # Generate unique request ID for cancellation tracking if not provided
        request_id = str(uuid.uuid4()) if request_id is None else request_id

        # 记录请求数据
        if config.record_traffic:
            # 将请求对象转换为字典格式进行记录
            request_dict = request.model_dump()
            # 添加请求头信息
            headers_dict = dict(http_request.headers)
            request_info = {
                "path": http_request.url.path,
                "method": http_request.method,
                "headers": headers_dict,
                "body": request_dict,
            }
            # 使用异步方式记录，避免阻塞请求处理
            asyncio.create_task(
                asyncio.to_thread(traffic_logger.log_request, request_info, request_id)
            )

        # 根据model_type选择不同的处理逻辑
        if config.model_type == "openai_compatible":
            # OpenAI兼容模式的处理逻辑
            # 获取或创建OpenAI客户端
            if not hasattr(http_request.app.state, "clients"):
                http_request.app.state.clients = {}
            # Convert Claude request to OpenAI format
            openai_response = await query_openai(
                request=request, http_request=http_request, request_id=request_id
            )
            return openai_response

        elif config.model_type == "claude-api":
            pass
    except HTTPException as http_error:
        # 记录错误响应
        if config.record_traffic:
            error_info = {
                "status_code": http_error.status_code,
                "error": {"type": "api_error", "message": http_error.detail},
            }
            asyncio.create_task(
                asyncio.to_thread(traffic_logger.log_response, error_info, request_id)
            )
        raise
    except Exception as e:
        logger.error(f"Unexpected error processing request: {str(e)}")
        logger.error(traceback.format_exc())
        error_message = str(e)
        # 记录异常响应
        if config.record_traffic:
            error_info = {
                "status_code": 500,
                "error": {"type": "server_error", "message": error_message},
            }
            asyncio.create_task(
                asyncio.to_thread(traffic_logger.log_response, error_info, request_id)
            )
        raise HTTPException(status_code=500, detail=error_message)


@router.post("/v1/messages/count_tokens")
async def count_tokens(
    request: ClaudeTokenCountRequest,
    http_request: Request,
    request_id: Optional[str] = None,
) -> Dict[str, Any]:
    # 从应用状态获取配置和流量记录器
    config = http_request.app.state.config
    traffic_logger = http_request.app.state.traffic_logger
    try:
        # 生成请求ID
        request_id = str(uuid.uuid4()) if request_id is None else request_id

        # 记录请求数据
        if config.record_traffic:
            request_dict = request.model_dump()
            headers_dict = dict(http_request.headers)
            request_info = {
                "path": http_request.url.path,
                "method": http_request.method,
                "headers": headers_dict,
                "body": request_dict,
            }
            asyncio.create_task(
                asyncio.to_thread(traffic_logger.log_request, request_info, request_id)
            )

        # For token counting, we'll use a simple estimation
        # In a real implementation, you might want to use tiktoken or similar

        total_chars = 0

        # Count system message characters
        # 安全处理system message，避免类型不匹配错误
        if hasattr(request, "system") and request.system:
            if isinstance(request.system, str):
                total_chars += len(request.system)
            elif isinstance(request.system, list):
                # 避免将内容块直接赋值给system_message
                for item in request.system:
                    # 类型安全处理，避免类型不匹配
                    if hasattr(item, "text"):
                        text_content = getattr(item, "text", "")
                        if isinstance(text_content, str):
                            total_chars += len(text_content)
                    elif isinstance(item, dict) and "text" in item:
                        text_content = item["text"]
                        if isinstance(text_content, str):
                            total_chars += len(text_content)

        # Count message characters
        for msg in request.messages:
            if msg.content is None:
                continue
            elif isinstance(msg.content, str):
                total_chars += len(msg.content)
            elif isinstance(msg.content, list):
                for block in msg.content:
                    if hasattr(block, "text"):
                        text_content = getattr(block, "text", "")
                        if isinstance(text_content, str):
                            total_chars += len(text_content)

        # Rough estimation: 4 characters per token
        estimated_tokens = max(1, total_chars // 4)

        response = {"input_tokens": estimated_tokens}

        # 记录响应数据
        if config.record_traffic:
            response_info = {"status_code": 200, "body": response}
            asyncio.create_task(
                asyncio.to_thread(
                    traffic_logger.log_response, response_info, request_id
                )
            )

        return response

    except HTTPException as http_error:
        logger.error(f"Error counting tokens: {http_error.detail}")
        logger.error(traceback.format_exc())
        # 记录错误响应
        if config.record_traffic:
            error_info = {
                "status_code": http_error.status_code,
                "error": {"type": "api_error", "message": http_error.detail},
            }
            asyncio.create_task(
                asyncio.to_thread(traffic_logger.log_response, error_info, request_id)
            )
        raise
    except Exception as e:
        logger.error(f"Error counting tokens: {str(e)}")
        logger.error(traceback.format_exc())
        # 记录错误响应
        if config.record_traffic:
            error_info = {
                "status_code": 500,
                "error": {"type": "server_error", "message": str(e)},
            }
            asyncio.create_task(
                asyncio.to_thread(traffic_logger.log_response, error_info, request_id)
            )
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/health")
async def health_check(http_request: Request) -> Dict[str, Any]:
    # 从应用状态获取配置
    config = http_request.app.state.config
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "openai_api_configured": bool(config.openai_api_key),
        "api_key_valid": config.validate_api_key(),
        "client_api_key_validation": bool(config.anthropic_api_key),
    }


@router.get("/test-connection", response_model=None)
async def test_connection(request: Request) -> Union[Dict[str, Any], JSONResponse]:
    """Test API connectivity to OpenAI"""
    try:
        # 从请求中获取配置
        config = request.app.state.config

        # 获取或创建OpenAI客户端
        if not hasattr(request.app.state, "clients"):
            request.app.state.clients = {}

        client_key = f"{config.openai_api_key}:{config.openai_base_url}:{config.request_timeout}:{config.azure_api_version}"
        if client_key not in request.app.state.clients:
            from src.core.client import OpenAIClient

            custom_headers = config.get_custom_headers()
            request.app.state.clients[client_key] = OpenAIClient(
                config.openai_api_key or "",
                config.openai_base_url or "",
                config.request_timeout,
                api_version=config.azure_api_version,
                custom_headers=custom_headers,
            )

        openai_client = request.app.state.clients[client_key]

        # Simple test request to verify API connectivity
        test_response = await openai_client.create_chat_completion(
            {
                "model": config.small_model,
                "messages": [{"role": "user", "content": "Hello"}],
                "max_tokens": 5,
            }
        )

        return {
            "status": "success",
            "message": "Successfully connected to OpenAI API",
            "model_used": config.small_model,
            "timestamp": datetime.now().isoformat(),
            "response_id": test_response.get("id", "unknown"),
        }

    except Exception as e:
        logger.error(f"API connectivity test failed: {e}")
        return JSONResponse(
            status_code=503,
            content={
                "status": "failed",
                "error_type": "API Error",
                "message": str(e),
                "timestamp": datetime.now().isoformat(),
                "suggestions": [
                    "Check your OPENAI_API_KEY is valid",
                    "Verify your API key has the necessary permissions",
                    "Check if you have reached rate limits",
                ],
            },
        )


@router.get("/")
async def root(request: Request):
    """Root endpoint"""
    # 从请求中获取配置
    config = request.app.state.config

    return {
        "message": "Claude-to-OpenAI API Proxy v1.0.0",
        "status": "running",
        "config": {
            "openai_base_url": config.openai_base_url,
            "max_tokens_limit": config.max_tokens_limit,
            "api_key_configured": bool(config.openai_api_key),
            "client_api_key_validation": bool(config.anthropic_api_key),
            "big_model": config.big_model,
            "small_model": config.small_model,
        },
        "endpoints": {
            "messages": "/v1/messages",
            "count_tokens": "/v1/messages/count_tokens",
            "health": "/health",
            "test_connection": "/test-connection",
        },
    }
