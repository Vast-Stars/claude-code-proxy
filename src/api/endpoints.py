from fastapi import APIRouter, HTTPException, Request, Header
from fastapi.responses import JSONResponse, StreamingResponse
from datetime import datetime
import asyncio
import traceback
import uuid
import httpx
from typing import Optional, Dict, Any, Union, AsyncGenerator

from src.core.logging import logger

from src.models.claude import ClaudeMessagesRequest, ClaudeTokenCountRequest
from src.conversion.openai import query_openai

router = APIRouter()


async def validate_api_key(
    x_api_key: Optional[str] = Header(None),
    authorization: Optional[str] = Header(None),
    request: Optional[Request] = None,
) -> None:
    """Validate the client's API key from either x-api-key header or Authorization header."""
    # 从请求中获取配置
    if request is None:
        raise HTTPException(status_code=400, detail="Request object is required")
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
    # Skip validation if server_valid_key is not set in the environment
    if not config.server_valid_key:
        return

    # Validate the client API key
    if not client_api_key or not config.validate_client_api_key(client_api_key):
        logger.warning("Invalid API key provided by client")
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

        elif config.model_type == "claude_api":
            # Claude API mode: Forward request directly to Anthropic API
            try:
                # Prepare request data
                payload = request.dict(exclude_none=True)
                # Prepare headers for Claude API
                headers = dict(http_request.headers)
                excluded_headers = {"host", "content-length", "connection", "accept-encoding"}
                headers = {k: v for k, v in http_request.headers.items() if k.lower() not in excluded_headers}

                # Get Claude API URL
                claude_url = f"{config.anthropic_base_url}/v1/messages"
                
                # Check if streaming is requested
                if request.stream:
                    # Handle streaming response
                    async def stream_response():
                        try:
                            async with httpx.AsyncClient(timeout=config.request_timeout) as client:
                                async with client.stream('POST', claude_url, json=payload, headers=headers) as response:
                                    if response.status_code != 200:
                                        error_data = await response.json()
                                        raise HTTPException(status_code=response.status_code, detail=error_data)
                                    
                                    # Stream the response back to client
                                    async for chunk in response.aiter_text():
                                        if chunk.strip():
                                            yield chunk
                        except Exception as e:
                            logger.exception(f"Streaming error: {str(e)}")
                            raise HTTPException(status_code=500, detail=str(e))
                    
                    # Record successful streaming request
                    if config.record_traffic:
                        response_info = {"status_code": 200, "body": "[streaming response]"}
                        asyncio.create_task(
                            asyncio.to_thread(traffic_logger.log_response, response_info, request_id)
                        )
                    return StreamingResponse(stream_response(), media_type="text/event-stream")
                else:
                    # Handle non-streaming response
                    async with httpx.AsyncClient(timeout=config.request_timeout) as client:
                        response = await client.post(claude_url, json=payload, headers=headers)
                        
                        # Handle response status
                        if response.status_code != 200:
                            error_data = response.json()
                            # Record error response
                            if config.record_traffic:
                                error_info = {
                                    "status_code": response.status_code,
                                    "error": error_data,
                                }
                                asyncio.create_task(
                                    asyncio.to_thread(traffic_logger.log_response, error_info, request_id)
                                )
                            raise HTTPException(status_code=response.status_code, detail=error_data)
                        
                        # Get response data
                        response_data = response.json()
                        
                        # Record successful response
                        if config.record_traffic:
                            response_info = {"status_code": 200, "body": response_data}
                            asyncio.create_task(
                                asyncio.to_thread(traffic_logger.log_response, response_info, request_id)
                            )
                        
                        return response_data
            except HTTPException:
                raise
            except Exception as e:
                logger.error(f"Error forwarding to Claude API: {str(e)}")
                logger.error(traceback.format_exc())
                # Record exception response
                if config.record_traffic:
                    error_info = {
                        "status_code": 500,
                        "error": {"type": "server_error", "message": str(e)},
                    }
                    asyncio.create_task(
                        asyncio.to_thread(traffic_logger.log_response, error_info, request_id)
                    )
                raise HTTPException(status_code=500, detail=str(e))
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

    # Generate unique request ID if not provided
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

    try:
        if config.model_type == "claude_api":
            # 直接转发到Claude API
            async with httpx.AsyncClient(timeout=config.request_timeout) as client:
                payload = request.dict(exclude_none=True)
                headers = dict(http_request.headers)
                excluded_headers = {"host", "content-length", "connection", "accept-encoding"}
                headers = {k: v for k, v in http_request.headers.items() if k.lower() not in excluded_headers}
                
                claude_url = f"{config.anthropic_base_url}/v1/messages/count_tokens"
                response = await client.post(claude_url, json=payload, headers=headers)
                
                if response.status_code != 200:
                    error_data = response.json()
                    # 记录错误响应
                    if config.record_traffic:
                        error_info = {
                            "status_code": response.status_code,
                            "error": error_data,
                        }
                        asyncio.create_task(
                            asyncio.to_thread(traffic_logger.log_response, error_info, request_id)
                        )
                    raise HTTPException(status_code=response.status_code, detail=error_data)
                
                response_data = response.json()
                
                # 记录成功响应
                if config.record_traffic:
                    response_info = {"status_code": 200, "body": response_data}
                    asyncio.create_task(
                        asyncio.to_thread(traffic_logger.log_response, response_info, request_id)
                    )
                
                return response_data
        elif config.model_type == "openai_compatible":
            try:
                # For token counting, we'll use a simple estimation
                # In a real implementation, you might want to use tiktoken or similar

                total_chars = 0

                # Count system message characters
                if request.system:
                    if isinstance(request.system, str):
                        total_chars += len(request.system)
                    elif isinstance(request.system, list):
                        for block in request.system:
                            if hasattr(block, "text"):
                                total_chars += len(block.text)

                # Count message characters
                for msg in request.messages:
                    if msg.content is None:
                        continue
                    elif isinstance(msg.content, str):
                        total_chars += len(msg.content)
                    elif isinstance(msg.content, list):
                        for block in msg.content:
                            if hasattr(block, "text") and block.text is not None:
                                total_chars += len(block.text)

                # Rough estimation: 4 characters per token
                estimated_tokens = max(1, total_chars // 4)

                return {"input_tokens": estimated_tokens}
            except Exception as e:
                logger.error(f"Error counting tokens: {e}")
                raise HTTPException(status_code=500, detail=str(e))
            # 直接转发到OpenAI API
            # async with httpx.AsyncClient(timeout=config.request_timeout) as client:
            #     payload = request.dict(exclude_none=True)
            #     headers = dict(http_request.headers)
            #     excluded_headers = {"host", "content-length", "connection", "accept-encoding"}
            #     headers = {k: v for k, v in http_request.headers.items() if k.lower() not in excluded_headers}
                
            #     openai_url = f"{config.openai_base_url}/v1/messages/count_tokens"
            #     response = await client.post(openai_url, json=payload, headers=headers)
                
            #     if response.status_code != 200:
            #         error_data = response.json()
            #         # 记录错误响应
            #         if config.record_traffic:
            #             error_info = {
            #                 "status_code": response.status_code,
            #                 "error": error_data,
            #             }
            #             asyncio.create_task(
            #                 asyncio.to_thread(traffic_logger.log_response, error_info, request_id)
            #             )
        else:
            # 对于其他模式，返回不支持的错误
            raise HTTPException(status_code=405, detail="Token counting not supported in this mode")
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error counting tokens: {str(e)}")
        logger.error(traceback.format_exc())
        # 记录异常响应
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
    """Health check endpoint to verify the service is running."""
    return {
        "status": "healthy",
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "service": "claude-code-proxy",
    }


@router.get("/test-connection", response_model=None)
async def test_connection(request: Request) -> Union[Dict[str, Any], JSONResponse]:
    """Test connection to the underlying LLM API."""
    try:
        config = request.app.state.config
        
        # 根据配置的模型类型测试不同的连接
        if config.model_type == "claude_api":
            # 测试Claude API连接
            async with httpx.AsyncClient(timeout=5.0) as client:
                test_payload = {
                    "model": config.default_model or "claude-3-haiku-20240307",
                    "messages": [{"role": "user", "content": "Test connection"}],
                    "max_tokens": 1,
                }
                headers = {
                    "content-type": "application/json",
                }
                if config.anthropic_api_key:
                    headers["x-api-key"] = config.anthropic_api_key
                elif request.headers.get("x-api-key"):
                    headers["x-api-key"] = request.headers.get("x-api-key")
                elif request.headers.get("authorization"):
                    headers["authorization"] = request.headers.get("authorization")
                
                claude_url = f"{config.anthropic_base_url}/v1/messages"
                response = await client.post(claude_url, json=test_payload, headers=headers)
                
                if response.status_code == 200:
                    return {
                        "status": "success",
                        "message": "Connection to Claude API successful",
                        "model_type": "claude_api",
                    }
                else:
                    return JSONResponse(
                        status_code=response.status_code,
                        content={
                            "status": "error",
                            "message": f"Failed to connect to Claude API: {response.text}",
                            "model_type": "claude_api",
                        },
                    )
        elif config.model_type == "openai_compatible":
            # 测试OpenAI兼容模式连接
            if not hasattr(request.app.state, "clients"):
                request.app.state.clients = {}
            
            # 检查是否有可用的OpenAI API密钥
            openai_api_key = None
            if config.openai_api_key:
                openai_api_key = config.openai_api_key
            elif request.headers.get("x-api-key"):
                openai_api_key = request.headers.get("x-api-key")
            elif request.headers.get("authorization"):
                auth_header = request.headers.get("authorization")
                if auth_header.startswith("Bearer "):
                    openai_api_key = auth_header.replace("Bearer ", "")
            
            if not openai_api_key:
                return JSONResponse(
                    status_code=401,
                    content={
                        "status": "error",
                        "message": "No OpenAI API key provided",
                        "model_type": "openai_compatible",
                    },
                )
            
            # 简单的测试调用
            async with httpx.AsyncClient(timeout=5.0) as client:
                test_payload = {
                    "model": config.default_model or "gpt-3.5-turbo",
                    "messages": [{"role": "user", "content": "Test connection"}],
                    "max_tokens": 1,
                }
                headers = {
                    "content-type": "application/json",
                    "authorization": f"Bearer {openai_api_key}",
                }
                
                openai_url = config.openai_base_url or "https://api.openai.com/v1/chat/completions"
                response = await client.post(openai_url, json=test_payload, headers=headers)
                
                if response.status_code == 200:
                    return {
                        "status": "success",
                        "message": "Connection to OpenAI API successful",
                        "model_type": "openai_compatible",
                    }
                else:
                    return JSONResponse(
                        status_code=response.status_code,
                        content={
                            "status": "error",
                            "message": f"Failed to connect to OpenAI API: {response.text}",
                            "model_type": "openai_compatible",
                        },
                    )
        else:
            return JSONResponse(
                status_code=400,
                content={
                    "status": "error",
                    "message": f"Unsupported model type: {config.model_type}",
                },
            )
    except Exception as e:
        logger.error(f"Error testing connection: {str(e)}")
        return JSONResponse(
            status_code=500,
            content={
                "status": "error",
                "message": f"Internal error: {str(e)}",
            },
        )


@router.get("/")
async def root(request: Request):
    """Root endpoint with basic information."""
    config = request.app.state.config
    return {
        "name": "Claude Code Proxy",
        "version": "1.0.0",
        "model_type": config.model_type,
        "endpoints": {
            "messages": "/v1/messages",
            "count_tokens": "/v1/messages/count_tokens",
            "health": "/health",
            "test_connection": "/test-connection",
        },
    }