from fastapi import FastAPI
import uvicorn
import sys
import argparse
from datetime import datetime
from src.core.config import Config
from src.core.logging import configure_logging
from src.core.model_manager import ModelManager
from src.api import endpoints
from dotenv import load_dotenv
from src.core.traffic_logger import TrafficLogger
from logging import getLogger

logger = getLogger(__name__)

# 创建FastAPI应用实例
app = FastAPI(title="Claude-to-OpenAI API Proxy", version="1.0.0")

# 全局配置和模型管理器实例
app.state.config = None
app.state.model_manager = None
app.state.traffic_logger = None

# 注册路由（不再需要依赖注入，直接从request.app.state获取配置）
app.include_router(endpoints.router)


@app.on_event("startup")
async def startup_event():
    """应用启动时初始化配置和组件"""
    try:
        # 尝试加载环境变量文件
        load_dotenv()
        print("🔧 Environment variables loaded")
        
        # 实例化配置对象
        config = Config()
        print("✅ Configuration loaded successfully")
        # 配置日志系统
        configure_logging(config)
        
        # 创建模型管理器
        model_manager = ModelManager(config)
        
        # 创建流量记录器
        traffic_logger = TrafficLogger(config.traffic_log_path)
        
        # 存储到app.state中，供路由使用
        app.state.config = config
        app.state.model_manager = model_manager
        app.state.traffic_logger = traffic_logger
        
        # 配置摘要
        print("🚀 Claude-to-OpenAI API Proxy v1.0.0")
        print(f"   OpenAI Base URL: {config.openai_base_url}")
        print(f"   Big Model (opus): {config.big_model}")
        print(f"   Middle Model (sonnet): {config.middle_model}")
        print(f"   Small Model (haiku): {config.small_model}")
        print(f"   Max Tokens Limit: {config.max_tokens_limit}")
        print(f"   Request Timeout: {config.request_timeout}s")
        print(f"   Server: {config.host}:{config.port}")
        print(
            f"   Client API Key Validation: {'Enabled' if config.server_valid_key else 'Disabled'}"
        )
        print(f"   Traffic Logging: {'Enabled' if config.record_traffic else 'Disabled'}")
        print("")
        
    except Exception as e:
        logger.exception(f"❌ Configuration Error during startup: {e}")
        sys.exit(1)


def main() -> None:
    # 创建参数解析器
    # 预先生成时间戳格式示例
    timestamp_example = datetime.now().strftime("%m-%d-%H%M%S")

    parser = argparse.ArgumentParser(
        prog="Claude-to-OpenAI API Proxy",
        description="A proxy server that enables Claude Code to work with OpenAI-compatible API providers.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""
Required environment variables:
  OPENAI_API_KEY - Your OpenAI API key

Optional environment variables:
  server_valid_key - Expected Anthropic API key for client validation
                      If set, clients must provide this exact API key
  OPENAI_BASE_URL - OpenAI API base URL (default: https://api.openai.com/v1)
  BIG_MODEL - Model for opus requests (default: gpt-4o)
  MIDDLE_MODEL - Model for sonnet requests (default: gpt-4o)
  SMALL_MODEL - Model for haiku requests (default: gpt-4o-mini)
  HOST - Server host (default: 0.0.0.0)
  PORT - Server port (default: 8082)
  LOG_LEVEL - Logging level (default: WARNING)
  MAX_TOKENS_LIMIT - Token limit (default: 4096)
  MIN_TOKENS_LIMIT - Minimum token limit (default: 100)
  REQUEST_TIMEOUT - Request timeout in seconds (default: 90)
  RECORD_TRAFFIC - Enable traffic logging for requests and responses (default: true)
  TRAFFIC_LOG_PATH - Path for traffic logs (default: ./logs/traffic_{timestamp_example}.jsonl)

Model mapping:
  Claude haiku models -> [small_model]
  Claude sonnet/opus models -> [big_model]
        """
    )

    # 添加参数
    parser.add_argument(
        "--env-file",
        type=str,
        default=".env",
        help="Path to the environment variables file (default: .env)",
    )

    # 解析参数
    args = parser.parse_args()

    # 加载环境变量
    load_dotenv(dotenv_path=args.env_file)
    print(f"🔧 Environment variables loaded from {args.env_file}")
    
    # 创建临时配置来获取host和port
    temp_config = Config()
    
    # Start server
    uvicorn.run(
        "src.main:app",
        host=temp_config.host,
        port=temp_config.port,
        reload=False,
    )


if __name__ == "__main__":
    main()
