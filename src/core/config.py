import os
from datetime import datetime
from typing import Dict, Optional, Literal
import logging
from pydantic import BaseModel

logger = logging.getLogger(__name__)


class Config(BaseModel):
    # Model type configuration
    model_type: Literal["openai_compatible", "claude_api"] = "openai_compatible"
    
    # API keys and URLs
    openai_api_key: Optional[str] = None
    anthropic_base_url: Optional[str] = "https://api.anthropic.com"
    openai_base_url: str = "https://api.openai.com/v1"
    server_valid_key: Optional[str] = None
    azure_api_version: Optional[str] = None
    
    # Server settings
    host: str = "0.0.0.0"
    port: int = 8082
    
    # Logging settings
    log_level: str = "INFO"
    record_traffic: bool = True
    traffic_log_path: str = f"./logs/traffic_{datetime.now().strftime('%m-%d-%H%M%S')}.jsonl"
    
    # Token and connection settings
    max_tokens_limit: int = 4096
    min_tokens_limit: int = 100
    request_timeout: int = 90
    max_retries: int = 2
    
    # Model settings
    big_model: str = "gpt-4o"
    middle_model: str = "gpt-4o"
    small_model: str = "gpt-4o-mini"
    
    def __init__(self):
        # Load environment variables
        data = {}
        
        # Model type
        model_type = os.environ.get("MODEL_TYPE", "openai_compatible").lower()
        if model_type not in ["openai_compatible", "claude_api"]:
            logger.warning(f"Invalid MODEL_TYPE: {model_type}. Using default: openai_compatible")
            model_type = "openai_compatible"
        data["model_type"] = model_type
        
        # API keys and URLs
        data["openai_api_key"] = os.environ.get("OPENAI_API_KEY")
        data["anthropic_base_url"] = os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com")
        data["openai_base_url"] = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        data["server_valid_key"] = os.environ.get("SERVER_VALID_KEY")
        data["azure_api_version"] = os.environ.get("AZURE_API_VERSION")
        
        # Server settings
        data["host"] = os.environ.get("HOST", "0.0.0.0")
        data["port"] = int(os.environ.get("PORT", "8082"))
        
        # Logging settings
        data["log_level"] = os.environ.get("LOG_LEVEL", "INFO")
        data["record_traffic"] = os.environ.get("RECORD_TRAFFIC", "true").lower() == "true"
        data["traffic_log_path"] = os.environ.get("TRAFFIC_LOG_PATH", f"./logs/traffic_{datetime.now().strftime('%m-%d-%H%M%S')}.jsonl")
        
        # Token and connection settings
        data["max_tokens_limit"] = int(os.environ.get("MAX_TOKENS_LIMIT", "4096"))
        data["min_tokens_limit"] = int(os.environ.get("MIN_TOKENS_LIMIT", "100"))
        data["request_timeout"] = int(os.environ.get("REQUEST_TIMEOUT", "90"))
        data["max_retries"] = int(os.environ.get("MAX_RETRIES", "2"))
        
        # Model settings
        data["big_model"] = os.environ.get("BIG_MODEL", "gpt-4o")
        data["middle_model"] = os.environ.get("MIDDLE_MODEL", data["big_model"])
        data["small_model"] = os.environ.get("SMALL_MODEL", "gpt-4o-mini")
        
        # Initialize with data
        super().__init__(**data)
        
        # Post-initialization setup
        # Special handling for claude_api mode
        if self.model_type == "claude_api":
            # In claude_api mode, set a dummy API key to avoid validation errors
            if not self.openai_api_key:
                logger.info("Running in claude_api mode, OPENAI_API_KEY is not required")
                self.openai_api_key = "dummy-key-claude-api-mode"
        else:
            # In openai_compatible mode, ensure openai_base_url is set
            if not self.openai_base_url:
                self.openai_base_url = "https://api.openai.com/v1"
        
        # Ensure logs directory exists
        os.makedirs(os.path.dirname(os.path.abspath(self.traffic_log_path)), exist_ok=True)
        
    def validate_api_key(self) -> bool:
        """Validate API key format based on model_type."""
        # Skip validation for claude_api mode
        if self.model_type == "claude_api":
            return True
            
        # Validate OpenAI API key format in openai_compatible mode
        if not self.openai_api_key or not isinstance(self.openai_api_key, str):
            return False
        
        # Basic validation for OpenAI API key format
        if self.openai_api_key.startswith("sk-") and len(self.openai_api_key) >= 20:
            return True
            
        return False
        
    def validate_client_api_key(self, client_api_key: str) -> bool:
        """Validate client's Anthropic API key"""
        # If no server_valid_key is set in environment, skip validation
        if not self.server_valid_key:
            return True
            
        # Check if the client's API key matches the expected value
        return client_api_key == self.server_valid_key
    
    def get_custom_headers(self) -> Dict[str, str]:
        """Get custom headers from environment variables"""
        custom_headers = {}
        
        # Get all environment variables
        env_vars = dict(os.environ)
        
        # Find CUSTOM_HEADER_* environment variables
        for env_key, env_value in env_vars.items():
            if env_key.startswith('CUSTOM_HEADER_'):
                # Convert CUSTOM_HEADER_KEY to Header-Key
                # Remove 'CUSTOM_HEADER_' prefix and convert to header format
                header_name = env_key[14:]  # Remove 'CUSTOM_HEADER_' prefix
                
                if header_name:  # Make sure it's not empty
                    # Convert underscores to hyphens for HTTP header format
                    header_name = header_name.replace('_', '-')
                    custom_headers[header_name] = env_value
        
        return custom_headers

# 不在这里实例化，而是在main.py中加载环境变量后再实例化
# 这样可以确保环境变量在配置对象创建之前被正确加载
