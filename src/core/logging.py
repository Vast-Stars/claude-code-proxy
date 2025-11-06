import logging

# 创建基本logger，稍后会在main.py中配置
logger = logging.getLogger(__name__)


def configure_logging(config):
    """配置日志系统
    
    Args:
        config: 配置对象，包含log_level等配置项
    """
    # Parse log level - extract just the first word to handle comments
    log_level = config.log_level.split()[0].upper()
    
    # Validate and set default if invalid
    valid_levels = ['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL']
    if log_level not in valid_levels:
        log_level = 'INFO'
    
    # Logging Configuration
    logging.basicConfig(
        level=getattr(logging, log_level),
        format='%(asctime)s - %(levelname)s - %(message)s',
    )
    
    # Configure uvicorn to be quieter
    for uvicorn_logger in ["uvicorn", "uvicorn.access", "uvicorn.error"]:
        logging.getLogger(uvicorn_logger).setLevel(logging.WARNING)
    
    # 更新根logger
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, log_level))