"""全局配置模块。

配置项从系统环境变量和项目根目录下的 ``.env`` 文件读取，
优先级：系统环境变量 > .env 文件 > 代码默认值。
"""

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# 项目根目录（config/ 的上一级），避免依赖运行时工作目录
PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """智慧问诊 Agent 系统全局配置。"""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",  # 忽略 .env 中的其他配置项（如 Redis / MySQL 等）
    )

    # ===== LLM 配置（阿里云百炼 DashScope，OpenAI 兼容接口）=====
    model_base_url: str = Field(
        ...,
        description="LLM 接口基础地址，如 https://dashscope.aliyuncs.com/compatible-mode/v1",
    )
    model_api_key: str = Field(
        ...,
        description="LLM API 密钥",
    )
    model_name: str = Field(
        ...,
        description="LLM 模型名称，如 qwen-plus / deepseek-flash",
    )

    # ===== Neo4j 图数据库配置 =====
    neo4j_uri: str = Field(
        ...,
        description="Neo4j 连接地址，如 bolt://localhost:7687",
    )
    neo4j_user: str = Field(
        ...,
        description="Neo4j 用户名",
    )
    neo4j_password: str = Field(
        ...,
        description="Neo4j 密码",
    )

    # ===== 向量模型配置 =====
    embedding_model_path: str = Field(
        ...,
        description="BGE-M3 嵌入模型本地路径（相对项目根目录或绝对路径）",
    )

    # ===== 日志配置 =====
    log_level: str = Field(
        default="INFO",
        description="日志级别：DEBUG / INFO / WARNING / ERROR",
    )


# 全局配置单例
settings = Settings()

__all__ = ["Settings", "settings"]
