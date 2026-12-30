"""全局配置模块。

配置项从系统环境变量和项目根目录下的 ``.env`` 文件读取，
优先级：系统环境变量 > .env 文件 > 代码默认值。
"""

from pathlib import Path
from typing import Optional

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

    # ===== 实体/关系抽取配置（可选）=====
    # 想让抽取走自部署 vLLM 微调模型时填写三项；全留空则回退主 LLM（.env 的 MODEL_*）
    extraction_model_base_url: Optional[str] = Field(
        default=None,
        description="抽取专用 LLM 基础地址（如 http://<IP>:8000/v1）；留空回退主 LLM",
    )
    extraction_model_api_key: Optional[str] = Field(
        default=None,
        description="抽取专用 LLM API Key；留空回退主 LLM 的 MODEL_API_KEY",
    )
    extraction_model_name: Optional[str] = Field(
        default=None,
        description="抽取专用 LLM 模型名（需与 vLLM --served-model-name 一致）；留空回退主 LLM",
    )
    extraction_temperature: float = Field(
        default=0.0,
        description="抽取温度（结构化抽取建议 0.0，保证输出稳定可复现）",
    )
    extraction_max_input_chars: int = Field(
        default=6000,
        description="单次抽取输入文本最大字符数（超出截断，控制 token 成本）",
    )
    extraction_concurrency: int = Field(
        default=12,
        description="批量抽取并发线程数（1=串行；建议 4~12，过高可能触发 LLM 限流）",
    )
    extraction_max_retries: int = Field(
        default=2,
        description="单条记录 LLM 抽取失败后的最大重试次数（不含首次）",
    )
    extraction_retry_delay_seconds: float = Field(
        default=2.0,
        description="抽取重试的基础等待秒数（按尝试次数线性递增）",
    )

    # ===== 知识图谱建图配置（graph_builder）=====
    graph_batch_size: int = Field(
        default=500,
        description="Neo4j 建图每批处理条数（每批一个 session，批内逐条 MERGE 自动提交）",
    )

    # ===== 向量检索配置（vector_store / VectorRetriever）=====
    vector_similarity_threshold: float = Field(
        default=0.80,
        description="向量检索相似度阈值：低于该值的候选结果被过滤（归一化内积即余弦相似度）",
    )
    vector_search_top_k: int = Field(
        default=5,
        description="向量检索默认返回的候选数量（top_k）",
    )
    vector_max_linked_entities: int = Field(
        default=5,
        description="实体链接（查询中直接提及的图谱实体）最大返回数量",
    )
    vector_graph_max_facts: int = Field(
        default=30,
        description="混合检索中 Neo4j 图谱返回的最大事实（关系三元组）数量",
    )

    # ===== LangGraph 执行态持久化（checkpointer，TDD §13）=====
    checkpoint_enabled: bool = Field(
        default=True,
        description="是否启用执行态持久化；false 时 get_checkpointer() 返回 None（回退无持久化老路径）",
    )
    checkpoint_db_path: str = Field(
        default="data/checkpoints/agent_checkpoints.sqlite",
        description="checkpoint SQLite 库路径（相对路径按项目根解析；运行时产物，已进 .gitignore）",
    )


# 全局配置单例
settings = Settings()

__all__ = ["Settings", "settings"]
