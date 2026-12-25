"""项目路径配置模块。

使用 ``pathlib.Path`` 统一定义所有目录路径，自动兼容 Windows / macOS / Linux。
路径以项目根目录（本文件的上级目录）锚定，不依赖运行时工作目录。
"""

from pathlib import Path

# 项目根目录
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ===== 数据目录 =====
DATA_DIR = PROJECT_ROOT / "data"
DATA_RAW_DIR = DATA_DIR / "raw"              # 原始爬取数据
DATA_PROCESSED_DIR = DATA_DIR / "processed"  # 清洗后的结构化数据
DATA_KG_DIR = DATA_DIR / "knowledge_graph"   # 知识图谱抽取/构建产物（entities.json / relations.json）
DATA_INDEXES_DIR = DATA_DIR / "indexes"      # FAISS 向量索引等检索产物

# ===== 模型目录 =====
MODELS_DIR = PROJECT_ROOT / "models"

# ===== 日志目录 =====
LOGS_DIR = PROJECT_ROOT / "logs"

# 需要自动创建的目录
_DIRS_TO_CREATE = (
    DATA_DIR,
    DATA_RAW_DIR,
    DATA_PROCESSED_DIR,
    DATA_KG_DIR,
    DATA_INDEXES_DIR,
    MODELS_DIR,
    LOGS_DIR,
)

for _dir in _DIRS_TO_CREATE:
    _dir.mkdir(parents=True, exist_ok=True)

__all__ = [
    "PROJECT_ROOT",
    "DATA_DIR",
    "DATA_RAW_DIR",
    "DATA_PROCESSED_DIR",
    "DATA_KG_DIR",
    "DATA_INDEXES_DIR",
    "MODELS_DIR",
    "LOGS_DIR",
]
