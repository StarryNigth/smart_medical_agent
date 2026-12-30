"""FAISS 向量索引构建脚本（BGE-M3 编码 + IndexIVFFlat）。

流程（对应 TDD §0 R4 索引与嵌入契约）：
1. 读取 ``data/knowledge_graph/entities.json``（结构 ``{name, type, data}``）；
2. 过滤名称与描述均为空的实体；实体文本 = 名称 + 描述（无描述时只用名称）；
3. 使用本地 BGE-M3 模型（``settings.embedding_model_path``，禁止联网回退）将实体文本
   编码为 1024 维向量，并 ``normalize_embeddings=True``（单位向量 → 内积即余弦相似度）；
4. 构建 FAISS ``IndexIVFFlat`` 索引：
   - 度量 ``METRIC_INNER_PRODUCT``（配合归一化向量计算余弦相似度）
   - ``nlist = 100``，``nprobe = 10``
5. 保存产物：
   - ``data/indexes/faiss.index``（FAISS 索引）
   - ``data/indexes/entities.json``（索引 ID → 实体映射，下标与向量一一对应）
6. 输出统计：索引中的向量数量、构建耗时。

用法::

    python scripts/build_index.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

# 让 ``python scripts/build_index.py`` 从任意工作目录都能 import 项目包
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import faiss  # noqa: E402
import numpy as np  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402

from config.paths import DATA_INDEXES_DIR, DATA_KG_DIR  # noqa: E402
from config.settings import settings  # noqa: E402
from src.common.logger import setup_logger  # noqa: E402

logger = setup_logger("vector_store.build_index", "build_index.log")

INPUT_ENTITIES_FILE = DATA_KG_DIR / "entities.json"
INDEX_FILE = DATA_INDEXES_DIR / "faiss.index"
INDEX_ENTITIES_FILE = DATA_INDEXES_DIR / "entities.json"

# ===== R4 索引与嵌入契约（数值契约，改动须同步 TDD §0 R4 表格）=====
dimension = 1024          # 与 models/bge-m3/config.json 的 hidden_size 一致
nlist = 100               # IVF 聚类中心数
nprobe = 10               # 查询时探测的聚类数
ENCODE_BATCH_SIZE = 32    # 批量编码大小


def _resolve_model_path() -> Path:
    """解析 BGE-M3 模型本地路径（相对路径以项目根目录为基准）。"""
    model_path = Path(settings.embedding_model_path)
    if not model_path.is_absolute():
        model_path = PROJECT_ROOT / model_path
    if not model_path.is_dir():
        raise FileNotFoundError(f"BGE-M3 模型目录不存在：{model_path}")
    return model_path


def _load_entities() -> Tuple[List[Dict[str, Any]], List[str], int]:
    """读取实体并构造索引文本。

    Returns:
        (有效实体列表, 对应文本列表, 被跳过的实体数)；三者对齐关系为
        ``entity[i]`` ↔ ``texts[i]`` ↔ FAISS 向量 ID ``i``。
    """
    if not INPUT_ENTITIES_FILE.exists():
        raise FileNotFoundError(f"实体文件不存在：{INPUT_ENTITIES_FILE}")

    raw_entities = json.loads(INPUT_ENTITIES_FILE.read_text(encoding="utf-8"))
    if not isinstance(raw_entities, list):
        raise ValueError(f"{INPUT_ENTITIES_FILE} 顶层应为列表")

    entities: List[Dict[str, Any]] = []
    texts: List[str] = []
    skipped = 0

    for item in raw_entities:
        if not isinstance(item, dict):
            skipped += 1
            continue
        name = str(item.get("name") or "").strip()
        data = item.get("data") if isinstance(item.get("data"), dict) else {}
        description = str(data.get("description") or "").strip()

        # 名称与描述均为空的实体不建立索引
        if not name and not description:
            skipped += 1
            continue

        # 实体文本 = 名称 + 描述；无描述时只用名称
        text = f"{name} {description}".strip() if description else name

        entities.append({"name": name, "type": item.get("type", ""), "data": data})
        texts.append(text)

    return entities, texts, skipped


def _encode_texts(model: SentenceTransformer, texts: List[str]) -> np.ndarray:
    """将实体文本编码为归一化的 1024 维向量（内积即余弦相似度）。"""
    vectors = model.encode(
        texts,
        batch_size=ENCODE_BATCH_SIZE,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)

    if vectors.ndim != 2 or vectors.shape[1] != dimension:
        raise ValueError(
            f"嵌入维度不符：期望 {dimension} 维（R4 契约），实际 {vectors.shape}"
        )
    return vectors


def _build_faiss_index(vectors: np.ndarray) -> faiss.Index:
    """构建 IndexIVFFlat + METRIC_INNER_PRODUCT 索引并设置 nprobe。"""
    quantizer = faiss.IndexFlatIP(dimension)
    index = faiss.IndexIVFFlat(quantizer, dimension, nlist, faiss.METRIC_INNER_PRODUCT)
    index.train(vectors)
    index.add(vectors)
    index.nprobe = nprobe
    return index


def main() -> int:
    start = time.perf_counter()
    try:
        entities, texts, skipped = _load_entities()
        if not entities:
            logger.error("没有可建立索引的实体（实体文件为空或全部被过滤）")
            return 1
        logger.info(
            "读取实体 %d 条（跳过空实体 %d 条），待编码文本 %d 条",
            len(entities), skipped, len(texts),
        )

        model_path = _resolve_model_path()
        logger.info("加载 BGE-M3 模型：%s（仅本地目录，禁联网回退）", model_path)
        model = SentenceTransformer(str(model_path), local_files_only=True)

        logger.info("开始编码实体文本（%d 维，normalize_embeddings=True）...", dimension)
        vectors = _encode_texts(model, texts)

        logger.info(
            "开始构建 FAISS IndexIVFFlat 索引（nlist=%d，nprobe=%d，内积/余弦相似度）...",
            nlist, nprobe,
        )
        index = _build_faiss_index(vectors)

        DATA_INDEXES_DIR.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(INDEX_FILE))
        INDEX_ENTITIES_FILE.write_text(
            json.dumps(entities, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        logger.info("索引已保存：%s", INDEX_FILE)
        logger.info("实体映射已保存：%s", INDEX_ENTITIES_FILE)

        elapsed = time.perf_counter() - start
        logger.info(
            "构建完成 | 向量数量：%d | 索引维度：%d | 构建时间：%.2f 秒",
            index.ntotal, index.d, elapsed,
        )
        print("\n===== FAISS 索引构建统计 =====")
        print(f"向量数量：{index.ntotal}")
        print(f"索引维度：{index.d}")
        print(f"索引类型：IndexIVFFlat（nlist={nlist}，nprobe={nprobe}，METRIC_INNER_PRODUCT）")
        print(f"构建时间：{elapsed:.2f} 秒")
        print(f"索引文件：{INDEX_FILE}")
        print(f"实体映射：{INDEX_ENTITIES_FILE}")
        return 0
    except Exception as exc:  # noqa: BLE001
        logger.exception("构建 FAISS 索引失败：%s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
