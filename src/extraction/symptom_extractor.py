"""症状实体抽取器（LLM 结构化输出）。

职责：从文本中抽取 ``list[SymptomEntity]``（每个症状含 name / severity / description）。

实现约束（TDD R1–R7）：
- R1：仅使用 ``src.extraction.schemas.SymptomEntity`` 契约，不手写节点类型字符串；
- R1：抽取模型、温度、输入长度上限均来自 ``.env`` 经 ``config.settings``；
- 使用 LangChain ``ChatOpenAI`` + ``with_structured_output()``。

用法::

    python src/extraction/symptom_extractor.py   # 模块自检（真实 LLM 调用），失败退出码非 0
"""

from __future__ import annotations

import json
import re
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, List, Optional

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import settings  # noqa: E402
from src.common.llm import get_extract_llm  # noqa: E402
from src.extraction.schemas import SymptomEntity, SymptomList  # noqa: E402
from src.knowledge_graph.schema import NodeType  # noqa: E402

SYSTEM_PROMPT = """你是一名医学信息抽取专家。请从给定文本中抽取全部症状实体，\
严格输出符合指定 JSON 结构的结果（顶层 items 为症状列表）。

抽取规则：
1. name 使用标准中文症状术语（如“头痛”“恶心”“呼吸困难”），去重。
2. severity 仅在文本明确描述严重程度时填写：轻/轻度→low，中/中度→medium，重/剧烈/严重→high；
   文本未提及严重程度时留空（null），不要臆测。
3. description 可选，用简短短语描述该症状在文本中的特征（如持续时间、伴随表现）；没有则留空。
4. 只抽取“症状/体征”，不要把疾病名、药物名、科室名、检查项目当作症状。
5. 严禁编造原文没有的信息；文本中没有症状时返回空列表。"""


def _prepare_text(text: str) -> str:
    """校验并截断输入文本（长度上限来自 settings.extraction_max_input_chars）。"""
    if not isinstance(text, str):
        raise ValueError("输入文本必须是字符串")
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("输入文本不能为空")
    limit = settings.extraction_max_input_chars
    if limit > 0 and len(cleaned) > limit:
        cleaned = cleaned[:limit]
    return cleaned


def _strip_code_fence(content: str) -> str:
    """去掉模型偶尔包裹 JSON 的 markdown 代码块围栏。"""
    content = content.strip()
    content = re.sub(r"^```(?:json)?\s*", "", content, flags=re.IGNORECASE)
    content = re.sub(r"\s*```$", "", content)
    return content.strip()


def _coerce_message_text(raw: Any) -> str:
    """把 AIMessage / dict / str 统一成文本。"""
    content = getattr(raw, "content", raw)
    if isinstance(content, list):
        parts = []
        for chunk in content:
            if isinstance(chunk, dict):
                parts.append(str(chunk.get("text", "")))
            else:
                parts.append(str(chunk))
        content = "".join(parts)
    return str(content)


class SymptomExtractor:
    """症状实体抽取器（LLM · 结构化输出）。"""

    def __init__(self, llm: Optional[ChatOpenAI] = None) -> None:
        base_llm = llm if llm is not None else get_extract_llm()
        self.llm = base_llm
        # method="function_calling"：避免默认 json_schema 走 OpenAI SDK 响应解析时，
        # 模型返回 markdown 代码块 JSON 导致 API 层直接抛 ValidationError（见 disease_extractor）
        # include_raw=True：模型偶发返回纯文本时保留 raw 供 extract() 兜底解析
        self.structured_llm = base_llm.with_structured_output(
            SymptomList, method="function_calling", include_raw=True
        )
        self.prompt = ChatPromptTemplate.from_messages(
            [
                ("system", SYSTEM_PROMPT),
                ("human", "待抽取文本：\n{text}"),
            ]
        )
        self.chain = self.prompt | self.structured_llm

    def extract(self, text: str) -> List[SymptomEntity]:
        """从文本中抽取症状实体列表。"""
        prepared = _prepare_text(text)
        output = self.chain.invoke({"text": prepared})
        if isinstance(output, SymptomList):
            return output.items
        if isinstance(output, dict):
            parsed = output.get("parsed")
            if isinstance(parsed, list):
                return [SymptomEntity.model_validate(x) for x in parsed]
            if parsed is not None:
                return (parsed if isinstance(parsed, SymptomList) else SymptomList.model_validate(parsed)).items
            content_text = _strip_code_fence(_coerce_message_text(output.get("raw")))
            try:
                wrapper = SymptomList.model_validate_json(content_text)
            except Exception:
                wrapper = SymptomList.model_validate(json.loads(content_text))
            return wrapper.items
        raise TypeError(f"结构化输出类型异常：{type(output)!r}")


@lru_cache(maxsize=1)
def get_extractor() -> SymptomExtractor:
    """获取默认抽取器单例。"""
    return SymptomExtractor()


def extract(text: str) -> List[SymptomEntity]:
    """模块级便捷入口：``extract(text) -> list[SymptomEntity]``。"""
    return get_extractor().extract(text)


def _self_check() -> int:
    sample = (
        "患者三天前开始出现剧烈头痛，伴恶心、呕吐，并有轻度发热，无呼吸困难。"
    )
    try:
        items = SymptomExtractor().extract(sample)
    except Exception as exc:  # noqa: BLE001
        print(f"[FAIL] symptom_extractor 自检异常：{exc}")
        return 1

    errors = []
    if not items:
        errors.append("未抽取到任何症状")
    for item in items:
        if item.node_type != NodeType.SYMPTOM.value:
            errors.append(f"node_type 应为 {NodeType.SYMPTOM.value}，实际 {item.node_type}")
        if not item.name:
            errors.append("存在空症状名称")

    if errors:
        print("[FAIL] symptom_extractor 自检失败：")
        for err in errors:
            print(f"  - {err}")
        return 1
    names = [item.name for item in items]
    print(f"[OK] symptom_extractor 自检通过：{len(items)} 个症状 {names}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_self_check())
