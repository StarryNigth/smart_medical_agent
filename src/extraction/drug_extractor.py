"""药物实体抽取器（LLM 结构化输出）。

职责：从文本中抽取 ``list[MedicationEntity]``（通用名 / 类别 / 副作用 / 药物间相互作用）。

实现约束（TDD R1–R7）：
- R1：仅使用 ``src.extraction.schemas.MedicationEntity`` 契约，不手写节点/关系类型字符串；
- R1：抽取模型、温度、输入长度上限均来自 ``.env`` 经 ``config.settings``；
- 使用 LangChain ``ChatOpenAI`` + ``with_structured_output()``。

用法::

    python src/extraction/drug_extractor.py   # 模块自检（真实 LLM 调用），失败退出码非 0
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
from src.extraction.schemas import MedicationEntity, MedicationList  # noqa: E402
from src.knowledge_graph.schema import NodeType, RelationType  # noqa: E402

SYSTEM_PROMPT = f"""你是一名医学信息抽取专家。请从给定文本中抽取全部药物实体，\
严格输出符合指定 JSON 结构的结果（顶层 items 为药物列表）。

抽取规则：
1. name 使用药物通用名（如“氨氯地平”“阿司匹林”），不要商品名/品牌名，去重。
2. category 仅在文本明确描述药物类别时填写（如“钙通道阻滞剂”“ACEI”“他汀类”），否则留空。
3. side_effects 抽取文本提到的该药物副作用列表（如“脚踝水肿”“面部潮红”）；未提及返回空列表。
4. interactions（{RelationType.INTERACTS_WITH.value} 关系，药物→药物）：仅当文本明确描述两种药物之间的
   相互作用时填写 target_medication（另一药物通用名），并尽量填写 severity（high/medium/low）与 description；
   文本未提及相互作用则返回空列表，禁止编造。
5. 只抽取原文提到的药物，严禁补充原文没有的药物；文本中没有药物时返回空列表。"""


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


class DrugExtractor:
    """药物实体抽取器（LLM · 结构化输出）。"""

    def __init__(self, llm: Optional[ChatOpenAI] = None) -> None:
        base_llm = llm if llm is not None else get_extract_llm()
        self.llm = base_llm
        # method="function_calling"：避免默认 json_schema 走 OpenAI SDK 响应解析时，
        # 模型返回 markdown 代码块 JSON 导致 API 层直接抛 ValidationError（见 disease_extractor）
        # include_raw=True：模型偶发返回纯文本时保留 raw 供 extract() 兜底解析
        self.structured_llm = base_llm.with_structured_output(
            MedicationList, method="function_calling", include_raw=True
        )
        self.prompt = ChatPromptTemplate.from_messages(
            [
                ("system", SYSTEM_PROMPT),
                ("human", "待抽取文本：\n{text}"),
            ]
        )
        self.chain = self.prompt | self.structured_llm

    def extract(self, text: str) -> List[MedicationEntity]:
        """从文本中抽取药物实体列表。"""
        prepared = _prepare_text(text)
        output = self.chain.invoke({"text": prepared})
        if isinstance(output, MedicationList):
            return output.items
        if isinstance(output, dict):
            parsed = output.get("parsed")
            if isinstance(parsed, list):
                return [MedicationEntity.model_validate(x) for x in parsed]
            if parsed is not None:
                return (parsed if isinstance(parsed, MedicationList) else MedicationList.model_validate(parsed)).items
            content_text = _strip_code_fence(_coerce_message_text(output.get("raw")))
            try:
                wrapper = MedicationList.model_validate_json(content_text)
            except Exception:
                wrapper = MedicationList.model_validate(json.loads(content_text))
            return wrapper.items
        raise TypeError(f"结构化输出类型异常：{type(output)!r}")


@lru_cache(maxsize=1)
def get_extractor() -> DrugExtractor:
    """获取默认抽取器单例。"""
    return DrugExtractor()


def extract(text: str) -> List[MedicationEntity]:
    """模块级便捷入口：``extract(text) -> list[MedicationEntity]``。"""
    return get_extractor().extract(text)


def _self_check() -> int:
    sample = (
        "氨氯地平属于钙通道阻滞剂，常见副作用有脚踝水肿、面部潮红；"
        "与辛伐他汀合用时可能增加肌肉不良反应风险。"
    )
    try:
        items = DrugExtractor().extract(sample)
    except Exception as exc:  # noqa: BLE001
        print(f"[FAIL] drug_extractor 自检异常：{exc}")
        return 1

    errors = []
    if not items:
        errors.append("未抽取到任何药物")
    for item in items:
        if item.node_type != NodeType.MEDICATION.value:
            errors.append(f"node_type 应为 {NodeType.MEDICATION.value}，实际 {item.node_type}")
        if not item.name:
            errors.append("存在空药物名称")
        for interaction in item.interactions:
            if interaction.relation_type != RelationType.INTERACTS_WITH.value:
                errors.append(f"relation_type 异常：{interaction.relation_type}")

    if errors:
        print("[FAIL] drug_extractor 自检失败：")
        for err in errors:
            print(f"  - {err}")
        return 1
    names = [item.name for item in items]
    print(f"[OK] drug_extractor 自检通过：{len(items)} 个药物 {names}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_self_check())
