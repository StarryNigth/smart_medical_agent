"""疾病实体抽取器（LLM 结构化输出）。

职责：从一段疾病文本中抽取 ``DiseaseEntity`` 及其一对多关联关系
（``HAS_SYMPTOM`` / ``TREATED_BY_MEDICATION`` / ``BELONGS_TO_DEPARTMENT`` /
``INTERACTS_WITH``），返回 ``DiseaseExtractionResult`` 聚合体。

实现约束（TDD R1–R7）：
- R1：只通过 ``src.extraction.schemas`` 使用契约模型，不手写节点/关系类型字符串；
- R1：抽取模型、温度、输入长度上限均来自 ``.env`` 经 ``config.settings``；
- 使用 LangChain ``ChatOpenAI`` + ``with_structured_output()`` 保证输出严格符合 Pydantic 契约。

用法::

    python src/extraction/disease_extractor.py   # 模块自检（真实 LLM 调用），失败退出码非 0
"""

from __future__ import annotations

import json
import re
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import settings  # noqa: E402
from src.common.llm import get_extract_llm  # noqa: E402
from src.extraction.schemas import DiseaseExtractionResult  # noqa: E402
from src.knowledge_graph.schema import NodeType  # noqa: E402

SYSTEM_PROMPT = """你是一名医学信息抽取专家。请从给定的疾病文本中抽取疾病实体及其关联信息，\
严格输出符合指定 JSON 结构的结果。

抽取规则：
1. disease.name 使用标准中文医学术语；description 用 1~3 句话客观概括原文对疾病的介绍。
2. disease.icd_code 仅当原文明确出现 ICD 编码时填写；原文没有编码时留空（null），禁止猜测编造。
3. disease.symptoms（HAS_SYMPTOM 关系，疾病→症状）：仅抽取原文明确提到的症状，使用标准症状名，去重。
4. disease.medications（TREATED_BY_MEDICATION 关系，疾病→药物）：仅抽取原文明确提到的药物，
   使用通用名（不要商品名/品牌名）；category 填写药物类别（原文有则填）；side_effects 填写原文提到的副作用；
   原文明确描述药物间相互作用时，写入该药物的 interactions（INTERACTS_WITH 关系，药物→药物）。
5. disease.departments（BELONGS_TO_DEPARTMENT 关系，疾病→科室）：仅抽取原文提到的就诊科室，
   使用规范科室名称（如“心血管内科”而非“心内科”）；floor 仅在原文提到楼层位置时填写。
6. 严禁编造原文没有的信息；无法确定的字段返回空列表 / null。"""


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


class DiseaseExtractor:
    """疾病实体抽取器（LLM · 结构化输出）。"""

    def __init__(self, llm: Optional[ChatOpenAI] = None) -> None:
        base_llm = llm if llm is not None else get_extract_llm()
        self.llm = base_llm
        # method="function_calling"：走 OpenAI 兼容的 tool calling，由 LangChain 解析结果。
        # 不用默认 json_schema：LangChain 会改用 OpenAI SDK 的 response_format 解析，
        # 当模型（如 DeepSeek）返回 markdown 代码块包裹的 JSON 时，SDK 在 API 调用层
        # 直接抛 pydantic ValidationError，绕过了 LangChain 的 include_raw 兜底。
        # include_raw=True：解析失败时不抛异常，返回 raw 消息供 extract() 自行清洗解析。
        self.structured_llm = base_llm.with_structured_output(
            DiseaseExtractionResult, method="function_calling", include_raw=True
        )
        self.prompt = ChatPromptTemplate.from_messages(
            [
                ("system", SYSTEM_PROMPT),
                ("human", "疾病文本：\n{text}"),
            ]
        )
        self.chain = self.prompt | self.structured_llm

    def extract(self, text: str) -> DiseaseExtractionResult:
        """从疾病文本中抽取疾病实体与关联关系。

        Args:
            text: 疾病描述文本（原始文本或清洗后的文本均可）。

        Returns:
            ``DiseaseExtractionResult``（内含 ``DiseaseEntity`` 及症状/药物/科室列表）。
        """
        prepared = _prepare_text(text)
        output = self.chain.invoke({"text": prepared})

        if isinstance(output, DiseaseExtractionResult):
            return output
        if isinstance(output, dict):
            parsed = output.get("parsed")
            if isinstance(parsed, DiseaseExtractionResult):
                return parsed
            if isinstance(parsed, dict):
                return DiseaseExtractionResult.model_validate(parsed)
            # parsed 为 None：回退解析 raw 消息文本
            content_text = _strip_code_fence(_coerce_message_text(output.get("raw")))
            try:
                return DiseaseExtractionResult.model_validate_json(content_text)
            except Exception:
                # 再兜底：若是普通 JSON 对象字符串
                return DiseaseExtractionResult.model_validate(json.loads(content_text))
        raise TypeError(f"结构化输出类型异常：{type(output)!r}")


@lru_cache(maxsize=1)
def get_extractor() -> DiseaseExtractor:
    """获取默认抽取器单例。"""
    return DiseaseExtractor()


def extract(text: str) -> DiseaseExtractionResult:
    """模块级便捷入口：``extract(text) -> DiseaseExtractionResult``。"""
    return get_extractor().extract(text)


def _self_check() -> int:
    sample = (
        "高血压是以体循环动脉压升高为主要表现的慢性病，常见症状有头痛、头晕、心悸，"
        "可就诊心血管内科，常用药物有氨氯地平（钙通道阻滞剂，副作用包括脚踝水肿、面部潮红）；"
        "与辛伐他汀合用时需注意相互作用。ICD编码：I10。"
    )
    try:
        result = DiseaseExtractor().extract(sample)
    except Exception as exc:  # noqa: BLE001
        print(f"[FAIL] disease_extractor 自检异常：{exc}")
        return 1

    disease = result.disease
    errors = []
    if not disease.name:
        errors.append("未抽取到疾病名称")
    if disease.node_type != NodeType.DISEASE.value:
        errors.append(f"node_type 应为 {NodeType.DISEASE.value}，实际 {disease.node_type}")
    for symptom in disease.symptoms:
        if symptom.node_type != NodeType.SYMPTOM.value:
            errors.append(f"症状 node_type 异常：{symptom.node_type}")
    for medication in disease.medications:
        if medication.node_type != NodeType.MEDICATION.value:
            errors.append(f"药物 node_type 异常：{medication.node_type}")
    for department in disease.departments:
        if department.node_type != NodeType.DEPARTMENT.value:
            errors.append(f"科室 node_type 异常：{department.node_type}")

    if errors:
        print("[FAIL] disease_extractor 自检失败：")
        for err in errors:
            print(f"  - {err}")
        return 1
    print(
        f"[OK] disease_extractor 自检通过：疾病={disease.name}，"
        f"症状={len(disease.symptoms)}，药物={len(disease.medications)}，科室={len(disease.departments)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_self_check())
