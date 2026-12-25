"""科室实体抽取器（LLM 结构化输出）。

职责：从文本中抽取 ``list[DepartmentEntity]``（科室名称 / 楼层位置）。

实现约束（TDD R1–R7）：
- R1：仅使用 ``src.extraction.schemas.DepartmentEntity`` 契约，不手写节点类型字符串；
- R1：抽取模型、温度、输入长度上限均来自 ``.env`` 经 ``config.settings``；
- 使用 LangChain ``ChatOpenAI`` + ``with_structured_output()``。

用法::

    python src/extraction/department_extractor.py   # 模块自检（真实 LLM 调用），失败退出码非 0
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
from src.extraction.schemas import DepartmentEntity, DepartmentList  # noqa: E402
from src.knowledge_graph.schema import NodeType  # noqa: E402

SYSTEM_PROMPT = """你是一名医学信息抽取专家。请从给定文本中抽取就诊科室实体，\
严格输出符合指定 JSON 结构的结果（顶层 items 为科室列表）。

抽取规则：
1. name 使用规范科室名称（如“心血管内科”而非“心内科”、“妇产科”而非“妇科”），去重。
2. floor 仅在文本明确提到科室所在楼层/位置时填写（如“门诊 3 层”），否则留空（null）。
3. description 可选，用简短文字概括科室职能/诊疗范围；原文没有则留空。
4. 只抽取原文提到的科室，不要把疾病名、症状名、药物名、检查项目当作科室。
5. 严禁编造原文没有的信息；文本中没有科室时返回空列表。"""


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


class DepartmentExtractor:
    """科室实体抽取器（LLM · 结构化输出）。"""

    def __init__(self, llm: Optional[ChatOpenAI] = None) -> None:
        base_llm = llm if llm is not None else get_extract_llm()
        self.llm = base_llm
        # method="function_calling"：避免默认 json_schema 走 OpenAI SDK 响应解析时，
        # 模型返回 markdown 代码块 JSON 导致 API 层直接抛 ValidationError（见 disease_extractor）
        # include_raw=True：模型偶发返回纯文本时保留 raw 供 extract() 兜底解析
        self.structured_llm = base_llm.with_structured_output(
            DepartmentList, method="function_calling", include_raw=True
        )
        self.prompt = ChatPromptTemplate.from_messages(
            [
                ("system", SYSTEM_PROMPT),
                ("human", "待抽取文本：\n{text}"),
            ]
        )
        self.chain = self.prompt | self.structured_llm

    def extract(self, text: str) -> List[DepartmentEntity]:
        """从文本中抽取科室实体列表。"""
        prepared = _prepare_text(text)
        output = self.chain.invoke({"text": prepared})
        if isinstance(output, DepartmentList):
            return output.items
        if isinstance(output, dict):
            parsed = output.get("parsed")
            if isinstance(parsed, list):
                return [DepartmentEntity.model_validate(x) for x in parsed]
            if parsed is not None:
                return (parsed if isinstance(parsed, DepartmentList) else DepartmentList.model_validate(parsed)).items
            content_text = _strip_code_fence(_coerce_message_text(output.get("raw")))
            try:
                wrapper = DepartmentList.model_validate_json(content_text)
            except Exception:
                wrapper = DepartmentList.model_validate(json.loads(content_text))
            return wrapper.items
        raise TypeError(f"结构化输出类型异常：{type(output)!r}")


@lru_cache(maxsize=1)
def get_extractor() -> DepartmentExtractor:
    """获取默认抽取器单例。"""
    return DepartmentExtractor()


def extract(text: str) -> List[DepartmentEntity]:
    """模块级便捷入口：``extract(text) -> list[DepartmentEntity]``。"""
    return get_extractor().extract(text)


def _self_check() -> int:
    sample = (
        "患者头痛、头晕，建议到神经内科就诊；神经内科门诊位于门诊楼 3 层。"
        "如伴有视力变化，也可到眼科进一步检查。"
    )
    try:
        items = DepartmentExtractor().extract(sample)
    except Exception as exc:  # noqa: BLE001
        print(f"[FAIL] department_extractor 自检异常：{exc}")
        return 1

    errors = []
    if not items:
        errors.append("未抽取到任何科室")
    for item in items:
        if item.node_type != NodeType.DEPARTMENT.value:
            errors.append(f"node_type 应为 {NodeType.DEPARTMENT.value}，实际 {item.node_type}")
        if not item.name:
            errors.append("存在空科室名称")

    if errors:
        print("[FAIL] department_extractor 自检失败：")
        for err in errors:
            print(f"  - {err}")
        return 1
    names = [item.name for item in items]
    print(f"[OK] department_extractor 自检通过：{len(items)} 个科室 {names}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_self_check())
