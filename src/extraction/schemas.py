"""医疗实体与关系抽取的 Pydantic 契约模型（R1/R2/R3）。

设计约束：
- **R1 单一事实来源**：节点类型、关系类型、值域枚举一律从
  ``src/knowledge_graph/schema.py`` 导入（``NodeType`` / ``RelationType`` /
  ``SeverityLevel``），本文件只使用 ``.value`` 拼装，不定义任何 Enum、
  不手写类型名字符串。
- **R2 契约先行**：本文件依赖 ``schema.py``，位于抽取模块最上游；
  下游 ``disease_extractor.py`` 等直接使用本文件模型。
- **字段说明**：每个字段都带 ``Field(description=...)``，既供 LLM
  结构化输出理解字段含义，也作为人工可读契约。
- **一对多关系**：源实体中使用 ``List[...]`` 承载多目标（症状 / 药物 / 科室 /
  药物相互作用）；可选字段使用 ``Optional[...] = None``。

本文件覆盖的 4 条关系（其余关系按 TDD 后续模块逐步扩展）：
- ``HAS_SYMPTOM``：``DiseaseEntity.symptoms``（疾病 → 症状）
- ``TREATED_BY_MEDICATION``：``DiseaseEntity.medications``（疾病 → 药物）
- ``BELONGS_TO_DEPARTMENT``：``DiseaseEntity.departments``（疾病 → 科室）
- ``INTERACTS_WITH``：``MedicationEntity.interactions``（药物 → 药物）

模块自检::

    python src/extraction/schemas.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Optional, get_args

from pydantic import BaseModel, Field

# 允许 ``python src/extraction/schemas.py`` 直接运行
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.knowledge_graph.schema import (  # noqa: E402
    NodeType,
    RelationType,
    SeverityLevel,
)

_NODE_TYPE_DESC_TPL = "节点类型标签（NodeType），固定为 {node_type}"


class SymptomEntity(BaseModel):
    """症状实体（NodeType.SYMPTOM）。

    作为 ``HAS_SYMPTOM`` 关系的目标节点之一，也用于药物副作用等场景。
    """

    node_type: str = Field(
        default=NodeType.SYMPTOM.value,
        description=_NODE_TYPE_DESC_TPL.format(node_type=NodeType.SYMPTOM.value),
    )
    name: str = Field(
        ...,
        min_length=1,
        description="症状名称，使用标准中文术语，如“头痛”“呼吸困难”",
    )
    severity: Optional[SeverityLevel] = Field(
        default=None,
        description=(
            "症状严重程度，可选值："
            + " / ".join(level.value for level in SeverityLevel)
            + "；无法判断时留空（None）"
        ),
    )
    description: Optional[str] = Field(
        default=None,
        description="症状的补充说明（如典型表现、持续时间等），无信息时留空",
    )


class DepartmentEntity(BaseModel):
    """科室实体（NodeType.DEPARTMENT）。

    作为 ``BELONGS_TO_DEPARTMENT`` 关系的目标节点。
    """

    node_type: str = Field(
        default=NodeType.DEPARTMENT.value,
        description=_NODE_TYPE_DESC_TPL.format(node_type=NodeType.DEPARTMENT.value),
    )
    name: str = Field(
        ...,
        min_length=1,
        description="标准科室名称，如“心血管内科”“消化内科”“骨科”",
    )
    floor: Optional[str] = Field(
        default=None,
        description="科室楼层/位置（如“门诊 3 层”），原文未提及则留空",
    )
    description: Optional[str] = Field(
        default=None,
        description="科室职能或诊疗范围的简要说明，无信息时留空",
    )


class MedicationInteraction(BaseModel):
    """药物相互作用关系（RelationType.INTERACTS_WITH，药物 → 药物）。

    挂载在 ``MedicationEntity.interactions`` 下，支持一对多。
    """

    relation_type: str = Field(
        default=RelationType.INTERACTS_WITH.value,
        description=(
            f"关系类型标签（RelationType），固定为 {RelationType.INTERACTS_WITH.value}"
            "（药物-药物相互作用）"
        ),
    )
    target_medication: str = Field(
        ...,
        min_length=1,
        description="与当前药物发生相互作用的另一种药物名称",
    )
    severity: Optional[SeverityLevel] = Field(
        default=None,
        description=(
            "相互作用严重程度，可选值："
            + " / ".join(level.value for level in SeverityLevel)
            + "；未提及则留空"
        ),
    )
    description: Optional[str] = Field(
        default=None,
        description="相互作用机制、临床后果或联用提示，无信息时留空",
    )


class MedicationEntity(BaseModel):
    """药物实体（NodeType.MEDICATION）。

    作为 ``TREATED_BY_MEDICATION`` 关系的目标节点，并可通过 ``interactions``
    承载 ``INTERACTS_WITH``（药物-药物相互作用）关系。
    """

    node_type: str = Field(
        default=NodeType.MEDICATION.value,
        description=_NODE_TYPE_DESC_TPL.format(node_type=NodeType.MEDICATION.value),
    )
    name: str = Field(
        ...,
        min_length=1,
        description="药物通用名称（不使用商品名/品牌名），如“氨氯地平”“阿司匹林”",
    )
    category: Optional[str] = Field(
        default=None,
        description="药物类别，如“钙通道阻滞剂”“ACEI”“他汀类”；未提及则留空",
    )
    side_effects: List[str] = Field(
        default_factory=list,
        description="该药物的常见副作用列表（可空列表），支持一对多",
    )
    interactions: List[MedicationInteraction] = Field(
        default_factory=list,
        description=(
            f"{RelationType.INTERACTS_WITH.value} 关系列表：该药与其他药物的相互作用"
            "（药物 → 药物），支持一对多"
        ),
    )


class DiseaseEntity(BaseModel):
    """疾病实体（NodeType.DISEASE）。

    通过列表字段承载三条一对多关系：
    - ``symptoms``：``HAS_SYMPTOM``（疾病 → 症状）
    - ``medications``：``TREATED_BY_MEDICATION``（疾病 → 药物）
    - ``departments``：``BELONGS_TO_DEPARTMENT``（疾病 → 科室）
    """

    node_type: str = Field(
        default=NodeType.DISEASE.value,
        description=_NODE_TYPE_DESC_TPL.format(node_type=NodeType.DISEASE.value),
    )
    name: str = Field(
        ...,
        min_length=1,
        description="疾病名称，使用标准医学术语，如“高血压”“2型糖尿病”",
    )
    description: str = Field(
        ...,
        description="疾病定义/简介（通俗易懂的医学描述）",
    )
    icd_code: Optional[str] = Field(
        default=None,
        description="ICD 编码（如“I10”），原文未提供或无法确定时留空",
    )
    symptoms: List[SymptomEntity] = Field(
        default_factory=list,
        description=(
            f"{RelationType.HAS_SYMPTOM.value} 关系列表：该疾病的症状（疾病 → 症状），"
            "支持一对多"
        ),
    )
    medications: List[MedicationEntity] = Field(
        default_factory=list,
        description=(
            f"{RelationType.TREATED_BY_MEDICATION.value} 关系列表：该疾病的治疗药物"
            "（疾病 → 药物），支持一对多"
        ),
    )
    departments: List[DepartmentEntity] = Field(
        default_factory=list,
        description=(
            f"{RelationType.BELONGS_TO_DEPARTMENT.value} 关系列表：该疾病的就诊科室"
            "（疾病 → 科室），支持一对多"
        ),
    )


class DiseaseExtractionResult(BaseModel):
    """疾病抽取结果聚合体（抽取器 ``extract()`` 的统一返回类型）。

    聚合一个疾病主体及其抽取到的症状 / 药物 / 科室实体与关系；
    ``INTERACTS_WITH`` 关系通过 ``disease.medications[*].interactions`` 携带。
    """

    disease: DiseaseEntity = Field(
        ...,
        description="疾病主体实体，内含一对多的症状 / 药物 / 科室关联列表",
    )


class SymptomList(BaseModel):
    """症状实体列表包装体（``with_structured_output`` 要求顶层为对象而非数组）。"""

    items: List[SymptomEntity] = Field(
        default_factory=list,
        description="从文本中抽取到的症状实体列表，无则返回空列表",
    )


class MedicationList(BaseModel):
    """药物实体列表包装体（``with_structured_output`` 要求顶层为对象而非数组）。"""

    items: List[MedicationEntity] = Field(
        default_factory=list,
        description="从文本中抽取到的药物实体列表（含副作用与相互作用），无则返回空列表",
    )


class DepartmentList(BaseModel):
    """科室实体列表包装体（``with_structured_output`` 要求顶层为对象而非数组）。"""

    items: List[DepartmentEntity] = Field(
        default_factory=list,
        description="从文本中抽取到的科室实体列表，无则返回空列表",
    )


# ===========================================================================
# 模块自检（python src/extraction/schemas.py）
# ===========================================================================
def _self_check() -> int:
    errors: List[str] = []

    # 1) 每个模型字段都必须是带 description 的 Field
    models = [
        SymptomEntity, DepartmentEntity, MedicationInteraction,
        MedicationEntity, DiseaseEntity, DiseaseExtractionResult,
        SymptomList, MedicationList, DepartmentList,
    ]
    for model in models:
        for field_name, field_info in model.model_fields.items():
            if not field_info.description:
                errors.append(f"{model.__name__}.{field_name} 缺少 Field(description=...)")

    # 2) 默认 node_type / relation_type 必须来自 schema.py 枚举
    if SymptomEntity.model_fields["node_type"].default != NodeType.SYMPTOM.value:
        errors.append("SymptomEntity.node_type 默认值错误")
    if DepartmentEntity.model_fields["node_type"].default != NodeType.DEPARTMENT.value:
        errors.append("DepartmentEntity.node_type 默认值错误")
    if MedicationEntity.model_fields["node_type"].default != NodeType.MEDICATION.value:
        errors.append("MedicationEntity.node_type 默认值错误")
    if DiseaseEntity.model_fields["node_type"].default != NodeType.DISEASE.value:
        errors.append("DiseaseEntity.node_type 默认值错误")
    if MedicationInteraction.model_fields["relation_type"].default != RelationType.INTERACTS_WITH.value:
        errors.append("MedicationInteraction.relation_type 默认值错误")

    # 3) 一对多列表字段存在且默认空列表
    for model, field_name in [
        (DiseaseEntity, "symptoms"),
        (DiseaseEntity, "medications"),
        (DiseaseEntity, "departments"),
        (MedicationEntity, "side_effects"),
        (MedicationEntity, "interactions"),
    ]:
        info = model.model_fields.get(field_name)
        if info is None:
            errors.append(f"{model.__name__} 缺少列表字段 {field_name}")
        elif info.default_factory is None:  # type: ignore[attr-defined]
            errors.append(f"{model.__name__}.{field_name} 应使用 default_factory=list")
        elif "list" not in str(info.annotation).lower():
            errors.append(f"{model.__name__}.{field_name} 不是 list 类型")

    # 4) Optional 可选字段
    for model, field_name in [
        (SymptomEntity, "severity"),
        (DepartmentEntity, "floor"),
        (MedicationEntity, "category"),
        (DiseaseEntity, "icd_code"),
        (MedicationInteraction, "severity"),
    ]:
        info = model.model_fields.get(field_name)
        if info is None:
            errors.append(f"{model.__name__} 缺少可选字段 {field_name}")
        elif type(None) not in get_args(info.annotation):
            errors.append(f"{model.__name__}.{field_name} 应为 Optional 类型")

    # 5) 实例化 + 序列化冒烟
    result = DiseaseExtractionResult(
        disease=DiseaseEntity(
            name="高血压",
            description="以体循环动脉压升高为主要表现的慢性病。",
            icd_code="I10",
            symptoms=[SymptomEntity(name="头痛", severity=SeverityLevel.MEDIUM)],
            medications=[
                MedicationEntity(
                    name="氨氯地平",
                    category="钙通道阻滞剂",
                    side_effects=["脚踝水肿", "面部潮红"],
                    interactions=[
                        MedicationInteraction(
                            target_medication="辛伐他汀",
                            severity=SeverityLevel.LOW,
                            description="合用可轻度升高他汀血药浓度。",
                        )
                    ],
                )
            ],
            departments=[DepartmentEntity(name="心血管内科", floor="门诊 3 层")],
        )
    )
    data = result.model_dump()
    if data["disease"]["symptoms"][0]["node_type"] != NodeType.SYMPTOM.value:
        errors.append("序列化结果 node_type 异常")
    if data["disease"]["medications"][0]["interactions"][0]["relation_type"] != RelationType.INTERACTS_WITH.value:
        errors.append("序列化结果 relation_type 异常")

    if errors:
        print("[FAIL] schemas.py 自检失败：")
        for err in errors:
            print(f"  - {err}")
        return 1
    print(
        "[OK] schemas.py 自检通过："
        f"{len(models)} 个模型，字段描述/列表关系/Optional/枚举引用全部正常"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_self_check())
