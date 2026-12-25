"""批量实体/关系抽取脚本（LLM 结构化抽取）。

流程：
1. 读取 ``data/processed/diseases.json``（清洗后的疾病数据）；
2. 对每条记录构造原始文本，调用 ``src/extraction`` 的抽取器（ChatOpenAI +
   ``with_structured_output``）让 LLM 抽取疾病 / 症状 / 药物 / 科室实体与关系；
   ``--no-llm`` 时退化为纯字典转换（用于离线测试，不调用 LLM）；
3. 汇总去重后保存：
   - ``data/knowledge_graph/entities.json``（实体列表，结构 ``{name, type, data}``）
   - ``data/knowledge_graph/relations.json``（关系列表，结构 ``{source, target, type, properties}``）
4. 输出统计：按类型统计实体数 / 关系数、失败数；
5. 断点续传：不加 ``--resume`` 会清空断点与旧产物、全量重抽；
   加 ``--resume`` 跳过 checkpoint 中已成功处理的记录（失败记录会重试）。

用法::

    python scripts/run_extraction.py                  # 全量重抽（清空断点）
    python scripts/run_extraction.py --resume         # 断点续跑
    python scripts/run_extraction.py --no-llm         # 离线字典转换（测试用）
    python scripts/run_extraction.py --limit 3        # 仅处理前 N 条（调试用）
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from tqdm import tqdm

# 让 ``python scripts/run_extraction.py`` 从任意工作目录都能 import 项目包
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.paths import DATA_KG_DIR, DATA_PROCESSED_DIR, LOGS_DIR  # noqa: E402
from config.settings import settings  # noqa: E402
from src.common.logger import setup_logger  # noqa: E402
from src.extraction.department_extractor import DepartmentExtractor  # noqa: E402
from src.extraction.disease_extractor import DiseaseExtractor  # noqa: E402
from src.extraction.drug_extractor import DrugExtractor  # noqa: E402
from src.extraction.schemas import (  # noqa: E402
    DepartmentEntity,
    DiseaseExtractionResult,
    MedicationEntity,
    SymptomEntity,
)
from src.extraction.symptom_extractor import SymptomExtractor  # noqa: E402
from src.knowledge_graph.schema import NodeType, RelationType  # noqa: E402

logger = setup_logger("extraction.batch", "extraction.log")

INPUT_FILE = DATA_PROCESSED_DIR / "diseases.json"
ENTITIES_FILE = DATA_KG_DIR / "entities.json"
RELATIONS_FILE = DATA_KG_DIR / "relations.json"
CHECKPOINT_FILE = DATA_KG_DIR / ".extraction_checkpoint.json"

# 本轮抽取覆盖的节点/关系类型（均为 schema.py 枚举值，R1）
ALLOWED_ENTITY_TYPES = {
    NodeType.DISEASE.value,
    NodeType.SYMPTOM.value,
    NodeType.MEDICATION.value,
    NodeType.DEPARTMENT.value,
}
ALLOWED_RELATION_TYPES = {
    RelationType.HAS_SYMPTOM.value,
    RelationType.TREATED_BY_MEDICATION.value,
    RelationType.BELONGS_TO_DEPARTMENT.value,
    RelationType.INTERACTS_WITH.value,
    RelationType.HAS_SIDE_EFFECT.value,
}

# 断点落盘 / 产物落盘间隔（条）
CHECKPOINT_SAVE_EVERY = 1
OUTPUT_SAVE_EVERY = 10

# 单字段进入提示词时的字符上限（防止某一超长字段把其他信息挤出 max_input_chars 窗口）
FIELD_CHAR_LIMITS = {
    "description": 2400,
    "treatment": 2400,
    "causes": 600,
    "symptoms_text": 800,
    "examinations": 600,
    "prevention": 500,
    "diet": 400,
    "precautions": 600,
}


# ===========================================================================
# 文本构造
# ===========================================================================
def build_extraction_text(record: Dict[str, Any]) -> str:
    """把一条清洗后的疾病记录拼装为发送给 LLM 的原始文本。

    字段按重要程度排序：名称 → 科室/症状/药物列表 → 描述 → 治疗 → 其他；
    超长字段按 ``FIELD_CHAR_LIMITS`` 截断，保证关键信息都进入提示词窗口。
    """
    parts: List[str] = [f"疾病名称：{record.get('name', '')}"]

    if record.get("department"):
        parts.append("就诊科室：" + str(record["department"]))
    if record.get("symptoms"):
        parts.append("症状列表：" + "、".join(record["symptoms"]))
    if record.get("drugs"):
        parts.append("药品列表：" + "、".join(record["drugs"]))

    field_labels = [
        ("description", "疾病描述"),
        ("treatment", "治疗方案"),
        ("causes", "病因"),
        ("symptoms_text", "症状表现"),
        ("examinations", "检查项目"),
        ("prevention", "预防"),
        ("diet", "饮食"),
        ("precautions", "注意事项"),
    ]
    for field, label in field_labels:
        value = str(record.get(field) or "").strip()
        if not value:
            continue
        limit = FIELD_CHAR_LIMITS.get(field)
        if limit and len(value) > limit:
            value = value[:limit]
        parts.append(f"{label}：{value}")

    return "\n".join(parts)


# ===========================================================================
# 实体 / 关系序列化（R1：类型名全部来自 schema.py 枚举）
# ===========================================================================
def _compact_data(data: Dict[str, Any]) -> Dict[str, Any]:
    """去掉值为 None / 空列表 / 空字符串 的属性，保持输出精简。"""
    result: Dict[str, Any] = {}
    for key, value in data.items():
        if value is None:
            continue
        if isinstance(value, (list, dict, str)) and len(value) == 0:
            continue
        result[key] = value
    return result


def _enum_value(value: Any) -> Any:
    """把 StrEnum 等枚举值转为纯字符串。"""
    return value.value if hasattr(value, "value") else value


def serialize_entities(result: DiseaseExtractionResult) -> List[Dict[str, Any]]:
    """把 ``DiseaseExtractionResult`` 序列化为实体列表 ``{name, type, data}``。"""
    entities: List[Dict[str, Any]] = []
    disease = result.disease

    entities.append({
        "name": disease.name,
        "type": NodeType.DISEASE.value,
        "data": _compact_data({
            "description": disease.description,
            "icd_code": disease.icd_code,
        }),
    })

    for symptom in disease.symptoms:
        entities.append({
            "name": symptom.name,
            "type": NodeType.SYMPTOM.value,
            "data": _compact_data({
                "severity": _enum_value(symptom.severity),
                "description": symptom.description,
            }),
        })

    for medication in disease.medications:
        entities.append({
            "name": medication.name,
            "type": NodeType.MEDICATION.value,
            "data": _compact_data({
                "category": medication.category,
                "side_effects": list(medication.side_effects),
            }),
        })
        # 副作用本身也是症状节点（HAS_SIDE_EFFECT 目标）
        for side_effect in medication.side_effects:
            entities.append({
                "name": side_effect,
                "type": NodeType.SYMPTOM.value,
                "data": {},
            })
        # 药物相互作用的另一药物也作为 Medication 节点
        for interaction in medication.interactions:
            entities.append({
                "name": interaction.target_medication,
                "type": NodeType.MEDICATION.value,
                "data": {},
            })

    for department in disease.departments:
        entities.append({
            "name": department.name,
            "type": NodeType.DEPARTMENT.value,
            "data": _compact_data({
                "floor": department.floor,
                "description": department.description,
            }),
        })

    return entities


def serialize_relations(result: DiseaseExtractionResult) -> List[Dict[str, Any]]:
    """把 ``DiseaseExtractionResult`` 序列化为关系列表。

    仅产出正向关系（R6 单向原则）：
    - ``HAS_SYMPTOM``：疾病 → 症状
    - ``TREATED_BY_MEDICATION``：疾病 → 药物
    - ``BELONGS_TO_DEPARTMENT``：疾病 → 科室
    - ``INTERACTS_WITH``：药物 → 药物
    - ``HAS_SIDE_EFFECT``：药物 → 症状（副作用）
    """
    relations: List[Dict[str, Any]] = []
    disease = result.disease

    for symptom in disease.symptoms:
        relations.append({
            "source": disease.name,
            "target": symptom.name,
            "type": RelationType.HAS_SYMPTOM.value,
            "properties": {},
        })

    for department in disease.departments:
        relations.append({
            "source": disease.name,
            "target": department.name,
            "type": RelationType.BELONGS_TO_DEPARTMENT.value,
            "properties": {},
        })

    for medication in disease.medications:
        relations.append({
            "source": disease.name,
            "target": medication.name,
            "type": RelationType.TREATED_BY_MEDICATION.value,
            "properties": {},
        })
        for side_effect in medication.side_effects:
            relations.append({
                "source": medication.name,
                "target": side_effect,
                "type": RelationType.HAS_SIDE_EFFECT.value,
                "properties": {},
            })
        for interaction in medication.interactions:
            props = _compact_data({
                "severity": _enum_value(interaction.severity),
                "description": interaction.description,
            })
            relations.append({
                "source": medication.name,
                "target": interaction.target_medication,
                "type": RelationType.INTERACTS_WITH.value,
                "properties": props,
            })

    return relations


# ===========================================================================
# 单条记录抽取：LLM 模式（默认）
# ===========================================================================
class LLMExtractionRunner:
    """持有抽取器实例，供工作线程复用（无状态调用）。"""

    def __init__(self) -> None:
        # 提前构造全部抽取器，避免多线程首次访问时懒加载竞争
        self.disease_extractor = DiseaseExtractor()
        self.symptom_extractor = SymptomExtractor()
        self.drug_extractor = DrugExtractor()
        self.department_extractor = DepartmentExtractor()

    def extract(self, record: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """LLM 抽取一条记录 → (entities, relations)。"""
        text = build_extraction_text(record)
        result = self.disease_extractor.extract(text)
        if not isinstance(result, DiseaseExtractionResult):
            raise TypeError(f"抽取结果类型异常：{type(result)!r}")
        if not result.disease.name:
            # 模型未给出疾病名时用记录名兜底
            result.disease.name = str(record.get("name", "")).strip()
        if not result.disease.name:
            raise ValueError("抽取结果缺少疾病名称")

        entities = serialize_entities(result)
        relations = serialize_relations(result)

        # 兜底：主抽取遗漏时，对记录里明确存在对应内容的维度调用专用抽取器补齐
        disease_name = result.disease.name
        if not result.disease.symptoms and (record.get("symptoms") or record.get("symptoms_text")):
            symptoms: List[SymptomEntity] = self.symptom_extractor.extract(text)
            for s in symptoms:
                entities.append({
                    "name": s.name,
                    "type": NodeType.SYMPTOM.value,
                    "data": _compact_data({
                        "severity": _enum_value(s.severity),
                        "description": s.description,
                    }),
                })
                relations.append({
                    "source": disease_name,
                    "target": s.name,
                    "type": RelationType.HAS_SYMPTOM.value,
                    "properties": {},
                })

        if not result.disease.medications and record.get("drugs"):
            medications: List[MedicationEntity] = self.drug_extractor.extract(text)
            for m in medications:
                entities.append({
                    "name": m.name,
                    "type": NodeType.MEDICATION.value,
                    "data": _compact_data({
                        "category": m.category,
                        "side_effects": list(m.side_effects),
                    }),
                })
                relations.append({
                    "source": disease_name,
                    "target": m.name,
                    "type": RelationType.TREATED_BY_MEDICATION.value,
                    "properties": {},
                })
                for side_effect in m.side_effects:
                    entities.append({"name": side_effect, "type": NodeType.SYMPTOM.value, "data": {}})
                    relations.append({
                        "source": m.name,
                        "target": side_effect,
                        "type": RelationType.HAS_SIDE_EFFECT.value,
                        "properties": {},
                    })
                for interaction in m.interactions:
                    entities.append({
                        "name": interaction.target_medication,
                        "type": NodeType.MEDICATION.value,
                        "data": {},
                    })
                    relations.append({
                        "source": m.name,
                        "target": interaction.target_medication,
                        "type": RelationType.INTERACTS_WITH.value,
                        "properties": _compact_data({
                            "severity": _enum_value(interaction.severity),
                            "description": interaction.description,
                        }),
                    })

        if not result.disease.departments and record.get("department"):
            departments: List[DepartmentEntity] = self.department_extractor.extract(text)
            for d in departments:
                entities.append({
                    "name": d.name,
                    "type": NodeType.DEPARTMENT.value,
                    "data": _compact_data({"floor": d.floor, "description": d.description}),
                })
                relations.append({
                    "source": disease_name,
                    "target": d.name,
                    "type": RelationType.BELONGS_TO_DEPARTMENT.value,
                    "properties": {},
                })

        return entities, relations


# ===========================================================================
# 单条记录抽取：离线字典转换模式（--no-llm）
# ===========================================================================
def extract_by_dict(record: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """离线字典转换：直接使用清洗后记录的字段构造实体/关系（不调用 LLM，测试用）。"""
    name = str(record.get("name", "")).strip()
    if not name:
        raise ValueError("记录缺少疾病名称")

    entities: List[Dict[str, Any]] = [{
        "name": name,
        "type": NodeType.DISEASE.value,
        "data": _compact_data({
            "description": record.get("description"),
            "icd_code": record.get("icd_code"),
        }),
    }]
    relations: List[Dict[str, Any]] = []

    for symptom in record.get("symptoms") or []:
        symptom = str(symptom).strip()
        if not symptom:
            continue
        entities.append({"name": symptom, "type": NodeType.SYMPTOM.value, "data": {}})
        relations.append({
            "source": name,
            "target": symptom,
            "type": RelationType.HAS_SYMPTOM.value,
            "properties": {},
        })

    for drug in record.get("drugs") or []:
        drug = str(drug).strip()
        if not drug:
            continue
        entities.append({"name": drug, "type": NodeType.MEDICATION.value, "data": {}})
        relations.append({
            "source": name,
            "target": drug,
            "type": RelationType.TREATED_BY_MEDICATION.value,
            "properties": {},
        })

    departments = record.get("departments") or []
    if not departments and record.get("department"):
        departments = [p for p in str(record["department"]).split("、") if p]
    for dept in departments:
        dept = str(dept).strip()
        if not dept:
            continue
        entities.append({"name": dept, "type": NodeType.DEPARTMENT.value, "data": {}})
        relations.append({
            "source": name,
            "target": dept,
            "type": RelationType.BELONGS_TO_DEPARTMENT.value,
            "properties": {},
        })

    return entities, relations


# ===========================================================================
# 汇总聚合（跨疾病去重合并）
# ===========================================================================
def _merge_data(base: Dict[str, Any], other: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(base)
    for key, value in other.items():
        if value is None or value == "" or value == []:
            continue
        if key not in merged or merged[key] in (None, "", []):
            merged[key] = value
        elif isinstance(value, list) and isinstance(merged[key], list):
            existing = list(merged[key])
            seen = {json.dumps(x, ensure_ascii=False, sort_keys=True) for x in existing}
            for item in value:
                marker = json.dumps(item, ensure_ascii=False, sort_keys=True)
                if marker not in seen:
                    seen.add(marker)
                    existing.append(item)
            merged[key] = existing
    return merged


def aggregate(processed: Dict[str, Dict[str, List[Dict[str, Any]]]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """把所有已处理记录的实体 / 关系汇总去重。"""
    entity_map: "OrderedDict[Tuple[str, str], Dict[str, Any]]" = OrderedDict()
    relation_map: "OrderedDict[Tuple[str, str, str], Dict[str, Any]]" = OrderedDict()

    for item in processed.values():
        for entity in item.get("entities", []):
            name = str(entity.get("name", "")).strip()
            etype = str(entity.get("type", "")).strip()
            if not name or not etype:
                continue
            key = (etype, name)
            if key in entity_map:
                entity_map[key]["data"] = _merge_data(
                    entity_map[key].get("data") or {}, entity.get("data") or {}
                )
            else:
                entity_map[key] = {
                    "name": name,
                    "type": etype,
                    "data": dict(entity.get("data") or {}),
                }

        for relation in item.get("relations", []):
            source = str(relation.get("source", "")).strip()
            target = str(relation.get("target", "")).strip()
            rtype = str(relation.get("type", "")).strip()
            if not source or not target or not rtype:
                continue
            key = (source, target, rtype)
            if key in relation_map:
                relation_map[key]["properties"] = _merge_data(
                    relation_map[key].get("properties") or {},
                    relation.get("properties") or {},
                )
            else:
                relation_map[key] = {
                    "source": source,
                    "target": target,
                    "type": rtype,
                    "properties": dict(relation.get("properties") or {}),
                }

    return list(entity_map.values()), list(relation_map.values())


# ===========================================================================
# 断点与产物 IO
# ===========================================================================
def _atomic_write_json(path: Path, payload: Any) -> None:
    """原子写 JSON；Windows 下文件被短暂占用（杀毒/索引）导致 replace 失败时重试。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    last_err: Optional[Exception] = None
    for attempt in range(4):
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            os.replace(tmp, path)
            return
        except PermissionError as exc:
            last_err = exc
            time.sleep(0.2 * (attempt + 1))
        except Exception:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            raise
    try:
        tmp.unlink(missing_ok=True)
    except OSError:
        pass
    raise last_err if last_err is not None else RuntimeError(f"写入失败：{path}")


def load_input_records(limit: Optional[int] = None) -> List[Dict[str, Any]]:
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"输入文件不存在：{INPUT_FILE}（请先运行 crawler/data_processor.py）")
    payload = json.loads(INPUT_FILE.read_text(encoding="utf-8"))
    records = payload.get("diseases", []) if isinstance(payload, dict) else payload
    records = [r for r in records if isinstance(r, dict)]
    if limit is not None and limit > 0:
        records = records[:limit]
    return records


def load_checkpoint() -> Dict[str, Any]:
    if not CHECKPOINT_FILE.exists():
        return {}
    try:
        return json.loads(CHECKPOINT_FILE.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        logger.warning("读取断点文件失败，将忽略：%s", exc)
        return {}


def save_checkpoint(
    mode: str,
    processed: Dict[str, Dict[str, List[Dict[str, Any]]]],
    failed: List[Dict[str, str]],
) -> None:
    payload = {
        "mode": mode,
        "total_processed": len(processed),
        "processed": processed,
        "failed": failed[-500:],
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    _atomic_write_json(CHECKPOINT_FILE, payload)


def save_outputs(processed: Dict[str, Dict[str, List[Dict[str, Any]]]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    entities, relations = aggregate(processed)
    _atomic_write_json(ENTITIES_FILE, entities)
    _atomic_write_json(RELATIONS_FILE, relations)
    return entities, relations


# ===========================================================================
# 主流程
# ===========================================================================
def _validate_outputs(entities: List[Dict[str, Any]], relations: List[Dict[str, Any]]) -> List[str]:
    errors: List[str] = []
    for entity in entities:
        if entity.get("type") not in ALLOWED_ENTITY_TYPES:
            errors.append(f"非法实体类型：{entity.get('type')}（{entity.get('name')}）")
            break
    for relation in relations:
        if relation.get("type") not in ALLOWED_RELATION_TYPES:
            errors.append(f"非法关系类型：{relation.get('type')}（{relation.get('source')}->{relation.get('target')}）")
            break
    return errors


def _print_stats(
    entities: List[Dict[str, Any]],
    relations: List[Dict[str, Any]],
    processed: Dict[str, Any],
    failed: List[Dict[str, str]],
    elapsed: float,
) -> None:
    entity_counts = Counter(e["type"] for e in entities)
    relation_counts = Counter(r["type"] for r in relations)

    print("\n" + "=" * 64)
    print("批量抽取结果统计")
    print("=" * 64)
    print(f"处理记录数：{len(processed)}")
    print(f"抽取失败数：{len(failed)}")
    print(f"总实体数：{len(entities)}")
    for etype, count in entity_counts.most_common():
        print(f"  - {etype}: {count}")
    print(f"总关系数：{len(relations)}")
    for rtype, count in relation_counts.most_common():
        print(f"  - {rtype}: {count}")
    print(f"耗时：{elapsed:.1f} 秒")
    print(f"实体文件：{ENTITIES_FILE}")
    print(f"关系文件：{RELATIONS_FILE}")
    print(f"断点文件：{CHECKPOINT_FILE}")
    if failed:
        print("失败记录（前 10 条）：")
        for item in failed[:10]:
            print(f"  - {item.get('name')}: {item.get('error', '')[:120]}")
    print("=" * 64)


def run(
    resume: bool = False,
    no_llm: bool = False,
    limit: Optional[int] = None,
) -> int:
    mode = "no-llm" if no_llm else "llm"
    records = load_input_records(limit=limit)
    if not records:
        print("没有可处理的记录")
        return 1

    processed: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    failed: List[Dict[str, str]] = []

    if resume:
        ckpt = load_checkpoint()
        if ckpt:
            if ckpt.get("mode") and ckpt.get("mode") != mode:
                logger.warning(
                    "断点模式（%s）与当前模式（%s）不一致，忽略旧断点并全量重抽",
                    ckpt.get("mode"), mode,
                )
                processed, failed = {}, []
            else:
                processed = ckpt.get("processed") or {}
                failed = list(ckpt.get("failed") or [])
                logger.info(
                    "断点续跑：已加载 %d 条已处理记录（失败 %d 条），跳过已完成项",
                    len(processed), len(failed),
                )
        else:
            logger.info("未找到断点文件，将从零开始抽取")
    else:
        # 不带 --resume：清空断点与旧产物，全量重抽
        for path in (CHECKPOINT_FILE, ENTITIES_FILE, RELATIONS_FILE):
            if path.exists():
                path.unlink()
                logger.info("已清空：%s", path)
        processed, failed = {}, []

    # 待处理记录（--resume 时跳过已成功处理的病名）
    pending = [r for r in records if str(r.get("name", "")).strip() not in processed]
    logger.info("开始批量抽取：mode=%s，总记录 %d 条，待处理 %d 条", mode, len(records), len(pending))

    runner = None
    if not no_llm:
        # 提前初始化抽取器（配置/模型不可用时可尽早暴露）
        runner = LLMExtractionRunner()

    def _extract_with_retry(record: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        if no_llm:
            return extract_by_dict(record)
        last_err: Optional[Exception] = None
        for attempt in range(settings.extraction_max_retries + 1):
            try:
                return runner.extract(record)  # type: ignore[union-attr]
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                if attempt < settings.extraction_max_retries:
                    delay = settings.extraction_retry_delay_seconds * (attempt + 1)
                    logger.warning(
                        "抽取失败（%s，第 %d 次）：%s；%.1fs 后重试",
                        record.get("name"), attempt + 1, exc, delay,
                    )
                    time.sleep(delay)
        raise last_err  # type: ignore[misc]

    start = time.time()
    total = len(pending)
    concurrency = max(1, int(settings.extraction_concurrency))
    if no_llm:
        concurrency = 1  # 离线字典转换无需并发

    processed_since_save = 0
    output_counter = 0

    def _record_success(name: str, entities: List[Dict[str, Any]], relations: List[Dict[str, Any]]) -> None:
        nonlocal processed_since_save, output_counter
        processed[name] = {"entities": entities, "relations": relations}
        # 若该记录之前失败过（断点里的旧失败项），成功后清除旧失败记录
        if failed:
            failed[:] = [item for item in failed if item.get("name") != name]
        processed_since_save += 1
        output_counter += 1
        # 落盘失败只告警、不当作抽取失败（内存结果保留，最终还会再写一次）
        try:
            if processed_since_save >= CHECKPOINT_SAVE_EVERY:
                save_checkpoint(mode, processed, failed)
                processed_since_save = 0
            if output_counter >= OUTPUT_SAVE_EVERY:
                save_outputs(processed)
                output_counter = 0
        except Exception as exc:  # noqa: BLE001
            logger.warning("中间产物落盘失败（不影响抽取结果，稍后重试）：%s", exc)

    def _record_failure(name: str, exc: Exception) -> None:
        nonlocal processed_since_save
        failed.append({"name": name, "error": str(exc)[:500]})
        logger.error("抽取失败：%s（%s）", name, exc)
        processed_since_save += 1
        try:
            if processed_since_save >= CHECKPOINT_SAVE_EVERY:
                save_checkpoint(mode, processed, failed)
                processed_since_save = 0
        except Exception as save_exc:  # noqa: BLE001
            logger.warning("断点落盘失败（不影响主流程）：%s", save_exc)

    with tqdm(total=total, desc=f"抽取[{mode}]", unit="条", dynamic_ncols=True) as pbar:
        if concurrency == 1:
            for record in pending:
                name = str(record.get("name", "")).strip()
                try:
                    entities, relations = _extract_with_retry(record)
                    _record_success(name, entities, relations)
                except Exception as exc:  # noqa: BLE001
                    _record_failure(name, exc)
                pbar.update(1)
                pbar.set_postfix_str(f"成功={len(processed)} 失败={len(failed)}")
        else:
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                future_map = {pool.submit(_extract_with_retry, rec): rec for rec in pending}
                for future in as_completed(future_map):
                    record = future_map[future]
                    name = str(record.get("name", "")).strip()
                    try:
                        entities, relations = future.result()
                        _record_success(name, entities, relations)
                    except Exception as exc:  # noqa: BLE001
                        _record_failure(name, exc)
                    pbar.update(1)
                    pbar.set_postfix_str(f"成功={len(processed)} 失败={len(failed)}")
                    if len(processed) > 0 and len(processed) % 50 == 0:
                        logger.info("抽取进度：成功 %d 条，失败 %d 条", len(processed), len(failed))

    elapsed = time.time() - start
    entities, relations = save_outputs(processed)
    save_checkpoint(mode, processed, failed)

    errors = _validate_outputs(entities, relations)
    if errors:
        for err in errors:
            logger.error("产物校验失败：%s", err)
        print("[FAIL] 产物校验失败：" + "；".join(errors))
        return 1

    _print_stats(entities, relations, processed, failed, elapsed)
    logger.info(
        "批量抽取完成：处理 %d 条，成功 %d 条，失败 %d 条，实体 %d 个，关系 %d 条，耗时 %.1fs",
        len(records), len(processed), len(failed), len(entities), len(relations), elapsed,
    )
    return 0 if processed else 1


def main(argv: Optional[List[str]] = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    parser = argparse.ArgumentParser(description="智慧问诊Agent系统 - 批量实体/关系抽取")
    parser.add_argument(
        "--resume", action="store_true",
        help="断点续跑：跳过 checkpoint 中已成功处理的记录；不带此参数会清空断点全量重抽",
    )
    parser.add_argument(
        "--no-llm", action="store_true",
        help="离线测试模式：使用字典转换代替 LLM 抽取",
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="仅处理前 N 条记录（调试用，默认处理全部）",
    )
    args = parser.parse_args(argv)

    try:
        return run(resume=args.resume, no_llm=args.no_llm, limit=args.limit)
    except KeyboardInterrupt:
        logger.warning("用户中断：已保存当前断点，可使用 --resume 续跑")
        return 130


if __name__ == "__main__":
    sys.exit(main())
