"""数据清洗与处理模块（crawler/data_processor.py）。

读取爬虫原始输出 ``data/raw/diseases.json``，完成：
1. 去重（按标准化病名合并，补全缺失字段、合并列表字段）；
2. 去除空记录与非法记录（无病名 / 无任何有效内容）；
3. 文本清洗（控制字符、零宽字符、多余空白、特殊符号）；
4. 科室名称标准化（别名/亚专业/中医前缀/数据噪声统一到标准科室名）；
5. 列表字段清洗（症状、药物去重、过滤噪声项）；
6. 保存：
   - ``data/processed/diseases.json``（程序使用）
   - ``data/processed/diseases.xlsx``（人工查看）
7. 输出清洗统计（总数、去重数、字段覆盖率等）。

用法::

    python crawler/data_processor.py
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

# 让 ``python crawler/data_processor.py`` 从任意工作目录都能 import 项目包
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.paths import DATA_PROCESSED_DIR, DATA_RAW_DIR  # noqa: E402
from src.common.logger import setup_logger  # noqa: E402

logger = setup_logger("crawler.data_processor", "data_processor.log")

RAW_FILE = DATA_RAW_DIR / "diseases.json"
PROCESSED_JSON = DATA_PROCESSED_DIR / "diseases.json"
PROCESSED_EXCEL = DATA_PROCESSED_DIR / "diseases.xlsx"

# ===== 文本清洗正则 =====
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u2028\u2029\u2060\ufeff]")
_UNICODE_SPACES_RE = re.compile(r"[\u00a0\u1680\u2000-\u200a\u202f\u205f\u3000]")
_HTML_TAG_RE = re.compile(r"<[^>]{1,20}>")
_MULTI_SPACE_RE = re.compile(r"[ \t\r\n]+")
_SPACE_AROUND_CJK_PUNCT_RE = re.compile(r"\s*([，。；：、！？（）《》【】“”‘’])\s*")
# 列表项过滤：纯符号/纯数字/占位词
_INVALID_ITEM_RE = re.compile(r"^[\W_\d]+$")
_NOISE_ITEMS = {
    "", "更多", "更多>", "详情", "详情>", "无", "暂无", "未知", "其他", "其它",
    "症状", "描述", "治疗", "检查", "病因", "常见", "如下", "见上",
}
# 症状列表清洗：好大夫原页面的 <li><strong> 中常混入整句描述，需要剥离前后缀
_SYMPTOM_LEADING_PHRASES = sorted([
    "部分患者还可以出现", "部分患者可以出现", "部分患者可能出现", "部分患者可出现",
    "部分病人可能出现", "部分病人可出现", "部分患者可能", "部分病人可能",
    "少数可能存在", "少数患者可出现", "有些病人可能没有任何症状", "有些病人可能没有",
    "有些病人可能", "有些患者可能", "有些患者还会出现", "有些人还会出现", "有些人可出现",
    "也有一些人伴有", "还有一些人伴有", "有些人伴有", "很多还会出现", "很多患者会出现",
    "本病还会出现", "本病还可能出现", "本病可出现", "急性发作可伴有", "急性发作时可出现",
    "特别是在运动时", "特别是在", "特别是", "随着疾病进展", "进而出现", "还可伴有",
    "可能伴有", "可以伴有", "常伴有", "可伴有", "伴有", "还可能有", "可能有", "还可有",
    "可能会有", "可以出现", "可出现", "可能出现", "均可能会出现", "均可能", "还可出现",
    "表现为", "也可表现为", "也可有", "还可", "以及", "此外", "另外", "同时", "尤其",
    "例如", "比如", "包括", "还有", "或伴", "发作时", "或只表现为", "或只出现",
    "只表现为", "主要为", "多数为", "可出现",
    "但发生率并不高", "如", "还", "或", "即", "但", "而",
], key=len, reverse=True)
_SYMPTOM_TRAILING_RE = re.compile(
    r"(等症状|等表现|等不适|等情况|等疾病|等并发症|等部位|等区域|等情况下|等状态|等"
    r"|的表现|的表现症状|为主|。|；|，|,|;)+$"
)
_SYMPTOM_SENTENCE_WORDS = (
    "患者", "病人", "些人", "容易", "没有任何", "混淆", "主要", "需要", "常见",
    "症状", "表现", "如果", "但是", "因为", "由于", "导致", "使得",
    "可以", "可能", "通常", "往往", "尤其", "包括", "指",
    "随着", "进而", "本病", "无论", "特别是", "有关", "程度", "进展", "情况下",
    "诱发", "并发症", "不干预", "等", "疾病",
)
# 症状中可作为分隔符的连接词（中文症状短语常写成「A或B」「A和B」）
_SYMPTOM_SPLIT_RE = re.compile(r"[或和及/]")

# ===== 科室名称标准化 =====
# 1) 精确别名映射（数据中出现的非标准/口语/噪声名称 → 标准科室名）
DEPARTMENT_ALIAS: Dict[str, str] = {
    # 内科系
    "心内科": "心血管内科",
    "心血管科": "心血管内科",
    "消化科": "消化内科",
    "内分泌": "内分泌科",
    "内分泌代谢科": "内分泌科",
    "神内科": "神经内科",
    "神经科": "神经内科",
    "呼吸科": "呼吸内科",
    "呼吸与危重症医学科": "呼吸内科",
    "肾内科": "肾病内科",
    "肾病科": "肾病内科",
    "血液内科": "血液科",
    "感染科": "感染内科",
    "肝病科": "肝病科",
    "普通内科": "普通内科",
    # 外科系
    "骨外科": "骨科",
    "创伤骨科": "骨科",
    "骨关节科": "骨科",
    "矫形骨科": "骨科",
    "脊柱外科": "骨科",
    "手外科": "骨科",
    "足踝外科": "骨科",
    "骨肿瘤科": "骨科",
    "中医骨科": "骨科",
    "整形外科": "整形科",
    "胃肠外科": "普外科",
    "肛肠外科": "肛肠科",
    # 妇产
    "妇科": "妇产科",
    "产科": "妇产科",
    "妇科肿瘤": "妇产科",
    "妇科内分泌": "妇产科",
    "生殖": "生殖医学科",
    # 儿科相关（小儿/儿童亚专业统一到儿科）
    "儿童保健科": "儿科",
    "新生儿科": "儿科",
    # 五官/皮肤/精神
    "耳鼻喉": "耳鼻咽喉科",
    "耳科": "耳鼻咽喉科",
    "皮肤性病科": "皮肤科",
    "皮肤美容": "皮肤科",
    "心理咨询科": "精神心理科",
    "精神科": "精神心理科",
    "心理科": "精神心理科",
    # 康复
    "康复科": "康复医学科",
    # 数据噪声：把病名误当科室
    "白内障": "眼科",
    "青光眼": "眼科",
}

# 2) 中医前缀科室：去前缀后按基础科室归并
_TCM_BASE_MAP: Dict[str, str] = {
    "中医科": "中医科",
    "针灸科": "中医科",
    "中医按摩科": "中医科",
    "中医心内科": "心血管内科",
    "中医消化科": "消化内科",
    "中医内分泌": "内分泌科",
    "中医神经内科": "神经内科",
    "中医呼吸科": "呼吸内科",
    "中医肾病内科": "肾病内科",
    "中医血液科": "血液科",
    "中医肝病科": "肝病科",
    "中医免疫内科": "免疫科",
    "中医儿科": "儿科",
    "中医妇产科": "妇产科",
    "中医皮肤科": "皮肤科",
    "中医眼科": "眼科",
    "中医男科": "男科",
    "中医精神病科": "精神心理科",
    "中医精神科": "精神心理科",
    "中医肛肠科": "肛肠科",
    "中医肿瘤科": "肿瘤科",
}

def normalize_department(name: str) -> str:
    """把单个科室名称标准化为统一名称。"""
    name = clean_text(name).strip("、,，;；")
    if not name:
        return ""
    # 精确别名
    if name in DEPARTMENT_ALIAS:
        return DEPARTMENT_ALIAS[name]
    # 中医前缀
    if name.startswith("中医") or name.startswith("针灸"):
        if name in _TCM_BASE_MAP:
            return _TCM_BASE_MAP[name]
        stripped = name[2:] if name.startswith("中医") else name
        return DEPARTMENT_ALIAS.get(stripped, stripped or name)
    # 小儿/儿童亚专业 → 儿科
    if name.startswith(("小儿", "儿童", "新生儿")):
        return "儿科"
    return name


def clean_text(text: Any) -> str:
    """文本清洗：去控制字符/零宽字符/HTML 标签，折叠多余空白。

    保留医学文本常见符号（≥ ≤ ~ ± ℃ μ ° % / 等），仅清理明显噪声。
    """
    if text is None:
        return ""
    text = str(text)
    text = _CONTROL_CHARS_RE.sub(" ", text)
    text = _ZERO_WIDTH_RE.sub("", text)
    text = _UNICODE_SPACES_RE.sub(" ", text)
    text = _HTML_TAG_RE.sub(" ", text)
    text = _MULTI_SPACE_RE.sub(" ", text)
    text = _SPACE_AROUND_CJK_PUNCT_RE.sub(r"\1", text)
    return text.strip()


def _strip_symptom_affixes(item: str) -> str:
    """剥离症状项前后误粘的描述性前后缀（如「还可能有上腹痛」→「上腹痛」）。"""
    prev = None
    while item and item != prev:
        prev = item
        item = item.strip(" 、,，;；:：。.!！")
        item = _SYMPTOM_TRAILING_RE.sub("", item).strip()
        for phrase in _SYMPTOM_LEADING_PHRASES:
            if item.startswith(phrase):
                item = item[len(phrase):].strip(" 、,，;；:：")
                break
        # 尾部的「的症状/的表现/等区域」等残留
        item = re.sub(r"(的症状|的表现|的情况|等区域|等部位|等情况下|等疾病)$", "", item).strip()
    return item


def _clean_symptom_items(raw_items: Any) -> List[str]:
    """清洗症状列表：去描述性整句噪声，拆分「A或B」式短语，保留 <=10 字症状词。"""
    if not raw_items:
        return []
    if isinstance(raw_items, str):
        raw_items = re.split(r"[、,，;；\n]", raw_items)

    result: List[str] = []
    seen = set()

    def _add(candidate: str) -> None:
        candidate = _strip_symptom_affixes(clean_text(candidate))
        candidate = _CONTROL_CHARS_RE.sub("", candidate).strip(" 、,，;；:：")
        if not candidate or candidate in _NOISE_ITEMS:
            return
        if _INVALID_ITEM_RE.match(candidate):
            return
        if not (2 <= len(candidate) <= 10):
            return
        if any(ch in candidate for ch in "。；;，,：:（）()“”\"'"):
            return
        if any(word in candidate for word in _SYMPTOM_SENTENCE_WORDS):
            return
        key = candidate.lower()
        if key in seen:
            return
        seen.add(key)
        result.append(candidate)

    for raw in raw_items:
        item = clean_text(raw).strip(" 、,，;；:：")
        if not item:
            continue
        # 先按「或/和/及」拆开（如「打嗝或烧心」→「打嗝」「烧心」）
        parts = [p for p in _SYMPTOM_SPLIT_RE.split(item) if p.strip()]
        if len(parts) > 1:
            for part in parts:
                _add(part)
        else:
            _add(item)
    return result


def clean_list(items: Any, *, max_len: int = 20, max_items: int = 50) -> List[str]:
    """清洗列表字段（药物等）：去空、去重、过滤噪声与非法项。"""
    if not items:
        return []
    if isinstance(items, str):
        items = re.split(r"[、,，;；\n]", items)
    result: List[str] = []
    seen = set()
    for raw in items:
        item = clean_text(raw).strip(" 、,，;；:：")
        item = _CONTROL_CHARS_RE.sub("", item)
        if not item or item in _NOISE_ITEMS:
            continue
        if _INVALID_ITEM_RE.match(item):
            continue
        if len(item) > max_len:
            continue
        key = item.lower()
        if key in seen:
            continue
        seen.add(key)
        result.append(item)
        if len(result) >= max_items:
            break
    return result


class DataProcessor:
    """医疗疾病数据清洗与格式化处理器。"""

    TEXT_FIELDS = [
        "description", "treatment", "causes", "prevention",
        "examinations", "diet", "precautions", "symptoms_text",
    ]
    LIST_FIELDS = ["symptoms", "drugs"]

    def __init__(self) -> None:
        self.raw_data: List[Dict[str, Any]] = []
        self.cleaned_data: List[Dict[str, Any]] = []
        self.stats: Dict[str, Any] = {
            "total_raw": 0,
            "empty_removed": 0,
            "duplicates_removed": 0,
            "cleaned": 0,
            "departments_before": 0,
            "departments_after": 0,
        }

    # ------------------------------------------------------------------
    # 1. 加载
    # ------------------------------------------------------------------
    def load_raw_data(self) -> bool:
        """加载原始爬取数据。"""
        if not RAW_FILE.exists():
            logger.error("原始数据文件不存在：%s", RAW_FILE)
            return False
        try:
            with open(RAW_FILE, "r", encoding="utf-8") as f:
                payload = json.load(f)
        except Exception as exc:  # noqa: BLE001
            logger.error("读取原始数据失败（%s）：%s", RAW_FILE, exc)
            return False

        records = payload.get("diseases", payload) if isinstance(payload, dict) else payload
        if not isinstance(records, list):
            logger.error("原始数据格式异常：diseases 字段不是列表")
            return False

        self.raw_data = [r for r in records if isinstance(r, dict)]
        self.stats["total_raw"] = len(self.raw_data)
        logger.info("读取原始数据 %d 条：%s", len(self.raw_data), RAW_FILE)
        return True

    # ------------------------------------------------------------------
    # 2. 清洗单条记录
    # ------------------------------------------------------------------
    def _clean_record(self, record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        name = clean_text(record.get("name", ""))
        if not name:
            return None

        # 科室标准化（兼容只有 department 字符串、没有 departments 列表的旧数据）
        raw_depts = record.get("departments") or []
        if not raw_depts and record.get("department"):
            raw_depts = re.split(r"[、,，/;；]", str(record.get("department")))

        depts: List[str] = []
        for dept in raw_depts:
            std = normalize_department(str(dept))
            if std and std not in depts:
                depts.append(std)

        cleaned: Dict[str, Any] = {
            "name": name,
            "description": "",
            "symptoms": [],
            "department": "、".join(depts),
            "departments": depts,
            "drugs": [],
            "treatment": "",
            "causes": "",
            "prevention": "",
            "examinations": "",
            "diet": "",
            "precautions": "",
            "symptoms_text": "",
            "source": clean_text(record.get("source", "")),
            "url": clean_text(record.get("url", "")),
            "slug": clean_text(record.get("slug", "")),
            "xywy_id": clean_text(record.get("xywy_id", "")),
            "crawled_at": clean_text(record.get("crawled_at", "")),
        }

        for field in self.TEXT_FIELDS:
            cleaned[field] = clean_text(record.get(field, ""))

        cleaned["symptoms"] = _clean_symptom_items(record.get("symptoms"))[:40]
        cleaned["drugs"] = clean_list(record.get("drugs"), max_len=20)

        # 既无描述又无科室又无治疗 → 无效记录
        if not (cleaned["description"] or cleaned["departments"] or cleaned["treatment"]):
            return None
        return cleaned

    # ------------------------------------------------------------------
    # 3. 去重合并
    # ------------------------------------------------------------------
    @staticmethod
    def _merge_record(base: Dict[str, Any], other: Dict[str, Any]) -> Dict[str, Any]:
        """把重复记录 other 合并进 base：补全空文本、合并列表字段。"""
        for field in DataProcessor.TEXT_FIELDS:
            if not base.get(field) and other.get(field):
                base[field] = other[field]
        for field in ("symptoms", "drugs"):
            merged = list(base.get(field) or [])
            seen = {x.lower() for x in merged}
            for item in other.get(field) or []:
                if item.lower() not in seen:
                    seen.add(item.lower())
                    merged.append(item)
            base[field] = merged
        for dept in other.get("departments") or []:
            if dept not in base["departments"]:
                base["departments"].append(dept)
        base["department"] = "、".join(base["departments"])
        return base

    # ------------------------------------------------------------------
    # 4. 主清洗流程
    # ------------------------------------------------------------------
    def remove_duplicates(self) -> None:
        """清洗全部记录并按病名去重合并。"""
        dept_before: set = set()
        for record in self.raw_data:
            for dept in record.get("departments") or []:
                dept_before.add(str(dept).strip())

        merged: Dict[str, Dict[str, Any]] = {}
        order: List[str] = []
        empty_removed = 0
        dup_count = 0

        for record in self.raw_data:
            cleaned = self._clean_record(record)
            if cleaned is None:
                empty_removed += 1
                continue
            # 去重键：病名去除全部空白后小写
            key = re.sub(r"\s+", "", cleaned["name"]).lower()
            if key in merged:
                dup_count += 1
                merged[key] = self._merge_record(merged[key], cleaned)
            else:
                merged[key] = cleaned
                order.append(key)

        self.cleaned_data = [merged[k] for k in order]
        self.stats["empty_removed"] = empty_removed
        self.stats["duplicates_removed"] = dup_count
        self.stats["cleaned"] = len(self.cleaned_data)
        self.stats["departments_before"] = len(dept_before)
        self.stats["departments_after"] = len(
            {d for r in self.cleaned_data for d in r.get("departments") or []}
        )
        logger.info(
            "清洗完成：原始 %d 条，空/无效 %d 条，重复合并 %d 条，清洗后 %d 条；科室名称 %d → %d",
            self.stats["total_raw"], empty_removed, dup_count,
            len(self.cleaned_data), self.stats["departments_before"], self.stats["departments_after"],
        )

    # ------------------------------------------------------------------
    # 5. 统计
    # ------------------------------------------------------------------
    def generate_statistics(self) -> Dict[str, Any]:
        """生成数据统计（总数、去重数、字段覆盖率等）。"""
        total = len(self.cleaned_data)

        def coverage(field: str) -> Dict[str, Any]:
            hit = sum(1 for r in self.cleaned_data if r.get(field))
            rate = round(hit / total * 100, 1) if total else 0.0
            return {"count": hit, "total": total, "rate": f"{rate:.1f}%"}

        symptom_counter = Counter(
            s for r in self.cleaned_data for s in (r.get("symptoms") or [])
        )
        dept_counter = Counter(
            d for r in self.cleaned_data for d in (r.get("departments") or [])
        )
        source_counter = Counter(r.get("source") or "unknown" for r in self.cleaned_data)

        fields = [
            "description", "symptoms", "department", "drugs",
            "treatment", "causes", "prevention", "examinations", "diet", "precautions",
        ]
        stats = {
            **self.stats,
            "total_after_cleaning": total,
            "by_source": dict(source_counter),
            "unique_symptoms": len(symptom_counter),
            "unique_departments": len(dept_counter),
            "top_symptoms": dict(symptom_counter.most_common(10)),
            "top_departments": dict(dept_counter.most_common(15)),
            "field_coverage": {field: coverage(field) for field in fields},
        }
        return stats

    # ------------------------------------------------------------------
    # 6. 保存
    # ------------------------------------------------------------------
    def save_json(self, stats: Optional[Dict[str, Any]] = None) -> Path:
        """保存为 JSON（程序使用）。"""
        DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        stats = stats or self.generate_statistics()
        payload = {
            "metadata": {
                "total_diseases": len(self.cleaned_data),
                "generated_at": datetime.now().isoformat(timespec="seconds"),
                "stats": stats,
            },
            "diseases": self.cleaned_data,
        }
        with open(PROCESSED_JSON, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        logger.info("已保存 JSON：%s（%d 条）", PROCESSED_JSON, len(self.cleaned_data))
        return PROCESSED_JSON

    def save_excel(self) -> Path:
        """保存为 Excel（人工查看），列表字段转为中文顿号分隔字符串。"""
        DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        columns = [
            ("name", "疾病名称"),
            ("department", "就诊科室"),
            ("symptoms", "症状列表"),
            ("drugs", "相关药物"),
            ("description", "疾病描述"),
            ("treatment", "治疗方案"),
            ("causes", "病因"),
            ("prevention", "预防"),
            ("examinations", "检查"),
            ("diet", "饮食"),
            ("precautions", "注意事项"),
            ("source", "数据来源"),
            ("url", "原始链接"),
            ("crawled_at", "爬取时间"),
        ]
        rows = []
        for r in self.cleaned_data:
            row = {}
            for field, title in columns:
                value = r.get(field, "")
                if isinstance(value, list):
                    value = "、".join(value)
                row[title] = value
            rows.append(row)

        df = pd.DataFrame(rows, columns=[title for _, title in columns])
        with pd.ExcelWriter(PROCESSED_EXCEL, engine="openpyxl") as writer:
            df.to_excel(writer, index=False, sheet_name="Diseases")
            ws = writer.sheets["Diseases"]
            widths = {
                "疾病名称": 18, "就诊科室": 22, "症状列表": 45, "相关药物": 35,
                "疾病描述": 60, "治疗方案": 60, "病因": 40, "预防": 40,
                "检查": 40, "饮食": 30, "注意事项": 40, "数据来源": 14,
                "原始链接": 55, "爬取时间": 20,
            }
            for idx, (_, title) in enumerate(columns, start=1):
                ws.column_dimensions[ws.cell(row=1, column=idx).column_letter].width = widths.get(title, 20)
            ws.freeze_panes = "A2"
        logger.info("已保存 Excel：%s（%d 行）", PROCESSED_EXCEL, len(df))
        return PROCESSED_EXCEL

    # ------------------------------------------------------------------
    # 7. 完整流程
    # ------------------------------------------------------------------
    def process(self) -> bool:
        """运行完整的数据处理流程。"""
        if not self.load_raw_data():
            return False
        self.remove_duplicates()
        stats = self.generate_statistics()
        self.save_json(stats)
        self.save_excel()
        self._print_report(stats)
        return True

    @staticmethod
    def _print_report(stats: Dict[str, Any]) -> None:
        print("\n" + "=" * 60)
        print("数据清洗结果统计")
        print("=" * 60)
        print(f"原始记录数：{stats['total_raw']}")
        print(f"空/无效记录移除：{stats['empty_removed']}")
        print(f"重复记录合并：{stats['duplicates_removed']}")
        print(f"清洗后总数：{stats['total_after_cleaning']}")
        print(f"数据来源：{stats['by_source']}")
        print(f"科室名称标准化：{stats['departments_before']} 种 → {stats['departments_after']} 种")
        print(f"唯一症状数：{stats['unique_symptoms']}")
        print("\n字段覆盖率：")
        for field, cov in stats["field_coverage"].items():
            print(f"  - {field}: {cov['count']}/{cov['total']} ({cov['rate']})")
        print("\n科室分布（Top 15）：")
        for dept, count in stats["top_departments"].items():
            print(f"  - {dept}: {count}")
        print("\n高频症状（Top 10）：")
        for sym, count in stats["top_symptoms"].items():
            print(f"  - {sym}: {count}")
        print(f"\n输出 JSON：{PROCESSED_JSON}")
        print(f"输出 Excel：{PROCESSED_EXCEL}")
        print("=" * 60)


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    processor = DataProcessor()
    ok = processor.process()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
