"""向量检索模块自动测试脚本（``src/vector_store/search.py``）。

测试内容：
1. 文件存在性：检索模块 / 索引 / 实体映射 / 嵌入模型 / 契约与阈值配置；
2. 加载与契约：VectorRetriever.load() 的维度 / 数量 / 索引类型 / 图谱连通 / 阈值；
3. 接口契约：search() 返回字段、相似度阈值过滤（<0.80 丢弃）、相似度换算、
   混合检索合并去重（按 name+type）、来源标记、图谱事实、单例；
4. 功能测试用例：高血压的症状、头痛该挂什么科、头孢治疗什么、阿莫西林、
   阈值过滤与无关查询。

用法::

    python scripts/test_vector_store.py

退出码：0 = 全部通过；1 = 存在失败项。
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import settings  # noqa: E402
from src.knowledge_graph.schema import NodeType, RelationType  # noqa: E402
from src.vector_store.search import (  # noqa: E402
    VectorRetriever,
    get_shared_retriever,
)

SEARCH_FILE = PROJECT_ROOT / "src" / "vector_store" / "search.py"
INIT_FILE = PROJECT_ROOT / "src" / "vector_store" / "__init__.py"
INDEX_FILE = PROJECT_ROOT / "data" / "indexes" / "faiss.index"
ENTITIES_FILE = PROJECT_ROOT / "data" / "indexes" / "entities.json"
MODEL_CONFIG = PROJECT_ROOT / "models" / "bge-m3" / "config.json"
SETTINGS_FILE = PROJECT_ROOT / "config" / "settings.py"

# 测试结果收集：(名称, 是否通过, 明细行)
Results = List[Tuple[str, bool, List[str]]]


def _resolve_model_dir() -> Path:
    model_dir = Path(settings.embedding_model_path)
    if not model_dir.is_absolute():
        model_dir = PROJECT_ROOT / model_dir
    return model_dir


class TestRunner:
    def __init__(self) -> None:
        self.results: Results = []

    def check(self, name: str, passed: bool, details: List[str] | None = None) -> bool:
        self.results.append((name, bool(passed), details or []))
        return bool(passed)

    def report(self) -> int:
        print("\n" + "=" * 70)
        print("VectorRetriever 自动测试报告")
        print("=" * 70)
        for idx, (name, passed, details) in enumerate(self.results, start=1):
            mark = "PASS" if passed else "FAIL"
            print(f"\n[{mark}] {idx}. {name}")
            for line in details:
                print(f"    {line}")
        failed = [r for r in self.results if not r[1]]
        print("\n" + "=" * 70)
        if failed:
            print(f"测试结果：FAIL（{len(failed)}/{len(self.results)} 项失败："
                  f"{'、'.join(r[0] for r in failed)}）")
        else:
            print(f"测试结果：PASS（{len(self.results)}/{len(self.results)} 项全部通过）")
        print("=" * 70)
        return 0 if not failed else 1


# ---------------------------------------------------------------------------
# 1. 文件存在性检查
# ---------------------------------------------------------------------------
def check_files(runner: TestRunner) -> None:
    files = [
        ("检索模块", SEARCH_FILE),
        ("包初始化文件", INIT_FILE),
        ("FAISS 索引", INDEX_FILE),
        ("索引实体映射", ENTITIES_FILE),
        ("BGE-M3 模型配置", MODEL_CONFIG),
        ("阈值配置（settings.py）", SETTINGS_FILE),
    ]
    details: List[str] = []
    all_ok = True
    for title, path in files:
        ok = path.exists()
        all_ok = all_ok and ok
        details.append(f"{'✓' if ok else '✗'} {title}：{path}")
    model_dir = _resolve_model_dir()
    if not model_dir.is_dir():
        all_ok = False
        details.append(f"✗ 嵌入模型目录不存在：{model_dir}")
    else:
        details.append(f"✓ 嵌入模型目录：{model_dir}")
    runner.check("文件存在性检查", all_ok, details)


# ---------------------------------------------------------------------------
# 2. 加载与 R4 契约
# ---------------------------------------------------------------------------
def check_load(runner: TestRunner, retriever: VectorRetriever) -> None:
    info = retriever.load()
    details = [
        f"索引类型：{info['index_type']}",
        f"向量维度：{info['dimension']}（契约 1024）",
        f"向量数量：{info['ntotal']}，实体映射：{info['entities']}",
        f"相似度阈值：{info['similarity_threshold']}（要求 0.80）",
        f"Neo4j 图谱连通：{info['graph_connected']}",
    ]
    passed = (
        info["index_type"] == "IndexIVFFlat"
        and info["dimension"] == 1024
        and info["ntotal"] > 0
        and info["ntotal"] == info["entities"]
        and abs(info["similarity_threshold"] - 0.80) < 1e-9
        and info["graph_connected"] is True
    )
    runner.check("加载与索引契约", passed, details)


# ---------------------------------------------------------------------------
# 3. 接口契约
# ---------------------------------------------------------------------------
def check_interface(runner: TestRunner, retriever: VectorRetriever) -> None:
    # 3.1 相似度换算（R4）
    ip_sim = retriever._distance_to_similarity(0.9123)
    l2_sim = retriever._distance_to_similarity(0.4, metric_type=1)  # 1 = METRIC_L2
    passed = abs(ip_sim - 0.9123) < 1e-9 and abs(l2_sim - (1 - 0.4 / 2)) < 1e-9
    runner.check(
        "相似度换算 _distance_to_similarity（内积→原值；L2→1-d/2）",
        passed,
        [f"内积 d=0.9123 → {ip_sim:.4f}", f"L2 d=0.4 → {l2_sim:.4f}（期望 0.8000）"],
    )

    # 3.2 单例
    shared_a = get_shared_retriever()
    shared_b = get_shared_retriever()
    runner.check(
        "get_shared_retriever() 进程级单例",
        isinstance(shared_a, VectorRetriever) and shared_a is shared_b,
        [f"同一实例：{shared_a is shared_b}"],
    )

    # 3.3 search() 返回字段（名称 / 类型 / 相似分数）与阈值过滤
    vector_hits = retriever.search("阿莫西林")
    keys_ok = all({"name", "type", "score"}.issubset(item.keys()) for item in vector_hits)
    threshold_ok = all(
        isinstance(item["score"], float) and item["score"] >= 0.80
        for item in vector_hits
    )
    details = [
        f"查询“阿莫西林”向量命中 {len(vector_hits)} 条",
        "返回字段含 name/type/score：" + str(keys_ok),
        "所有结果 score ≥ 0.80：" + str(threshold_ok),
    ]
    for item in vector_hits[:3]:
        details.append(f"  {item['name']}（{item['type']}）score={item['score']}")
    runner.check(
        "search() 返回实体名称/类型/相似分数并过滤 <0.80",
        bool(vector_hits) and keys_ok and threshold_ok,
        details,
    )

    # 3.4 阈值过滤：低于 0.80 的候选必须被过滤（“头孢治疗什么”最高分 0.7994）
    filtered = retriever.search("头孢治疗什么")
    unfiltered = retriever.search("头孢治疗什么", similarity_threshold=0.0)
    top_score = unfiltered[0]["score"] if unfiltered else None
    passed = (
        len(filtered) == 0
        and top_score is not None
        and top_score < 0.80
    )
    runner.check(
        "相似度阈值过滤（<0.80 的候选被丢弃）",
        passed,
        [
            f"“头孢治疗什么”未过滤最高分：{top_score}（< 0.80）",
            f"默认阈值 0.80 下返回条数：{len(filtered)}（期望 0）",
        ],
    )

    # 3.5 混合检索合并去重 + 来源标记
    retrieve = retriever.retrieve("阿莫西林")
    entities = retrieve["entities"]
    keys = [(e["name"], e["type"]) for e in entities]
    dedup_ok = len(keys) == len(set(keys))
    shape_ok = all(
        {"name", "type", "score", "sources"}.issubset(e.keys())
        and isinstance(e["sources"], list)
        and len(e["sources"]) >= 1
        and set(e["sources"]).issubset({"vector", "graph"})
        for e in entities
    )
    score_ok = all(
        (e["score"] is not None and e["score"] >= 0.80) if "vector" in e["sources"]
        else e["score"] is None
        for e in entities
    )
    amox = [e for e in entities if e["name"] == "阿莫西林" and e["type"] == NodeType.MEDICATION.value]
    merged_ok = (
        len(amox) == 1
        and set(amox[0]["sources"]) == {"vector", "graph"}
        and amox[0]["score"] is not None
        and amox[0]["score"] >= 0.80
    )
    details = [
        f"混合检索实体数：{len(entities)}（向量 {retrieve['vector_count']} 条，"
        f"图谱事实 {retrieve['graph_fact_count']} 条）",
        f"(name, type) 去重：{dedup_ok}（{len(keys)} 条 / 唯一 {len(set(keys))} 条）",
        f"条目字段与来源标记合法：{shape_ok}",
        f"向量来源 score ≥ 0.80，图谱来源 score=None：{score_ok}",
        f"阿莫西林同时命中向量+图谱并合并为 1 条：{merged_ok}",
    ]
    if amox:
        details.append(f"  阿莫西林 → score={amox[0]['score']}，sources={amox[0]['sources']}")
    runner.check("混合检索合并去重与来源标记", dedup_ok and shape_ok and score_ok and merged_ok, details)


# ---------------------------------------------------------------------------
# 4. 功能测试用例
# ---------------------------------------------------------------------------
def _fact_values(facts: List[Dict[str, str]]) -> List[str]:
    return [
        f"{f['source']} -[{f['relation']}]-> {f['target']}"
        for f in facts
    ]


def check_case_hypertension(runner: TestRunner, retriever: VectorRetriever) -> None:
    query = "高血压的症状"
    out = retriever.retrieve(query)
    facts = out["facts"]
    names = [e["name"] for e in out["entities"]]
    symptom_facts = [
        f for f in facts
        if f["source"] == "高血压"
        and f["relation"] == RelationType.HAS_SYMPTOM.value
        and f["target_type"] == NodeType.SYMPTOM.value
    ]
    symptoms = [f["target"] for f in symptom_facts]
    expected_symptoms = {"头痛", "眩晕", "头胀", "血压升高", "乏力", "心悸"}
    hit = sorted(expected_symptoms & set(symptoms))
    passed = (
        "高血压" in names
        and len(symptom_facts) >= 5
        and len(hit) >= 1
    )
    runner.check(
        "用例1：高血压的症状",
        passed,
        [
            f"实体链接：{[(x['name'], x['type']) for x in out['linked_entities']]}",
            f"向量命中（≥0.80）：{out['vector_count']} 条；图谱事实：{out['graph_fact_count']} 条",
            f"高血压的症状事实 {len(symptom_facts)} 条，命中典型症状：{hit}",
            "示例：" + "；".join(symptoms[:10]),
        ],
    )


def check_case_headache_department(runner: TestRunner, retriever: VectorRetriever) -> None:
    query = "头痛该挂什么科"
    out = retriever.retrieve(query)
    facts = out["facts"]
    entities = out["entities"]
    dept_facts = [
        f for f in facts
        if f["relation"] == RelationType.BELONGS_TO_DEPARTMENT.value
        and f["target_type"] == NodeType.DEPARTMENT.value
    ]
    departments = sorted({f["target"] for f in dept_facts})
    dept_entities = sorted({
        e["name"] for e in entities if e["type"] == NodeType.DEPARTMENT.value
    })
    passed = (
        "神经内科" in departments
        and "神经内科" in dept_entities
        and any(f["source"] == "头痛" for f in dept_facts)
    )
    runner.check(
        "用例2：头痛该挂什么科",
        passed,
        [
            f"实体链接：{[(x['name'], x['type']) for x in out['linked_entities']]}",
            f"图谱事实：{out['graph_fact_count']} 条；科室事实：{departments}",
            f"科室实体：{dept_entities}",
            "命中神经内科：" + str("神经内科" in departments),
        ],
    )


def check_case_cefalosporin(runner: TestRunner, retriever: VectorRetriever) -> None:
    query = "头孢治疗什么"
    out = retriever.retrieve(query)
    facts = out["facts"]
    entities = out["entities"]
    has_entity = any(
        e["name"] == "头孢" and e["type"] == NodeType.MEDICATION.value
        for e in entities
    )
    treated_facts = [
        f for f in facts
        if f["relation"] == RelationType.TREATED_BY_MEDICATION.value
        and (f["source"] == "头孢" or f["target"] == "头孢")
    ]
    diseases = sorted({
        f["source"] if f["target"] == "头孢" else f["target"] for f in treated_facts
    })
    passed = has_entity and len(treated_facts) >= 1
    runner.check(
        "用例3：头孢治疗什么",
        passed,
        [
            f"实体链接：{[(x['name'], x['type']) for x in out['linked_entities']]}",
            f"头孢（Medication）在结果中：{has_entity}",
            f"治疗关系事实 {len(treated_facts)} 条，相关疾病：{diseases}",
            "事实：" + ("；".join(_fact_values(treated_facts)) or "无"),
        ],
    )


def check_case_amoxicillin(runner: TestRunner, retriever: VectorRetriever) -> None:
    query = "阿莫西林"
    vector_hits = retriever.search(query)
    out = retriever.retrieve(query)
    facts = out["facts"]
    top = vector_hits[0] if vector_hits else None
    treated = [
        f for f in facts
        if f["relation"] == RelationType.TREATED_BY_MEDICATION.value
        and f["target"] == "阿莫西林"
    ]
    diseases = sorted({f["source"] for f in treated})
    passed = (
        top is not None
        and top["name"] == "阿莫西林"
        and top["score"] >= 0.80
        and len(treated) >= 1
    )
    runner.check(
        "用例4：阿莫西林（向量命中 + 图谱事实）",
        passed,
        [
            f"向量 Top1：{top['name']}（{top['type']}）score={top['score']}" if top else "向量无命中",
            f"图谱事实：{out['graph_fact_count']} 条；治疗疾病：{diseases}",
        ],
    )


def check_case_irrelevant(runner: TestRunner, retriever: VectorRetriever) -> None:
    query = "今天天气怎么样"
    vector_hits = retriever.search(query)
    out = retriever.retrieve(query)
    passed = len(vector_hits) == 0 and len(out["entities"]) == 0 and len(out["facts"]) == 0
    runner.check(
        "用例5：无关查询（无命中不返回低分噪声）",
        passed,
        [
            f"向量命中：{len(vector_hits)} 条（阈值 0.80 过滤）",
            f"实体链接：{len(out['linked_entities'])} 个；图谱事实：{out['graph_fact_count']} 条",
        ],
    )


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    runner = TestRunner()
    check_files(runner)

    if not (SEARCH_FILE.exists() and INDEX_FILE.exists() and ENTITIES_FILE.exists()):
        runner.check("运行测试（缺少必要文件）", False, ["请先运行 python scripts/build_index.py"])
        return runner.report()

    retriever = get_shared_retriever()
    try:
        check_load(runner, retriever)
        if not runner.results[-1][1]:
            # 索引/图谱不可用时仍继续接口与功能测试，失败会在报告中体现
            pass
        check_interface(runner, retriever)
        check_case_hypertension(runner, retriever)
        check_case_headache_department(runner, retriever)
        check_case_cefalosporin(runner, retriever)
        check_case_amoxicillin(runner, retriever)
        check_case_irrelevant(runner, retriever)
    finally:
        retriever.close()
    return runner.report()


if __name__ == "__main__":
    raise SystemExit(main())
