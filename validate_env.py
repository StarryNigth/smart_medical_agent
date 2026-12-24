"""环境自检脚本。

检查项：
1. Python 版本（3.12）与 conda 环境（smart_medical_agent）
2. requirements.txt 中的必需依赖包
3. .env 文件及必需配置项
4. Neo4j Docker 容器运行状态与 Bolt 连通性
5. BGE-M3 本地模型文件
6. LLM API 可访问性
7. 基础配置模块（config.settings / config.paths）
8. 公共工具模块（logger / llm / utils）

用法：
    python validate_env.py
"""

from __future__ import annotations

import importlib.metadata
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

EXPECTED_PYTHON = (3, 12)
EXPECTED_CONDA_ENV = "smart_medical_agent"

REQUIRED_ENV_KEYS = [
    "MODEL_BASE_URL",
    "MODEL_API_KEY",
    "MODEL_NAME",
    "NEO4J_URI",
    "NEO4J_USER",
    "NEO4J_PASSWORD",
    "EMBEDDING_MODEL_PATH",
]

CheckResult = Tuple[bool, str, str]  # (passed, message, fix_suggestion)


# ---------------------------------------------------------------------------
# 1. Python 版本与 conda 环境
# ---------------------------------------------------------------------------
def check_python_and_conda() -> CheckResult:
    version = sys.version_info
    version_ok = (version.major, version.minor) == EXPECTED_PYTHON
    version_str = f"{version.major}.{version.minor}.{version.micro}"

    conda_env = os.environ.get("CONDA_DEFAULT_ENV") or ""
    if not conda_env:
        # 回退：从 sys.prefix 路径推断（.../envs/<name>）
        prefix = Path(sys.prefix)
        if prefix.parent.name == "envs":
            conda_env = prefix.name
    env_ok = conda_env == EXPECTED_CONDA_ENV

    if version_ok and env_ok:
        return True, f"Python {version_str}，conda 环境: {conda_env}", ""
    problems = []
    if not version_ok:
        problems.append(f"Python 版本为 {version_str}（需要 3.12.x）")
    if not env_ok:
        problems.append(f"conda 环境为 {conda_env or '未检测到'}（需要 {EXPECTED_CONDA_ENV}）")
    fix = f"conda activate {EXPECTED_CONDA_ENV}；如未创建：conda create -n {EXPECTED_CONDA_ENV} python=3.12"
    return False, "；".join(problems), fix


# ---------------------------------------------------------------------------
# 2. 必需 Python 包
# ---------------------------------------------------------------------------
def _parse_requirements(path: Path) -> List[Tuple[str, str | None]]:
    pkgs: List[Tuple[str, str | None]] = []
    if not path.exists():
        return pkgs
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        m = re.match(r"^([A-Za-z0-9_.\-]+)\s*(?:==\s*([^\s;]+))?", line)
        if m:
            pkgs.append((m.group(1), m.group(2)))
    return pkgs


def check_packages() -> CheckResult:
    req_path = PROJECT_ROOT / "requirements.txt"
    pkgs = _parse_requirements(req_path)
    if not pkgs:
        return False, "未找到或无法解析 requirements.txt", "确认项目根目录存在 requirements.txt"

    missing: List[str] = []
    mismatched: List[str] = []
    for name, expected in pkgs:
        try:
            installed = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            missing.append(name)
            continue
        if expected and installed != expected:
            mismatched.append(f"{name} (已装 {installed}，要求 {expected})")

    if not missing and not mismatched:
        return True, f"全部 {len(pkgs)} 个依赖包已安装且版本匹配", ""

    details = []
    if missing:
        details.append("缺失: " + ", ".join(missing))
    if mismatched:
        details.append("版本不符: " + ", ".join(mismatched))
    fix = "pip install -r requirements.txt"
    return False, "；".join(details), fix


# ---------------------------------------------------------------------------
# 3. .env 文件
# ---------------------------------------------------------------------------
def _load_env_file() -> dict:
    env_path = PROJECT_ROOT / ".env"
    if not env_path.exists():
        return {}
    from dotenv import dotenv_values

    return {k: (v or "").strip() for k, v in dotenv_values(env_path).items()}


def check_env_file() -> CheckResult:
    env_path = PROJECT_ROOT / ".env"
    if not env_path.exists():
        return (
            False,
            ".env 文件不存在",
            "复制模板并填写：copy .env.example .env（Windows）或 cp .env.example .env（Linux/macOS）",
        )

    values = _load_env_file()
    missing = [k for k in REQUIRED_ENV_KEYS if not values.get(k)]
    if missing:
        return (
            False,
            f".env 缺少或为空的配置项: {', '.join(missing)}",
            "在 .env 中补齐上述配置项（可参考 .env.example）",
        )
    return True, f".env 存在，必需的 {len(REQUIRED_ENV_KEYS)} 项配置均已填写", ""


# ---------------------------------------------------------------------------
# 4. Neo4j Docker 容器
# ---------------------------------------------------------------------------
def check_neo4j_docker() -> CheckResult:
    if not shutil.which("docker"):
        return False, "未找到 docker 命令", "安装并启动 Docker Desktop，然后执行 docker-compose up -d neo4j"

    try:
        proc = subprocess.run(
            ["docker", "ps", "--format", "{{.Names}}|{{.Status}}"],
            capture_output=True,
            text=True,
            timeout=15,
            encoding="utf-8",
            errors="ignore",
        )
    except Exception as exc:  # noqa: BLE001
        return False, f"执行 docker ps 失败: {exc}", "确认 Docker 已启动：docker info"

    if proc.returncode != 0:
        return (
            False,
            f"docker ps 执行失败: {proc.stderr.strip()[:200]}",
            "启动 Docker Desktop 后重试，或检查 docker 服务状态",
        )

    containers = [line.split("|", 1) for line in proc.stdout.splitlines() if "|" in line]
    neo4j_containers = [c for c in containers if "neo4j" in c[0].lower()]
    running = [c for c in neo4j_containers if c[1].lower().startswith("up")]

    if not running:
        if neo4j_containers:
            state = "; ".join(f"{c[0]}({c[1]})" for c in neo4j_containers)
            return False, f"Neo4j 容器未运行: {state}", "docker-compose up -d neo4j"
        return False, "未发现 Neo4j 容器", "在项目根目录执行 docker-compose up -d neo4j"

    container_desc = f"{running[0][0]}（{running[0][1]}）"

    # 进一步验证 Bolt 连接
    values = _load_env_file()
    uri = values.get("NEO4J_URI", "")
    user = values.get("NEO4J_USER", "")
    password = values.get("NEO4J_PASSWORD", "")
    try:
        from neo4j import GraphDatabase

        driver = GraphDatabase.driver(uri, auth=(user, password))
        try:
            driver.verify_connectivity()
        finally:
            driver.close()
    except Exception as exc:  # noqa: BLE001
        return (
            False,
            f"容器 {container_desc} 正在运行，但 Bolt 连接失败: {exc}",
            "检查 .env 中 NEO4J_URI / NEO4J_USER / NEO4J_PASSWORD 与容器配置是否一致，"
            "可执行 docker logs neo4j 排查",
        )

    return True, f"Neo4j 容器 {container_desc} 正在运行，Bolt 连接正常", ""


# ---------------------------------------------------------------------------
# 5. BGE-M3 模型文件
# ---------------------------------------------------------------------------
def check_bge_m3_model() -> CheckResult:
    values = _load_env_file()
    model_path_raw = values.get("EMBEDDING_MODEL_PATH", "models/bge-m3")
    model_dir = Path(model_path_raw)
    if not model_dir.is_absolute():
        model_dir = PROJECT_ROOT / model_dir

    if not model_dir.exists() or not model_dir.is_dir():
        return (
            False,
            f"模型目录不存在: {model_dir}",
            "下载 BGE-M3 模型到 models/bge-m3（如从 HuggingFace/ModelScope 下载 BAAI/bge-m3）",
        )

    required_files = ["config.json", "tokenizer.json"]
    weight_files = ["pytorch_model.bin", "model.safetensors"]
    missing = [f for f in required_files if not (model_dir / f).is_file()]
    has_weights = any((model_dir / f).is_file() for f in weight_files)
    if missing or not has_weights:
        missing_desc = missing + ([] if has_weights else ["模型权重文件(pytorch_model.bin/model.safetensors)"])
        return (
            False,
            f"模型目录缺少文件: {', '.join(missing_desc)}",
            "重新完整下载 BGE-M3 模型文件到 models/bge-m3",
        )

    weight = next(f for f in weight_files if (model_dir / f).is_file())
    size_mb = (model_dir / weight).stat().st_size / (1024 * 1024)
    return True, f"BGE-M3 模型文件完整: {model_dir}（{weight}, {size_mb:.0f} MB）", ""


# ---------------------------------------------------------------------------
# 6. LLM API 可访问性
# ---------------------------------------------------------------------------
def check_llm_api() -> CheckResult:
    values = _load_env_file()
    base_url = values.get("MODEL_BASE_URL", "").rstrip("/")
    api_key = values.get("MODEL_API_KEY", "")
    model_name = values.get("MODEL_NAME", "")
    if not (base_url and api_key and model_name):
        return (
            False,
            "缺少 LLM 配置（MODEL_BASE_URL / MODEL_API_KEY / MODEL_NAME）",
            "在 .env 中填写 LLM 配置后重试",
        )

    import requests

    headers = {"Authorization": f"Bearer {api_key}"}
    # 优先探测 OpenAI 兼容的 /models 端点
    try:
        resp = requests.get(f"{base_url}/models", headers=headers, timeout=15)
    except requests.RequestException as exc:
        return (
            False,
            f"无法连接 LLM API: {exc}",
            "检查网络/代理以及 .env 中的 MODEL_BASE_URL 是否正确",
        )

    if resp.status_code == 200:
        return True, f"LLM API 可访问（{base_url}，模型 {model_name}，/models 返回 200）", ""

    # /models 不可用时回退为 1 token 的 chat completion 探测
    payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 1,
    }
    try:
        resp2 = requests.post(
            f"{base_url}/chat/completions",
            headers={**headers, "Content-Type": "application/json"},
            json=payload,
            timeout=30,
        )
    except requests.RequestException as exc:
        return (
            False,
            f"无法连接 LLM API: {exc}",
            "检查网络/代理以及 .env 中的 MODEL_BASE_URL 是否正确",
        )

    if resp2.status_code == 200:
        return True, f"LLM API 可访问（{base_url}，模型 {model_name}，chat 探测返回 200）", ""

    return (
        False,
        f"LLM API 返回异常状态: /models={resp.status_code}，/chat/completions={resp2.status_code}",
        "检查 .env 中 MODEL_API_KEY / MODEL_NAME / MODEL_BASE_URL 是否有效，"
        "并确认模型在服务商处可用",
    )


# ---------------------------------------------------------------------------
# 7. 基础配置模块
# ---------------------------------------------------------------------------
def check_config_modules() -> CheckResult:
    try:
        from config.paths import (
            DATA_DIR,
            DATA_INDEXES_DIR,
            DATA_KG_DIR,
            DATA_PROCESSED_DIR,
            DATA_RAW_DIR,
            LOGS_DIR,
            MODELS_DIR,
            PROJECT_ROOT as ROOT,
        )
        from config.settings import settings
    except Exception as exc:  # noqa: BLE001
        return False, f"导入配置模块失败: {exc}", "确认 config/ 目录下 settings.py / paths.py 存在且无语法错误"

    errors = []
    # 校验配置值
    for field_name in [
        "model_base_url",
        "model_api_key",
        "model_name",
        "neo4j_uri",
        "neo4j_user",
        "neo4j_password",
        "embedding_model_path",
        "log_level",
    ]:
        if not getattr(settings, field_name, None):
            errors.append(f"settings.{field_name} 为空")

    # 校验路径常量与目录
    if ROOT != PROJECT_ROOT:
        errors.append(f"PROJECT_ROOT 不一致: {ROOT} != {PROJECT_ROOT}")
    for name, d in [
        ("DATA_DIR", DATA_DIR),
        ("DATA_RAW_DIR", DATA_RAW_DIR),
        ("DATA_PROCESSED_DIR", DATA_PROCESSED_DIR),
        ("DATA_KG_DIR", DATA_KG_DIR),
        ("DATA_INDEXES_DIR", DATA_INDEXES_DIR),
        ("MODELS_DIR", MODELS_DIR),
        ("LOGS_DIR", LOGS_DIR),
    ]:
        if not d.is_dir():
            errors.append(f"目录未自动创建: {name}={d}")

    if errors:
        return False, "配置模块校验失败: " + "；".join(errors), "修复 config/settings.py 或 config/paths.py 后重试"

    return (
        True,
        f"config.settings 加载正常（model={settings.model_name}, log_level={settings.log_level}）；"
        f"config.paths 路径常量与目录均正常",
        "",
    )


# ---------------------------------------------------------------------------
# 8. 公共工具模块
# ---------------------------------------------------------------------------
def check_common_modules() -> CheckResult:
    errors = []
    test_log = None
    try:
        from config.paths import LOGS_DIR
        from src.common.llm import get_llm, reset_llm
        from src.common.logger import setup_logger
        from src.common.utils import clean_text, retry_on_error, timer

        # --- logger ---
        test_log = LOGS_DIR / "validate_env_test.log"
        logger = setup_logger("validate_env_test", test_log.name)
        logger.info("validate_env logger test")
        for h in logger.handlers:
            h.flush()
        if not test_log.exists() or "validate_env logger test" not in test_log.read_text(encoding="utf-8"):
            errors.append("logger 未写入日志文件")
        if len(logger.handlers) != 2:
            errors.append(f"logger 应同时有控制台和文件 2 个 handler，实际 {len(logger.handlers)}")
        for h in list(logger.handlers):
            logger.removeHandler(h)
            h.close()

        # --- llm ---
        reset_llm()
        llm1 = get_llm()
        llm2 = get_llm()
        if llm1 is not llm2:
            errors.append("get_llm() 未实现单例")
        if getattr(llm1, "temperature", None) != 0.7:
            errors.append(f"get_llm() 默认 temperature 应为 0.7，实际 {getattr(llm1, 'temperature', None)}")
        reset_llm()

        # --- utils: clean_text ---
        cleaned = clean_text("  你好   \x00世界@@@  test！！  ")
        if "你好" not in cleaned or "世界" not in cleaned or "@@@" in cleaned or "  " in cleaned:
            errors.append(f"clean_text 结果异常: {cleaned!r}")

        # --- utils: retry_on_error ---
        calls = {"n": 0}

        @retry_on_error(max_retries=2, delay=0.01, backoff=1.0)
        def flaky():
            calls["n"] += 1
            if calls["n"] < 3:
                raise ValueError("boom")
            return "ok"

        if flaky() != "ok" or calls["n"] != 3:
            errors.append(f"retry_on_error 行为异常: calls={calls['n']}")

        # --- utils: timer ---
        @timer
        def add(a, b):
            return a + b

        if add(1, 2) != 3:
            errors.append("timer 装饰器改变了函数返回值")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"导入或执行公共模块失败: {exc}")
    finally:
        if test_log is not None and test_log.exists():
            try:
                test_log.unlink()
            except OSError:
                pass

    if errors:
        return False, "公共工具模块校验失败: " + "；".join(errors), "检查 src/common/ 下的 logger.py / llm.py / utils.py"
    return True, "logger 双输出、llm 单例、utils(clean_text/retry_on_error/timer) 均正常", ""


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
CHECKS: List[Tuple[str, Callable[[], CheckResult]]] = [
    ("Python 版本与 conda 环境", check_python_and_conda),
    ("必需 Python 包", check_packages),
    (".env 配置文件", check_env_file),
    ("Neo4j Docker 容器", check_neo4j_docker),
    ("BGE-M3 模型文件", check_bge_m3_model),
    ("LLM API 可访问性", check_llm_api),
    ("基础配置模块", check_config_modules),
    ("公共工具模块", check_common_modules),
]


def main() -> int:
    # Windows 控制台默认 GBK 无法输出 emoji，统一改用 UTF-8
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    print("=" * 60)
    print("智慧问诊Agent系统 - 环境自检")
    print("=" * 60)

    failed: List[Tuple[str, str, str]] = []
    for idx, (title, func) in enumerate(CHECKS, start=1):
        try:
            passed, message, fix = func()
        except Exception as exc:  # noqa: BLE001
            passed, message, fix = False, f"检查过程异常: {exc}", "查看异常信息并修复对应环境"
        mark = "✅" if passed else "❌"
        print(f"\n{mark} [{idx}/{len(CHECKS)}] {title}")
        print(f"   {message}")
        if not passed and fix:
            print(f"   💡 修复建议: {fix}")
        if not passed:
            failed.append((title, message, fix))

    print("\n" + "=" * 60)
    if not failed:
        print(f"✅ 总结：全部 {len(CHECKS)} 项检查通过，环境已就绪 🎉")
        print("=" * 60)
        return 0

    print(f"❌ 总结：{len(failed)}/{len(CHECKS)} 项检查未通过，环境未就绪")
    for title, _, fix in failed:
        print(f"   - {title}" + (f" → {fix}" if fix else ""))
    print("=" * 60)
    return 1


if __name__ == "__main__":
    sys.exit(main())
