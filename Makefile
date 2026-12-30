PYTHON ?= python
BASE_URL ?= http://127.0.0.1:8000

.PHONY: eval-fast eval-full eval-e2e eval-validate

# PR 快速子集（tags 含 smoke，约 10 条；硬门禁不通过则非 0 退出）
eval-fast:
	$(PYTHON) evals/runner.py --smoke

# 全量种子金标集（离线 graph.run）
eval-full:
	$(PYTHON) evals/runner.py

# 经已启动的 API 做端到端（先启动 API；需要登录时设 EVAL_API_TOKEN 或 E2E_USERNAME/E2E_PASSWORD）
eval-e2e:
	$(PYTHON) evals/runner.py --base-url $(BASE_URL) \
		$(if $(EVAL_API_TOKEN),--api-token $(EVAL_API_TOKEN),) \
		$(if $(E2E_USERNAME),--username $(E2E_USERNAME) --password $(E2E_PASSWORD),)

# 仅校验 evals/dataset.jsonl schema（零 LLM、可进任何 CI）
eval-validate:
	$(PYTHON) evals/runner.py --validate-only
