# 医疗网站爬虫（crawler）

离线数据采集模块，为主源 **好大夫在线（haodf.com）** 与补充源 **寻医问药网（jib.xywy.com）** 抓取疾病知识，输出 `data/raw/diseases.json`。

## 用法

```bash
# 默认：爬取预定义的 500 种常见疾病（支持断点续爬）
python crawler/medical_crawler.py

# 调整目标累计数量
python crawler/medical_crawler.py --max 100

# 清空已有数据与断点重新爬取
python crawler/medical_crawler.py --reset

# 不使用寻医问药网作为补充源
python crawler/medical_crawler.py --no-backup
```

## 设计要点

- **预定义种子**：`PREDEFINED_DISEASES` 内置 500 种常见疾病（好大夫词条 slug + 病名），按科室分组：
  心血管内科 85、消化内科 70、内分泌科 60、神经内科 80、骨外科 53、妇产科学 41、儿科学 80、
  呼吸与危重症医学科 27、皮肤性病科 2、眼科学 2。不依赖网站列表页即可首次拿到足量数据。
- **robots.txt 合规**：每个请求前经 `RobotsChecker` 在线解析 robots.txt（支持 `*` 通配符与 `$` 锚点的最长匹配判定）；
  被禁止的路径直接跳过并记录 `[BLOCKED]` 日志。4xx 视作无限制，5xx/网络失败保守视为禁止。
- **礼貌抓取**：随机 User-Agent 池 + 每次请求 3~5 秒随机延迟 + 单线程 + 失败指数退避重试（最多 3 次）。
- **断点续爬**：每成功一种疾病即原子写入 `data/raw/diseases.json` 与 `data/raw/.crawl_checkpoint.json`；
  中断后重新运行会自动跳过已完成项。
- **字段**：`name`、`description`、`symptoms`、`symptoms_text`、`department`、`departments`、`drugs`、
  `treatment`、`causes`、`prevention`、`examinations`、`diet`、`precautions`、`source`、`url`、`slug`、`xywy_id`、`crawled_at`。
- **日志**：`logs/crawler.log`（控制台 + 文件双输出）。

## 输出

`data/raw/diseases.json`：

```json
{
  "metadata": {"total_diseases": 500, "sources": {"haodf.com": 500}, "updated_at": "..."},
  "diseases": [
    {
      "name": "高血压",
      "description": "...",
      "symptoms": ["血压升高", "头痛", "..."],
      "department": "心血管内科",
      "departments": ["心血管内科"],
      "drugs": ["ACEI", "ARB", "..."],
      "treatment": "...",
      "causes": "...",
      "prevention": "...",
      "examinations": "...",
      "diet": "...",
      "precautions": "...",
      "source": "haodf.com",
      "url": "https://www.haodf.com/citiao/jibing-gaoxueya/jieshao.html",
      "slug": "gaoxueya",
      "xywy_id": "",
      "crawled_at": "2026-12-25T13:16:58"
    }
  ]
}
```

## 后续

```bash
python crawler/data_processor.py   # 清洗去重 → data/processed/diseases.json + .xlsx
```

> 说明：本爬虫仅用于课程/学习研究，所有数据以原始站点为准；请勿高频请求或公开分发抓取内容。
