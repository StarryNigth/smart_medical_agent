"""医疗网站爬虫（数据采集模块）。

职责：从医疗网站采集原始疾病数据，输出到 ``data/raw/diseases.json``，
供 ``crawler/data_processor.py`` 清洗与后续 LLM 实体/关系抽取使用。

设计要点（对齐 TDD.md §2.2.1 / 模块 2）：
- 主源：好大夫在线（haodf.com）知识词条，字段结构化程度高；
  补充源：寻医问药网（jib.xywy.com），好大夫失败时兜底。
- 预定义 500 种常见疾病种子（按科室分组覆盖心血管/消化/内分泌/神经/骨科/妇产/儿科等），
  首次运行不依赖网站列表页即可拿到足量数据。
- 合规：每个请求前用 ``RobotsChecker`` 在线解析 robots.txt，禁止访问的路径直接跳过。
- 礼貌：随机 User-Agent + 每次请求 3~5 秒随机延迟 + 单线程顺序请求 + 指数退避重试。
- 断点续爬：已完成的种子记录在 ``data/raw/.crawl_checkpoint.json``，
  每爬完一种疾病即时落盘，中途中断后重新运行会跳过已完成项。

用法::

    python crawler/medical_crawler.py                 # 默认爬取 500 种疾病（支持断点续爬）
    python crawler/medical_crawler.py --max 100       # 最多累计 N 种疾病
    python crawler/medical_crawler.py --reset         # 清空已有数据与检查点后重爬
    python crawler/medical_crawler.py --no-backup     # 不使用寻医问药网兜底
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

# 让 ``python crawler/medical_crawler.py`` 从任意工作目录都能 import 项目包
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.paths import DATA_RAW_DIR  # noqa: E402
from src.common.logger import setup_logger  # noqa: E402

logger = setup_logger("crawler", "crawler.log")

# ===== 可调参数 =====
USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
]

REQUEST_TIMEOUT = 20          # 单次请求超时（秒）
DELAY_MIN = 3.0               # 请求间隔下限（秒）
DELAY_MAX = 5.0               # 请求间隔上限（秒）
MAX_RETRIES = 3               # 失败重试次数（不含首次）
DEFAULT_MAX_DISEASES = 500    # 默认目标疾病数量

OUTPUT_FILE = DATA_RAW_DIR / "diseases.json"
CHECKPOINT_FILE = DATA_RAW_DIR / ".crawl_checkpoint.json"

HAODF_BASE = "https://www.haodf.com"
HAODF_INTRO_TEMPLATE = HAODF_BASE + "/citiao/jibing-{slug}/jieshao.html"
HAODF_MAIN_TEMPLATE = HAODF_BASE + "/citiao/jibing-{slug}.html"
XYWY_BASE = "https://jib.xywy.com"
XYWY_DETAIL_TEMPLATE = XYWY_BASE + "/il_sii_{disease_id}.htm"

# 药品名启发式匹配（仅从治疗段落中捞出提及的药品名/药物类别，供后续抽取模块参考）
DRUG_NAME_RE = re.compile(
    r"[\u4e00-\u9fff]{1,10}(?:肠溶|缓释|控释|分散|泡腾)?"
    r"(?:片|胶囊|颗粒|口服液|注射液|喷雾剂|滴眼液|滴鼻液|软膏|乳膏|凝胶|栓|糖浆|丸|散)"
)
DRUG_GENERIC_RE = re.compile(
    r"([\u4e00-\u9fff]{1,5})(地平|普利|沙坦|洛尔|他汀|西林|霉素|头孢|格列|双胍|列酮|列净|单抗|替尼)"
)
DRUG_CATEGORY_TERMS = [
    "ACEI", "ARB", "CCB", "利尿剂", "β受体阻滞剂", "钙通道阻滞剂",
    "血管紧张素转换酶抑制剂", "血管紧张素受体拮抗剂", "他汀类", "硝酸酯类",
    "抗血小板药", "抗凝药", "抗生素", "降糖药", "胰岛素", "糖皮质激素",
    "抗组胺药", "非甾体抗炎药", "质子泵抑制剂", "降压药",
]
# 用于清洗药名前后误粘的动词/连词，避免捞出「可与他汀」「可以在应用他汀」这类噪声
_DRUG_STOP_PREFIXES = [
    "可以在应用", "可以应用", "可以使用", "可以服用", "可以选用", "可应用", "可使用",
    "可以", "应用", "使用", "服用", "口服", "选用", "选择", "采用", "进行", "给予", "联合",
    "包括", "以及", "或者", "如果", "可能", "需要", "应该", "首选", "常用", "推荐",
    "这类", "此类", "上述", "以下", "以上", "各种", "一种", "治疗", "预防",
    "停用", "禁用", "慎用", "改用", "加用", "换用", "合用", "单用", "连用",
    "无论", "还是", "均应", "适当",
    "如", "等", "的", "与", "和", "或", "及", "在", "对", "宜", "均", "也", "都",
]
_DRUG_NOISE_WORDS = [
    "血栓", "症状", "治疗", "药物", "方法", "情况", "问题", "疾病", "患者", "医院",
    "医生", "手术", "检查", "效果", "作用", "功能", "时间", "程度", "部位",
]

# 好大夫「介绍」页各栏目（h2.l-c-title）到标准字段的映射
HAODF_SECTION_FIELDS = {
    "介绍": "description",
    "发病原因": "causes",
    "病因": "causes",
    "症状表现": "symptoms_text",
    "如何预防": "prevention",
    "预防": "prevention",
    "检查": "examinations",
    "治疗方式": "treatment",
    "治疗": "treatment",
    "营养与饮食": "diet",
    "注意事项": "precautions",
}

# ===========================================================================
# 预定义 500 种常见疾病种子（按科室分组）
# 说明：好大夫词条 ID 即 URL 中 ``jibing-{slug}`` 的 slug；
#       病名顺序来自好大夫各科室「常见疾病」列表，覆盖主要临床科室。
# ===========================================================================
PREDEFINED_DISEASES: Dict[str, List[Tuple[str, str]]] = {
    "心血管内科": [
        ("guanxinbing", "冠心病"),
        ("gaoxueya", "高血压"),
        ("xinlvbuqi", "心律失常"),
        ("fangchan", "房颤"),
        ("xinshuai", "心衰"),
        ("zhenfaxingshishangxingxindongguosu", "阵发性室上性心动过速"),
        ("xinjiyan", "心肌炎"),
        ("xinjibing", "心肌病"),
        ("gaozhixuezheng", "高脂血症"),
        ("fengshixingxinzangbing", "风湿性心脏病"),
        ("xinzangbanmoxingjibing", "心脏瓣膜性疾病"),
        ("fangque", "房间隔缺损"),
        ("feishuansai", "肺栓塞"),
        ("shique", "室间隔缺损"),
        ("xinjigengsi", "心肌梗死"),
        ("sangaozheng", "三高症"),
        ("feixinbing", "肺心病"),
        ("xinjiaotong", "心绞痛"),
        ("xiaoerxinlvshichang", "小儿心律失常"),
        ("xinjiquexue", "心肌缺血"),
        ("xinjizhimihuabuquan", "心肌致密化不全"),
        ("erjianbantuochuizonghezheng", "二尖瓣脱垂综合症"),
        ("kuozhangxingxinjibing", "扩张型心肌病"),
        ("shixingxindongguosu", "室性心动过速"),
        ("yujizonghezheng", "预激综合征"),
        ("feihouxingxinjibing", "肥厚型心肌病"),
        ("dongmaizhouyangyinghua", "动脉粥样硬化"),
        ("feidongmaigaoya", "肺动脉高压"),
        ("xinzangshenjingguannengzheng", "心脏神经官能症"),
        ("xinbaojiye", "心包积液"),
        ("gaoxueyaxingxinzangbing", "高血压性心脏病"),
        ("shixingzaobo", "室性早搏"),
        ("dixueya", "低血压"),
        ("xinneimoyan", "心内膜炎"),
        ("xinbaoyan", "心包炎"),
        ("xinfangpudong", "心房扑动"),
        ("guanzhuangdongjingmailou", "冠状动静脉瘘"),
        ("fangxingzaobo", "房性早搏"),
        ("jixingxinjigengsi", "急性心肌梗死"),
        ("xinjiqiao", "心肌桥"),
        ("luanyuankongweibi", "卵圆孔未闭"),
        ("jifaxinggaoxueya", "继发性高血压"),
        ("fangshichuandaozuzhi", "房室传导阻滞"),
        ("douxingxinlvbuqi", "窦性心律不齐"),
        ("fangxingxindongguosu", "房性心动过速"),
        ("bingtaidoufangjiezonghezheng", "病态窦房结综合征"),
        ("feihougengzuxinjibing", "肥厚型梗阻性心肌病"),
        ("douxingxindongguohuan", "窦性心动过缓"),
        ("chenjiuxingxinjigengsi", "陈旧性心肌梗死"),
        ("erjianbanguanbibuquan", "二尖瓣关闭不全"),
        ("sanjianbanguanbibuquan", "三尖瓣关闭不全"),
        ("douxingxindongguosu", "窦性心动过速"),
        ("zhudongmaiyinghua", "主动脉硬化"),
        ("bingduxingxinjiyan", "病毒性心肌炎"),
        ("zhudongmaibanguanbibuquan", "主动脉瓣关闭不全"),
        ("manxingxinshuai", "慢性心衰"),
        ("aisenmangezonghezheng", "艾森曼格综合征"),
        ("feidongmaibanxiazhai", "肺动脉瓣狭窄"),
        ("feidongmaibanguanbibuquan", "肺动脉瓣关闭不全"),
        ("feidongmaibanbisuobuquan", "肺动脉瓣闭锁不全"),
        ("fangshijiaojiequxingyibo", "房室交界区性逸搏"),
        ("fanshexingyunjue", "反射性晕厥"),
        ("erjianbanxiazhai", "二尖瓣狭窄"),
        ("erjianbanhuangaihua", "二尖瓣环钙化"),
        ("duobanmobing", "多瓣膜病"),
        ("douxingtingbo", "窦性停搏"),
        ("doufangchuandaozuzhi", "窦房传导阻滞"),
        ("gaoxueyaxingpiantouteng", "高血压性偏头痛"),
        ("gaoxueyanaobing", "高血压脑病"),
        ("gaoganyousanzhixuezheng", "高甘油三酯血症"),
        ("gaodanguchunxuezheng", "高胆固醇血症"),
        ("jifaxingfeidongmaigaoya", "继发性肺动脉高压"),
        ("jifakongxingfangjiangequesun", "继发孔型房间隔缺损"),
        ("jixingxinlishuaijie", "急性心力衰竭"),
        ("jixingxinbaoyan", "急性心包炎"),
        ("jixingganranxingxinneimoyan", "急性感染性心内膜炎"),
        ("jiehexingxinbaoyan", "结核性心包炎"),
        ("keshanbing", "克山病"),
        ("renshenhebingxinzangbing", "妊娠合并心脏病"),
        ("shenxueguanxinggaoxueya", "肾血管性高血压"),
        ("shenjingyuanxingtiweixingdixueya", "神经源性体位性低血压"),
        ("sanjianbanxiazhai", "三尖瓣狭窄"),
        ("rutoujigongnengbuquan", "乳头肌功能不全"),
        ("rumixue", "乳糜血"),
        ("suozhaixingxinbaoyan", "缩窄性心包炎"),
    ],
    "消化内科": [
        ("weiyan", "胃炎"),
        ("weikuiyang", "胃溃疡"),
        ("fanliuxingshiguanyan", "反流性食管炎"),
        ("changyan", "肠炎"),
        ("yixianyan", "胰腺炎"),
        ("kuiyangxingjiechangyan", "溃疡性结肠炎"),
        ("ganyinghua", "肝硬化"),
        ("xiaohuabuliang", "消化不良"),
        ("jiechangyan", "结肠炎"),
        ("changyijizonghezheng", "肠易激综合征"),
        ("danguanjieshi", "胆管结石"),
        ("bianmi", "便秘"),
        ("zhifanggan", "脂肪肝"),
        ("zhichangxirou", "直肠息肉"),
        ("menjingmaigaoyazheng", "门静脉高压症"),
        ("zishenmianyixingganbing", "自身免疫性肝病"),
        ("ganfushui", "肝腹水"),
        ("manxingweiyan", "慢性胃炎"),
        ("manxingweisuoxingweiyan", "慢性萎缩性胃炎"),
        ("jiujinggan", "酒精肝"),
        ("manxingqianbiaoxingweiyan", "慢性浅表性胃炎"),
        ("shierzhichangkuiyang", "十二指肠溃疡"),
        ("manxingfuxie", "慢性腹泻"),
        ("jixingchangyan", "急性肠炎"),
        ("changxirou", "肠息肉"),
        ("weixirou", "胃息肉"),
        ("weishiguanfanliubing", "胃食管反流病"),
        ("keluoenbing", "克罗恩病"),
        ("gongnengxingweichangbing", "功能性胃肠病"),
        ("Penmenshichizheng", "贲门失弛缓症"),
        ("weichangdaojianzhiliu", "胃肠道间质瘤"),
        ("changzhongliu", "肠肿瘤"),
        ("shiguanliangxingzhongliu", "食管良性肿瘤"),
        ("yanxingchangbing", "炎性肠病"),
        ("gongnengxingxiaohuabuliang", "功能性消化不良"),
        ("shiguanxiazhai", "食管狭窄"),
        ("shenjingneifenmizhongliu", "神经内分泌肿瘤"),
        ("changjiehe", "肠结核"),
        ("weiyoumenluoganjunganran", "胃幽门螺杆菌感染"),
        ("yixianjieshi", "胰腺结石"),
        ("shiguanyiwu", "食管异物"),
        ("changjingluan", "肠痉挛"),
        ("weixiachui", "胃下垂"),
        ("jiechangxirou", "结肠息肉"),
        ("danzhifanliuxingweiyan", "胆汁反流性胃炎"),
        ("shiguanyan", "食管炎"),
        ("jixingyixianyan", "急性胰腺炎"),
        ("manxingyixianyan", "慢性胰腺炎"),
        ("shiwuzhongdu", "食物中毒"),
        ("changamibabing", "肠阿米巴病"),
        ("jiechangxianliu", "结肠腺瘤"),
        ("manxingjiechangyan", "慢性结肠炎"),
        ("xiaohuaxingkuiyang", "消化性溃疡"),
        ("jixingweiyan", "急性胃炎"),
        ("weidijingmaiquzhang", "胃底静脉曲张"),
        ("shiguanjingmaiquzhang", "食管静脉曲张"),
        ("yuanfaxingdanzhixingganyinghua", "原发性胆汁性肝硬化"),
        ("jiujingxingganyinghua", "酒精性肝硬化"),
        ("manxingganyan", "慢性肝炎"),
        ("shierzhichangyan", "十二指肠炎"),
        ("gaoweimisuxuezheng", "高胃泌素血症"),
        ("yuanfaxingyinghuaxingdanguanyan", "原发性硬化性胆管炎"),
        ("yaowuxinggansunshang", "药物性肝损伤"),
        ("yingjixingkuiyang", "应激性溃疡"),
        ("weichuxue", "胃出血"),
        ("bingduxingchangyan", "病毒性肠炎"),
        ("shiguanxirou", "食管息肉"),
        ("changxishoubuliangzonghezheng", "肠吸收不良综合征"),
        ("changdaobingdu71xingganran", "肠道病毒71型感染"),
        ("shamenjunganchan", "沙门氏菌感染"),
    ],
    "内分泌科": [
        ("tangniaobing", "糖尿病"),
        ("jiakang", "甲亢"),
        ("jiazhuangxiangongnengjiantui", "甲减"),
        ("jiazhuangxianyan", "甲状腺炎"),
        ("tongfeng", "痛风"),
        ("neifenmishitiao", "内分泌失调"),
        ("chuitiliu", "垂体瘤"),
        ("gaomirusuxuezheng", "高泌乳素血症"),
        ("feipangzheng", "肥胖症"),
        ("guzhishusong", "骨质疏松"),
        ("tangniaobingzu", "糖尿病足"),
        ("2xingtangniaobing", "2型糖尿病"),
        ("tenazonghezheng", "特纳综合征"),
        ("guruangubing", "骨软骨病"),
        ("yixingtangniaobing", "1型糖尿病"),
        ("kuxinzonghezheng", "库欣综合征"),
        ("jiazhuangpangxiangongnengjiantuizheng", "甲状旁腺功能减退症"),
        ("shuidianjiezhiwenluan", "水电解质紊乱和酸碱平衡"),
        ("dixuetangzheng", "低血糖症"),
        ("jiazhuangxianjiejie", "甲状腺结节"),
        ("niaobengzheng", "尿崩症"),
        ("xihanshizonghezheng", "席汉氏综合症"),
        ("jiazhuangpangxianjinengkangjin", "甲状旁腺机能亢进"),
        ("yuanfaxingquangutongzengduozheng", "原发性醛固酮增多症"),
        ("gao", "高胰岛素血症"),
        ("qiaobenjiazhuangxianyan", "桥本甲状腺炎"),
        ("yuanfaxingmanxingshenshangxianpizhigongnengjiantui", "肾上腺皮质功能减退症"),
        ("xiantianxingshenshangxianpizhizengshengzheng", "先天性肾上腺皮质增生症"),
        ("yajixingjiazhuangxianyan", "亚急性甲状腺炎"),
        ("zhiduanfeidazheng", "肢端肥大症"),
        ("renshenhebingtangniaobing", "妊娠合并糖尿病"),
        ("shigexibaoliu", "嗜铬细胞瘤"),
        ("kaermanshizonghezheng", "卡尔曼氏综合征"),
        ("chenggubuquan", "成骨不全"),
        ("renshenhebingjiakang", "妊娠合并甲亢"),
        ("jiaquefahedijiaxuezheng", "低钾血症"),
        ("manxingjiazhuangxianyan", "慢性甲状腺炎"),
        ("tangniaobingtongzhengsuanzhongdu", "糖尿病酮症酸中毒"),
        ("jiazhuangpangxianzengsheng", "甲状旁腺增生"),
        ("jurenzheng", "巨人症"),
        ("duomaozheng", "多毛症"),
        ("chuitigongnengjiantui", "垂体功能减退"),
        ("gaonaxuezheng", "高钠血症"),
        ("zhouqixingtanhuan", "周期性瘫痪"),
        ("yaowuxingjiazhuangxianyan", "药物性甲状腺炎"),
        ("yidaoxibaozengshengzheng", "胰岛细胞增生症"),
        ("tangnailiangshousun", "糖耐量受损"),
        ("tangniaobingshenjingbingbian", "糖尿病神经病变"),
        ("quangutongguoduozheng", "醛固酮过多症"),
        ("xiantianxingjiazhuangxiangongnengjiandizheng", "克汀病"),
        ("gaojiaxuezheng", "高钾血症"),
        ("gaolinxuezheng", "高磷血症"),
        ("gaoshenxingfeitongzhengtangniaobinghunmi", "高渗性非酮症糖尿病昏迷"),
        ("chuitimirusuliu", "垂体泌乳素瘤"),
        ("cuirusuliu", "催乳素瘤"),
        ("danchunxingjiazhuangxianzhong", "单纯性甲状腺肿"),
        ("dinaxuezheng", "低钠血症"),
        ("zhouqixingmabi", "低血钾性周期性麻痹"),
        ("dianquefa", "碘缺乏"),
        ("gravesbing", "Graves病"),
    ],
    "神经内科": [
        ("naogengsi", "脑梗塞"),
        ("naoxueguanbing", "脑血管病"),
        ("dianxian", "癫痫"),
        ("pajinsen", "帕金森"),
        ("naochuxue", "脑出血"),
        ("shimian", "失眠"),
        ("naogongxuebuzu", "脑供血不足"),
        ("naoyan", "脑炎"),
        ("jiaolvzheng", "焦虑症"),
        ("zhongzhengjiwuli", "重症肌无力"),
        ("chidai", "痴呆"),
        ("miantan", "面瘫"),
        ("zhuitiwaixijibing", "锥体外系疾病"),
        ("duofaxingyinghua", "多发性硬化"),
        ("shuimianzhangai", "睡眠障碍"),
        ("yundongshenjingyuanbing", "运动神经元病"),
        ("shenjingguannengzheng", "神经官能症"),
        ("jibing", "肌病"),
        ("ershizheng", "耳石症"),
        ("fazuoxingshuibing", "发作性睡病"),
        ("piantan", "偏瘫"),
        ("jiehexingnaomoyan", "结核性脑膜炎"),
        ("piantoutong", "偏头痛"),
        ("yiyanghuatanzhongdu", "一氧化碳中毒"),
        ("naoxueshuan", "脑血栓"),
        ("naoshuansai", "脑栓塞"),
        ("mogkangtixiangguanjibing", "MOG抗体相关疾病"),
        ("jixingjisuiyan", "急性脊髓炎"),
        ("zhouweishenjingbingsun", "周围神经病损"),
        ("gelinbalizonghezheng", "格林巴利综合征"),
        ("zhongshushenjingtuosuiqiao", "中枢神经系统脱髓鞘疾病"),
        ("shenjingyan", "神经炎"),
        ("naoweisuo", "脑萎缩"),
        ("shenjingshuairuo", "神经衰弱"),
        ("gongjishitiao", "共济失调"),
        ("zhiwushenjingwenluan", "植物神经紊乱"),
        ("jingdongmaixiazhai", "颈动脉狭窄"),
        ("naomoyan", "脑膜炎"),
        ("duoxitongweisuo", "多系统萎缩"),
        ("buantuizonghezheng", "不安腿综合症"),
        ("jiyizhangai", "记忆障碍"),
        ("zhuwangmoxiaqiangchuxue", "蛛网膜下腔出血"),
        ("xianlitinaojibing", "线粒体脑肌病"),
        ("jinxingxingjiyingyangbuliangzheng", "进行性肌营养不良症"),
        ("gandouzhuanghebianxing", "肝豆状核变性"),
        ("jingluanxingxiejing", "痉挛性斜颈"),
        ("shishenjingyan", "视神经炎"),
        ("shishenjingbing", "视神经病"),
        ("naoganchuxue", "脑干出血"),
        ("zhouweishenjingsunshang", "周围神经损伤"),
        ("feigujiweisuozheng", "腓骨肌萎缩症"),
        ("duofajiyan", "多发性肌炎"),
        ("zhiwushenjingjibing", "植物神经疾病"),
        ("naoshan", "脑疝"),
        ("tefaxingzhenchan", "特发性震颤"),
        ("aercihaimobing", "老年痴呆(阿尔茨海默病)"),
        ("shishenjingjisuiyan", "视神经脊髓炎"),
        ("naoshuizhong", "脑水肿"),
        ("jizhanglizhangai", "肌张力障碍"),
        ("naojishengchongbing", "脑寄生虫病"),
        ("qiangxinaogeng", "腔隙性脑梗塞"),
        ("ruandanbaibing", "朊蛋白病"),
        ("jinzhangxingtoutong", "紧张性头痛"),
        ("naogengsehouyizheng", "脑梗塞后遗症"),
        ("shenjingpifuzonghezheng", "神经皮肤综合症"),
        ("jiweisuoxingcesuoyinghua", "肌萎缩性侧索硬化"),
        ("shiyu", "失语"),
        ("xiaonaoweisuo", "小脑萎缩"),
        ("mianshenjingyan", "面神经炎"),
        ("naodongmaixiazhai", "脑动脉狭窄"),
        ("naodongmaiyinghua", "脑动脉硬化"),
        ("naochuxuehouyizheng", "脑出血后遗症"),
        ("jiwulizonghezheng", "肌无力综合征"),
        ("shishuizheng", "嗜睡症"),
        ("wudaozheng", "舞蹈症"),
        ("duofaxingshenjingbing", "多发性神经病"),
        ("jixingbosanxingnaojisuiyan", "急性播散性脑脊髓炎"),
        ("naobaizhituosuiqiaobing", "脑白质脱髓鞘病"),
        ("zhenshenjingtong", "枕神经痛"),
        ("luneijingmaidoujinaojingmaixueshuanxingcheng", "颅内静脉窦血栓"),
    ],
    "骨外科": [
        ("guzhe", "骨折"),
        ("yaozhuijianpantuchu", "腰椎间盘突出"),
        ("jingzhuibing", "颈椎病"),
        ("xiguanjiesunshang", "膝关节损伤"),
        ("jizhuguzhe", "脊柱骨折"),
        ("guzhizengsheng", "骨质增生"),
        ("yaozhuiguanxiazhai", "腰椎管狭窄"),
        ("zubuguzhe", "足部骨折"),
        ("gugutouhuaisi", "股骨头坏死"),
        ("jianguanjiesunshang", "肩关节损伤"),
        ("guzhongliu", "骨肿瘤"),
        ("huaibuniushang", "踝部扭伤"),
        ("shouwaishang", "手外伤"),
        ("jizhucewan", "脊柱侧弯"),
        ("huamoyan", "滑膜炎"),
        ("jizhujiehe", "脊柱结核"),
        ("jianzhouyan", "肩周炎"),
        ("gusuiyan", "骨髓炎"),
        ("jianqiaoyan", "腱鞘炎"),
        ("jisuisunshang", "脊髓损伤"),
        ("gupenguzhe", "骨盆骨折"),
        ("gujuxibaoliu", "骨巨细胞瘤"),
        ("muwaifan", "拇外翻"),
        ("jinmoyan", "筋膜炎"),
        ("gurouliu", "骨肉瘤"),
        ("zuogushenjingtong", "坐骨神经痛"),
        ("ganglion", "腱鞘囊肿"),
        ("gubulian", "骨不连"),
        ("zhuanyixingguzhongliu", "骨转移癌"),
        ("xiguanjiebanyuebansunshang", "膝关节半月板损伤"),
        ("bicongshenjingsunshang", "臂丛神经损伤"),
        ("huanshuzhuituowei", "寰枢椎脱位"),
        ("xiaoerguzhe", "小儿骨折"),
        ("xiguanjierendaisunshang", "膝关节韧带损伤"),
        ("jiagouyan", "甲沟炎"),
        ("yaojilaoshun", "腰肌劳损"),
        ("jianguanjietuowei", "肩关节脱位"),
        ("genjianduanlie", "跟腱断裂"),
        ("ruanguliu", "软骨瘤"),
        ("guai", "骨癌"),
        ("guliu", "骨瘤"),
        ("zhouguanjiesunshang", "肘关节损伤"),
        ("jizhulie", "脊柱裂"),
        ("shenjingkayazonghezheng", "神经卡压综合征"),
        ("xiantianxingbingzhiduozhijixing", "先天性并指多指畸形"),
        ("zhouguanjiejiangying", "肘关节僵硬"),
        ("wanguanjjesunshang", "腕关节损伤"),
        ("xiantianxingxiguanjiejixing", "先天性膝关节畸形"),
        ("xiantianxingzujixing", "先天性足畸形"),
        ("oxingtui", "O型腿"),
        ("xxingtui", "X型腿"),
        ("pingzuzheng", "扁平足"),
        ("xiantianxingmatineifanzu", "先天性马蹄内翻足"),
    ],
    "妇产科学": [
        ("zigongjiliu", "子宫肌瘤"),
        ("yuejingshitiao", "月经失调"),
        ("luanchaonangzhong", "卵巢囊肿"),
        ("gongjingyan", "宫颈炎"),
        ("yindaoyan", "阴道炎"),
        ("zigongneimoyiweizheng", "子宫内膜异位症"),
        ("zigongxianjizheng", "子宫腺肌症"),
        ("zigongneimoxirou", "子宫内膜息肉"),
        ("buyunbuyu", "不孕不育"),
        ("gongjingaiqianbingbian", "宫颈癌前病变"),
        ("gongjingai", "宫颈癌"),
        ("gongwaiyun", "宫外孕"),
        ("luanchaozhongliu", "卵巢肿瘤"),
        ("duonangluanchao", "多囊卵巢综合征"),
        ("penqiangyan", "盆腔炎"),
        ("zigongneimoai", "子宫内膜癌"),
        ("shuluanguandusai", "输卵管堵塞"),
        ("jitailiu", "畸胎瘤"),
        ("gongnengxingzigongchuxue", "功能性子宫出血"),
        ("luanchaoai", "卵巢癌"),
        ("bijing", "闭经"),
        ("tongjing", "痛经"),
        ("xianzhaoliuchan", "先兆流产"),
        ("baidaiyichang", "白带异常"),
        ("waiyinsaoyang", "外阴瘙痒"),
        ("yichangrenshen", "异常妊娠"),
        ("putaotai", "葡萄胎"),
        ("gengnianqi", "更年期综合症"),
        ("taiting", "胎停"),
        ("luanchaozaoshuai", "卵巢早衰"),
        ("xiguanxingliuchan", "习惯性流产"),
        ("rongmaomoai", "绒毛膜癌"),
        ("meiqunxingyindaoyan", "霉菌性阴道炎"),
        ("xiantianxingwuyindao", "先天性无阴道"),
        ("gongjingmilan", "宫颈糜烂"),
        ("feilinqunxingniaodaoyan", "非淋菌性尿道炎"),
        ("renshenhebingzheng", "妊娠合并症"),
        ("rengaozheng", "妊高症"),
        ("taierxiantianjixing", "胎儿先天畸形"),
        ("shuangtaishuxuezonghezheng", "双胎输血综合征"),
        ("nanxingbuyu", "男性不育"),
    ],
    "儿科学": [
        ("xiaoerganmao", "小儿感冒"),
        ("xiaoerfeiyan", "小儿肺炎"),
        ("xiaoerzhiqiguanyan", "小儿支气管炎"),
        ("xiaoerfuxie", "小儿腹泻"),
        ("xiaoerxiaochuan", "小儿哮喘"),
        ("biantaotiyan", "扁桃体炎"),
        ("xiaoerdianxian", "小儿癫痫"),
        ("xiaoerxiaohuabuliang", "小儿消化不良"),
        ("xiaoerbiyan", "小儿鼻炎"),
        ("xinshengerhuangdan", "新生儿黄疸"),
        ("xiaoerchangyan", "小儿肠炎"),
        ("xiaoershenbing", "小儿肾病"),
        ("guominxingzidian", "过敏性紫癜"),
        ("xiaoerchuanqibing", "川崎病"),
        ("shouzukoubing", "手足口病"),
        ("aixiaozheng", "矮小症"),
        ("huangdan", "黄疸"),
        ("fayuchihuan", "发育迟缓"),
        ("xiaoerweiyan", "小儿胃炎"),
        ("choudongzheng", "抽动症"),
        ("xiaoerjiazhuangxianjibing", "小儿甲状腺疾病"),
        ("xinzaoshu", "性早熟"),
        ("jingjue", "惊厥"),
        ("xuexiaobanjianshaoxingzidian", "血小板减少性紫癜"),
        ("xiaoerjixinghouyan", "小儿急性喉炎"),
        ("xiaoerxinjiyan", "小儿心肌炎"),
        ("xinshengerfeiyan", "新生儿肺炎"),
        ("xiaoerduodongzheng", "小儿多动症"),
        ("xinshengerqueyangquexuexingnaobing", "新生儿缺氧缺血性脑病"),
        ("jixingshanghuxidaoganran", "急性上呼吸道感染"),
        ("yingyangbuliang", "营养不良"),
        ("gouloubing", "佝偻病"),
        ("xiaoeryanshi", "小儿厌食"),
        ("xiaoerzidianxingshenyan", "小儿紫癜性肾炎"),
        ("xiaoerleifengshibing", "小儿类风湿病"),
        ("ekouchuang", "鹅口疮"),
        ("xiaoeryiniao", "小儿遗尿"),
        ("yichuandaixiebing", "遗传代谢病"),
        ("naofayubuliang", "脑发育不良"),
        ("zibizheng", "自闭症"),
        ("xijunxingliji", "细菌性痢疾"),
        ("xiaoerzhiqiguanfeiyan", "小儿支气管肺炎"),
        ("benbingtongniaozheng", "苯丙酮尿症"),
        ("xiaoershenbingzonghezheng", "小儿肾病综合征"),
        ("xiaoerfeiyanzhiyuantifeiyan", "小儿肺炎支原体肺炎"),
        ("alajizonghezheng", "阿拉基综合症"),
        ("yingyangquefazheng", "营养缺乏症"),
        ("qianzhongdu", "铅中毒"),
        ("yingyoueryindaoyan", "婴幼儿阴道炎"),
        ("dongmaidaoguanweibi", "动脉导管未闭"),
        ("zidianxingshenyan", "紫癜性肾炎"),
        ("xiaoershizhen", "小儿湿疹"),
        ("xunmazhen", "荨麻疹"),
        ("piyan", "皮炎"),
        ("xianhongbanzhi", "鲜红斑痣"),
        ("jiaoqi", "脚气"),
        ("yangzhen", "痒疹"),
        ("tixuan", "体癣"),
        ("xiaoerxianyangtifeida", "小儿腺样体肥大"),
        ("etzhongeryan", "儿童中耳炎"),
        ("shuimianhuxizanting", "睡眠呼吸暂停综合征"),
        ("ertongbidouyan", "儿童鼻窦炎"),
        ("zaishengzhangaixingpinxue", "再生障碍性贫血"),
        ("baixibaojianshaozheng", "白细胞减少症"),
        ("ertongjiaolvzheng", "儿童焦虑症"),
        ("qingganzhangai", "情感障碍"),
        ("xiaoershanqi", "小儿疝气"),
        ("lanweiyan", "阑尾炎"),
        ("xiantianxingjujiechang", "先天性巨结肠"),
        ("dandaoxiantianxingjixing", "胆道先天性畸形"),
        ("baopiguochang", "包皮过长"),
        ("xueguanliu", "血管瘤"),
        ("yingao", "隐睾"),
        ("xiaoershenjishui", "小儿肾积水"),
        ("niaodaoxialie", "尿道下裂"),
        ("ganmuxibaoliu", "肝母细胞瘤"),
        ("xiantianxingminiaoxisunshang", "先天性泌尿系畸形"),
        ("nanxingshengzhiqijixing", "男性生殖器畸形"),
        ("xiantianxingfeinangxingbing", "先天性肺囊性病"),
        ("loudouxiong", "漏斗胸"),
    ],
    "呼吸与危重症医学科": [
        ("feiyan", "肺炎"),
        ("xiaochuan", "哮喘"),
        ("zhiqiguanyan", "支气管炎"),
        ("manzhufei", "慢阻肺"),
        ("feiqizhong", "肺气肿"),
        ("zhiqiguankuozhang", "支气管扩张"),
        ("feijiehe", "肺结核"),
        ("xiongqiangjiye", "胸腔积液"),
        ("xiongmoyan", "胸膜炎"),
        ("ganmao", "感冒"),
        ("huxishuaijie", "呼吸衰竭"),
        ("jiejiebing", "结节病"),
        ("chenfei", "尘肺"),
        ("jianzhixingfeiyan", "间质性肺炎"),
        ("manzhi", "慢性支气管炎"),
        ("jianzhixingfeijibing", "间质性肺疾病"),
        ("xiaoxibaofeiai", "小细胞肺癌"),
        ("feinongzhong", "肺脓肿"),
        ("qiguanxiazhai", "气管狭窄"),
        ("feidapao", "肺大疱"),
        ("feihuozhiqiguanliangxingzhongliu", "气管肿瘤"),
        ("xiongmojianpiliu", "胸膜间皮瘤"),
        ("feishuizhong", "肺水肿"),
        ("qiguanzhiqiguanyiwu", "气管异物"),
        ("liugan", "流感"),
        ("feilinbaguanpinghuajiliu", "淋巴管肌瘤病"),
        ("feiqianweihua", "肺纤维化"),
    ],
    "皮肤性病科": [
        ("yechou", "腋臭"),
        ("pijiyan", "皮肌炎"),
    ],
    "眼科学": [
        ("baineizhang", "白内障"),
        ("qingguangyan", "青光眼"),
    ],
}

XYWY_FALLBACK_SEEDS: Dict[str, str] = {
    "反射性晕厥": "9380",
    "高血压脑病": "1438",
    "高甘油三酯血症": "9403",
    "胰腺炎": "8976",
    "溃疡性结肠炎": "488",
    "消化不良": "9271",
    "门静脉高压症": "1574",
    "急性肠炎": "9446",
    "克罗恩病": "486",
    "功能性消化不良": "417",
    "食管狭窄": "9692",
    "食管炎": "9022",
    "应激性溃疡": "2056",
    "胃出血": "9633",
    "病毒性肠炎": "8999",
    "甲状腺炎": "9018",
    "内分泌失调": "9304",
    "肥胖症": "986",
    "库欣综合征": "1015",
    "低血糖症": "982",
    "尿崩症": "773",
    "席汉氏综合症": "9630",
    "高胰岛素血症": "9407",
    "肢端肥大症": "8274",
    "嗜铬细胞瘤": "1047",
    "多毛症": "3694",
    "催乳素瘤": "5391",
    "低钠血症": "5432",
    "脑血管病": "9580",
    "脑炎": "10001",
    "痴呆": "3889",
    "面瘫": "4079",
    "多发性硬化": "840",
    "睡眠障碍": "6957",
    "耳石症": "9911",
    "发作性睡病": "5512",
    "偏瘫": "9116",
    "偏头痛": "905",
    "神经炎": "9577",
    "神经衰弱": "928",
    "共济失调": "4412",
    "多系统萎缩": "5480",
    "线粒体脑肌病": "7239",
    "肝豆状核变性": "859",
    "周围神经损伤": "1531",
    "腓骨肌萎缩症": "1786",
    "特发性震颤": "5163",
    "小脑萎缩": "9277",
    "腰椎间盘突出": "8893",
    "膝关节损伤": "9624",
    "足部骨折": "9640",
    "踝部扭伤": "9487",
    "手外伤": "8991",
    "滑膜炎": "9002",
    "脊柱结核": "9486",
    "脊髓损伤": "9478",
    "拇外翻": "4983",
    "筋膜炎": "9552",
    "臂丛神经损伤": "5284",
    "膝关节韧带损伤": "9297",
    "跟腱断裂": "9413",
    "骨癌": "9221",
    "宫颈癌前病变": "9430",
    "习惯性流产": "9279",
    "小儿癫痫": "7341",
    "小儿鼻炎": "9399",
    "手足口病": "3745",
    "黄疸": "438",
    "发育迟缓": "9373",
    "抽动症": "9160",
    "性早熟": "3700",
    "小儿心肌炎": "7735",
    "急性上呼吸道感染": "9456",
    "小儿遗尿": "7790",
    "自闭症": "2610",
    "小儿肾病综合征": "7626",
    "婴幼儿阴道炎": "817",
    "紫癜性肾炎": "827",
    "睡眠呼吸暂停综合征": "6956",
    "儿童焦虑症": "9352",
    "情感障碍": "3478",
    "小儿肾积水": "9606",
    "支气管炎": "9014",
    "感冒": "38",
    "间质性肺炎": "9509",
    "小细胞肺癌": "9254",
    "肺纤维化": "9112",
    "青光眼": "2698",
}


class _RetryableError(Exception):
    """可重试错误（网络异常 / 5xx），交给 tenacity 做指数退避重试。"""


def _norm_text(text: str) -> str:
    """折叠空白、去首尾空白，保留原文标点。"""
    return re.sub(r"\s+", " ", text or "").strip()


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


# ===========================================================================
# robots.txt 检查
# ===========================================================================
class _RobotsRules:
    """一个 host 的 robots.txt 规则集（支持 ``*`` 通配符与 ``$`` 结束锚点）。

    注意：标准库 ``urllib.robotparser`` 在 Python 3.12 会把规则里的 ``*``
    转义成 ``%2A``，导致 ``Disallow: /*/``、``Allow: /citiao/*`` 等通配规则
    全部失效（实测会把被禁止路径误判为允许）。这里自行实现按 RFC 9309
    语义的最长匹配判定：更长的规则优先，等长时 Allow 优先。
    """

    def __init__(self, allow_all: bool = False, disallow_all: bool = False):
        self.allow_all = allow_all
        self.disallow_all = disallow_all
        self.rules: List[Tuple[bool, int, re.Pattern]] = []  # (is_allow, raw_len, regex)

    @staticmethod
    def _compile(pattern: str) -> re.Pattern:
        anchored = pattern.endswith("$")
        body = pattern[:-1] if anchored else pattern
        regex = re.escape(body).replace(r"\*", ".*")
        regex = "^" + regex + ("$" if anchored else "")
        return re.compile(regex)

    def parse(self, text: str) -> None:
        groups: List[Dict[str, Any]] = []
        current: Optional[Dict[str, Any]] = None
        for raw_line in text.splitlines():
            line = raw_line.split("#", 1)[0].strip()
            if not line or ":" not in line:
                continue
            key, value = line.split(":", 1)
            key = key.strip().lower()
            value = value.strip()
            if key == "user-agent":
                if current is None or current["has_rules"]:
                    current = {"agents": [value.lower()], "rules": [], "has_rules": False}
                    groups.append(current)
                else:
                    current["agents"].append(value.lower())
            elif key in ("allow", "disallow"):
                if current is None:
                    continue
                current["has_rules"] = True
                if value:  # 空的 Disallow 表示不限制
                    current["rules"].append((key == "allow", value))

        # 本爬虫按 "*" 组规则执行
        star_rules: List[Tuple[bool, str]] = []
        for group in groups:
            if "*" in group["agents"]:
                star_rules.extend(group["rules"])
        self.rules = [
            (is_allow, len(pattern), self._compile(pattern))
            for is_allow, pattern in star_rules
        ]

    def can_fetch(self, url: str) -> bool:
        if self.allow_all:
            return True
        if self.disallow_all:
            return False
        parsed = urlparse(url)
        target = parsed.path or "/"
        if parsed.query:
            target_with_query = f"{target}?{parsed.query}"
        else:
            target_with_query = target

        best: Optional[Tuple[int, bool]] = None  # (length, is_allow)
        for is_allow, raw_len, regex in self.rules:
            if regex.match(target) or (parsed.query and regex.match(target_with_query)):
                if best is None or raw_len > best[0] or (raw_len == best[0] and is_allow):
                    best = (raw_len, is_allow)
        return True if best is None else best[1]


class RobotsChecker:
    """在线解析 robots.txt 并判断 URL 是否允许抓取（按 host 缓存解析结果）。

    合规策略：
    - robots.txt 返回 200：按 RFC 9309 规则解析（Allow / Disallow，最长匹配优先）；
    - 返回 4xx（不存在/无权限）：视作无 robots 限制；
    - 返回 5xx 或网络错误：保守视为全部禁止，并记录告警。
    """

    def __init__(self, user_agent: str = "*"):
        self.user_agent = user_agent
        self.rules_by_host: Dict[str, _RobotsRules] = {}

    def _get_rules(self, url: str) -> _RobotsRules:
        parsed = urlparse(url)
        base = f"{parsed.scheme}://{parsed.netloc}"
        if base in self.rules_by_host:
            return self.rules_by_host[base]

        rules = _RobotsRules()
        robots_url = urljoin(base + "/", "robots.txt")
        try:
            resp = requests.get(
                robots_url,
                headers={"User-Agent": random.choice(USER_AGENTS)},
                timeout=REQUEST_TIMEOUT,
            )
            if resp.status_code == 200:
                rules.parse(resp.text)
            elif 400 <= resp.status_code < 500:
                rules.allow_all = True
            else:
                logger.warning(
                    "robots.txt 返回异常状态 %s，保守策略暂禁止访问 %s",
                    resp.status_code,
                    base,
                )
                rules.disallow_all = True
        except requests.RequestException as exc:
            logger.warning("获取 robots.txt 失败（%s）：%s，保守策略暂禁止访问", base, exc)
            rules.disallow_all = True

        logger.info("robots.txt 已加载：%s（规则 %d 条）", base, len(rules.rules))
        self.rules_by_host[base] = rules
        return rules

    def is_allowed(self, url: str) -> bool:
        """判断 URL 是否允许当前爬虫抓取。"""
        try:
            return self._get_rules(url).can_fetch(url)
        except Exception as exc:  # noqa: BLE001 - 解析异常一律保守拒绝
            logger.warning("robots.txt 规则检查异常（%s）：%s", url, exc)
            return False


# ===========================================================================
# 爬虫主体
# ===========================================================================
class MedicalCrawler:
    """医疗网站爬虫（好大夫在线主源 + 寻医问药网补充源）。"""

    def __init__(self, use_backup: bool = True):
        self.session = requests.Session()
        self.robots_checker = RobotsChecker(user_agent="*")
        self.crawled_urls: set = set()
        self.diseases: List[Dict[str, Any]] = []
        self.completed: Dict[str, str] = {}
        self.failed: List[Dict[str, str]] = []
        self.use_backup = use_backup
        self._names: set = set()

    # ------------------------------------------------------------------
    # 基础请求（礼貌延迟 + 随机 UA + 重试）
    # ------------------------------------------------------------------
    @staticmethod
    def _sleep() -> None:
        time.sleep(random.uniform(DELAY_MIN, DELAY_MAX))

    @retry(
        stop=stop_after_attempt(MAX_RETRIES),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type(_RetryableError),
        reraise=True,
    )
    def _fetch(self, url: str, encoding: str = "utf-8") -> Optional[str]:
        """获取网页内容（带 robots 检查、延迟、异常重试机制）。

        返回 HTML 文本；robots 禁止 / 404 / 4xx 时返回 None 且不重试。
        """
        if not self.robots_checker.is_allowed(url):
            logger.warning("[BLOCKED] robots.txt 禁止访问：%s", url)
            return None

        self._sleep()
        headers = {"User-Agent": random.choice(USER_AGENTS)}
        try:
            response = self.session.get(url, headers=headers, timeout=REQUEST_TIMEOUT)
        except requests.RequestException as exc:
            logger.warning("请求异常（%s）：%s，准备重试", url, exc)
            raise _RetryableError(str(exc)) from exc

        if response.status_code >= 500:
            logger.warning("服务端错误 HTTP %s（%s），准备重试", response.status_code, url)
            raise _RetryableError(f"HTTP {response.status_code}")

        if response.status_code == 404:
            logger.info("页面不存在（404）：%s", url)
            return None
        if response.status_code in (403, 429):
            logger.warning("请求被拒绝 HTTP %s：%s（不再重试）", response.status_code, url)
            return None
        if response.status_code >= 400:
            logger.warning("请求失败 HTTP %s：%s", response.status_code, url)
            return None

        response.encoding = encoding
        self.crawled_urls.add(url)
        return response.text

    # ------------------------------------------------------------------
    # 好大夫在线
    # ------------------------------------------------------------------
    def crawl_haodf_list(self) -> List[str]:
        """从好大夫疾病 sitemap 发现疾病 slug 列表（``use_predefined=False`` 时使用）。"""
        index_xml = self._fetch(f"{HAODF_BASE}/sitemap/disease.xml", encoding="utf-8")
        if not index_xml:
            return []

        slugs: List[str] = []
        seen = set()
        for sub_url in re.findall(r"<loc>\s*([^<\s]+)\s*</loc>", index_xml):
            xml = self._fetch(sub_url, encoding="utf-8")
            if not xml:
                continue
            for loc in re.findall(r"<loc>\s*([^<\s]+)\s*</loc>", xml):
                m = re.search(r"/citiao/jibing-([A-Za-z0-9_\-]+)\.html", loc)
                if m and m.group(1) not in seen:
                    seen.add(m.group(1))
                    slugs.append(m.group(1))
        logger.info("从 sitemap 发现疾病词条 %d 条", len(slugs))
        return slugs

    def crawl_haodf_detail(
        self,
        slug: str,
        seed_name: Optional[str] = None,
        dept_hint: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """爬取单个好大夫疾病词条。

        优先抓「介绍」页（结构化的栏目：介绍/发病原因/症状表现/检查/治疗方式…），
        失败时回退到主词条页（可取到名称、就诊科室、简介）。
        """
        slug = slug.strip()
        if slug.startswith("http"):
            url = slug
        else:
            url = HAODF_INTRO_TEMPLATE.format(slug=slug)

        try:
            html = self._fetch(url, encoding="utf-8")
        except _RetryableError as exc:
            logger.warning("好大夫介绍页重试后仍失败 %s：%s", url, exc)
            html = None

        if html:
            record = self._parse_haodf_intro(html, url, slug, seed_name, dept_hint)
            if record:
                return record

        # 回退：主词条页
        if not slug.startswith("http"):
            main_url = HAODF_MAIN_TEMPLATE.format(slug=slug)
            try:
                main_html = self._fetch(main_url, encoding="utf-8")
            except _RetryableError as exc:
                logger.warning("好大夫主词条页重试后仍失败 %s：%s", main_url, exc)
                main_html = None
            if main_html:
                record = self._parse_haodf_main(main_html, main_url, slug, seed_name, dept_hint)
                if record:
                    return record
        return None

    @staticmethod
    def _extract_departments(soup: BeautifulSoup) -> List[str]:
        departments: List[str] = []
        for a in soup.select("p.info-faculty a.fac-link"):
            name = a.get_text(strip=True)
            if name and name not in departments:
                departments.append(name)
        if not departments:
            node = soup.select_one("p.info-faculty")
            if node:
                raw = node.get_text(" ", strip=True)
                raw = raw.replace("就诊科室", "").lstrip("：: ")
                for part in re.split(r"[\s，,、/]+", raw):
                    part = part.strip()
                    if part and part not in departments:
                        departments.append(part)
        return departments

    @staticmethod
    def _extract_symptoms(section_div: Any) -> List[str]:
        """从「症状表现」栏目中提取症状列表。

        好大夫页面结构为 ``<li><strong>症状名</strong>：描述</li>``，
        同时兼容「其他症状」等子栏目与无 li 时的正文兜底。
        """
        symptoms: List[str] = []
        for li in section_div.find_all("li"):
            strong = li.find("strong") or li.find("b")
            if strong:
                raw = strong.get_text(strip=True)
            else:
                raw = re.split(r"[：:]", li.get_text(strip=True), maxsplit=1)[0]
            for part in re.split(r"[、,，/]", raw):
                part = part.strip()
                if 1 < len(part) <= 15 and part not in symptoms:
                    symptoms.append(part)

        if not symptoms:
            text = _norm_text(section_div.get_text(" ", strip=True))
            for m in re.finditer(
                r"(?:主要症状|典型症状|症状以)(?:有|为|包括|是)?[：:]?\s*([^。；;]{2,60})",
                text,
            ):
                chunk = re.split(r"为主|等", m.group(1))[0]
                for part in re.split(r"[、,，]", chunk):
                    part = part.strip()
                    if 1 < len(part) <= 15 and part not in symptoms:
                        symptoms.append(part)
        return symptoms[:30]

    @staticmethod
    def _trim_drug_prefix(text: str) -> str:
        """裁掉药名前面误粘上的动词/连词（如「口服阿司匹林」→「阿司匹林」）。"""
        while text:
            trimmed = False
            for stop in _DRUG_STOP_PREFIXES:
                if text.startswith(stop):
                    text = text[len(stop):]
                    trimmed = True
                    break
            if not trimmed:
                # 停用词出现在中间时，取最后一段（如「可与他汀」→ 前缀「可与」→ 空）
                last_idx = -1
                last_len = 0
                for stop in _DRUG_STOP_PREFIXES:
                    idx = text.rfind(stop)
                    if idx >= 0 and idx + len(stop) > last_idx + last_len:
                        last_idx, last_len = idx, len(stop)
                if last_idx >= 0 and last_idx + last_len < len(text):
                    text = text[last_idx + last_len:]
                    trimmed = True
                elif last_idx >= 0:
                    return ""
            if not trimmed:
                break
        return text

    @classmethod
    def _extract_drugs(cls, *texts: str) -> List[str]:
        drugs: List[str] = []
        combined = " ".join(t for t in texts if t)
        if not combined:
            return drugs

        def _is_valid(name: str) -> bool:
            if not (2 <= len(name) <= 16):
                return False
            if any(bad in name for bad in _DRUG_NOISE_WORDS):
                return False
            if any(ch in name for ch in ("的", "与", "和", "或", "及")):
                return False
            return True

        # 1) 完整药品名（带剂型后缀）
        for match in DRUG_NAME_RE.finditer(combined):
            name = match.group(0).strip()
            # 去掉剂型后缀再裁剪前缀，之后拼回
            suffix = re.search(
                r"(?:肠溶|缓释|控释|分散|泡腾)?(?:片|胶囊|颗粒|口服液|注射液|喷雾剂|滴眼液|滴鼻液|软膏|乳膏|凝胶|栓|糖浆|丸|散)$",
                name,
            )
            suffix_text = suffix.group(0) if suffix else ""
            body = name[: len(name) - len(suffix_text)] if suffix_text else name
            body = cls._trim_drug_prefix(body)
            name = body + suffix_text
            # 带剂型的药名正文一般 2~6 个字；过短/过长都是误粘连
            if 2 <= len(body) <= 6 and _is_valid(name) and name not in drugs:
                drugs.append(name)

        # 2) 通用名片段（地平/普利/沙坦/他汀等）
        for match in DRUG_GENERIC_RE.finditer(combined):
            prefix, stem = match.group(1), match.group(2)
            prefix = cls._trim_drug_prefix(prefix)
            name = prefix + stem
            # 通用名一般「2 字前缀 + 词干」；沙坦类存在单字前缀（氯沙坦/缬沙坦）
            if (len(prefix) >= 2 or (stem == "沙坦" and len(prefix) == 1)) and _is_valid(name) and name not in drugs:
                drugs.append(name)

        # 3) 常见药物类别（用于高血压等以类别描述用药的疾病）
        for term in DRUG_CATEGORY_TERMS:
            if term in combined and term not in drugs:
                drugs.append(term)
        return drugs[:30]

    @staticmethod
    def _base_record(
        name: str,
        departments: List[str],
        source: str,
        url: str,
        slug: Optional[str] = None,
        dept_hint: Optional[str] = None,
        xywy_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not departments and dept_hint:
            departments = [dept_hint]
        return {
            "name": name,
            "description": "",
            "symptoms": [],
            "symptoms_text": "",
            "department": "、".join(departments),
            "departments": departments,
            "drugs": [],
            "treatment": "",
            "causes": "",
            "prevention": "",
            "examinations": "",
            "diet": "",
            "precautions": "",
            "source": source,
            "url": url,
            "slug": slug or "",
            "xywy_id": xywy_id or "",
            "crawled_at": _now_iso(),
        }

    def _parse_haodf_intro(
        self,
        html: str,
        url: str,
        slug: str,
        seed_name: Optional[str],
        dept_hint: Optional[str],
    ) -> Optional[Dict[str, Any]]:
        soup = BeautifulSoup(html, "html.parser")
        h1 = soup.find("h1")
        name = (h1.get_text(strip=True) if h1 else "") or (seed_name or "")
        if not name:
            return None

        departments = self._extract_departments(soup)
        if not departments and dept_hint:
            departments = [dept_hint]

        sections_div: Dict[str, Any] = {}
        sections_text: Dict[str, str] = {}
        for title_node in soup.find_all("h2", class_="l-c-title"):
            title = title_node.get_text(strip=True)
            div = title_node.find_next_sibling("div", class_="l-c-text")
            field = HAODF_SECTION_FIELDS.get(title)
            if div is not None and field and field not in sections_div:
                sections_div[field] = div
                sections_text[field] = _norm_text(div.get_text(" ", strip=True))

        record = self._base_record(
            name=name,
            departments=departments,
            source="haodf.com",
            url=url,
            slug=slug,
            dept_hint=dept_hint,
        )

        meta = soup.find("meta", attrs={"name": "description"})
        meta_desc = _norm_text(meta.get("content", "")) if meta else ""
        description = sections_text.get("description") or meta_desc.split("好大夫在线")[0].strip()
        if not description and not sections_text and not sections_div:
            # 非词条页（例如被重定向到首页 / 验证页）
            return None

        record["description"] = description
        record["causes"] = sections_text.get("causes", "")
        record["prevention"] = sections_text.get("prevention", "")
        record["examinations"] = sections_text.get("examinations", "")
        record["treatment"] = sections_text.get("treatment", "")
        record["diet"] = sections_text.get("diet", "")
        record["precautions"] = sections_text.get("precautions", "")
        record["symptoms_text"] = sections_text.get("symptoms_text", "")
        if "symptoms_text" in sections_div:
            record["symptoms"] = self._extract_symptoms(sections_div["symptoms_text"])
        record["drugs"] = self._extract_drugs(
            record["treatment"], record["description"], record["precautions"]
        )
        return record

    def _parse_haodf_main(
        self,
        html: str,
        url: str,
        slug: str,
        seed_name: Optional[str],
        dept_hint: Optional[str],
    ) -> Optional[Dict[str, Any]]:
        soup = BeautifulSoup(html, "html.parser")
        h1 = soup.find("h1")
        name = (h1.get_text(strip=True) if h1 else "") or (seed_name or "")
        if not name:
            return None

        departments = self._extract_departments(soup)
        meta = soup.find("meta", attrs={"name": "description"})
        meta_desc = _norm_text(meta.get("content", "")) if meta else ""
        description = meta_desc.split("好大夫在线")[0].strip()
        if not description and not departments:
            return None

        record = self._base_record(
            name=name,
            departments=departments,
            source="haodf.com",
            url=url,
            slug=slug,
            dept_hint=dept_hint,
        )
        record["description"] = description
        record["drugs"] = self._extract_drugs(description)
        return record

    # ------------------------------------------------------------------
    # 寻医问药网（补充源）
    # ------------------------------------------------------------------
    def crawl_xywy_detail(
        self, disease_id: str, seed_name: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        """爬取寻医问药网疾病详情（好大夫失败时的补充源）。"""
        url = XYWY_DETAIL_TEMPLATE.format(disease_id=disease_id)
        try:
            html = self._fetch(url, encoding="gb18030")
        except _RetryableError as exc:
            logger.warning("寻医问药详情页重试后仍失败 %s：%s", url, exc)
            return None
        if not html:
            return None
        return self._parse_xywy(html, url, disease_id, seed_name)

    @staticmethod
    def _xywy_value_after(lines: List[str], label: str, max_items: int = 8) -> List[str]:
        """从按行切分的页面文本中取「标签：」之后的若干行，遇到下一个标签停止。"""
        for idx, line in enumerate(lines):
            if line.startswith(label):
                tail = line[len(label):].lstrip("：: ")
                values = [tail] if tail else []
                for nxt in lines[idx + 1: idx + 1 + max_items]:
                    if nxt in ("更多>", "更多", "详情>"):
                        break
                    if nxt.endswith(("：", ":")):
                        break
                    values.append(nxt)
                return [v.strip() for v in values if v.strip()]
        return []

    def _parse_xywy(
        self,
        html: str,
        url: str,
        disease_id: str,
        seed_name: Optional[str],
    ) -> Optional[Dict[str, Any]]:
        soup = BeautifulSoup(html, "html.parser")
        title = soup.title.get_text(strip=True) if soup.title else ""
        name = title.split(",")[0].strip() if title else ""
        if not name or "404" in name:
            name = seed_name or ""
        if not name:
            return None

        text = soup.get_text("\n", strip=True)
        lines = [line.strip() for line in text.splitlines() if line.strip()]

        departments: List[str] = []
        for val in self._xywy_value_after(lines, "就诊科室", max_items=3):
            for part in re.split(r"[\s、,，]+", val):
                part = part.strip()
                if part and part not in departments:
                    departments.append(part)

        symptoms: List[str] = []
        for val in self._xywy_value_after(lines, "症状表现", max_items=12):
            for part in re.split(r"[\s、,，]+", val):
                part = part.strip()
                if 1 < len(part) <= 15 and part not in symptoms:
                    symptoms.append(part)

        treatment_parts = self._xywy_value_after(lines, "治疗方式", max_items=3)
        treatment = "、".join(treatment_parts)
        drugs = self._xywy_value_after(lines, "常用药品", max_items=6)
        drugs = [d for d in drugs if 1 < len(d) <= 20 and d not in ("更多>",)]

        meta = soup.find("meta", attrs={"name": "description"})
        description = _norm_text(meta.get("content", "")) if meta else ""
        if not description:
            m = re.search(rf"{re.escape(name)}简介\s*\n(.+?)(?:\n详情|\n疾病介绍|\n常识)", text, re.S)
            if m:
                description = _norm_text(m.group(1))

        record = self._base_record(
            name=name,
            departments=departments,
            source="xywy.com",
            url=url,
            xywy_id=disease_id,
        )
        record["description"] = description
        record["symptoms"] = symptoms
        record["treatment"] = treatment
        record["drugs"] = drugs or self._extract_drugs(treatment, description)
        return record

    # ------------------------------------------------------------------
    # 断点续爬（检查点 + 输出落盘）
    # ------------------------------------------------------------------
    @staticmethod
    def _record_key(record: Dict[str, Any]) -> str:
        if record.get("source") == "haodf.com" and record.get("slug"):
            return f"haodf:{record['slug']}"
        if record.get("source") == "xywy.com" and record.get("xywy_id"):
            return f"xywy:{record['xywy_id']}"
        return f"other:{record.get('name', '')}"

    def _load_state(self) -> None:
        DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
        if OUTPUT_FILE.exists():
            try:
                payload = json.loads(OUTPUT_FILE.read_text(encoding="utf-8"))
                self.diseases = list(payload.get("diseases", []))
                self._names = {d.get("name", "") for d in self.diseases if d.get("name")}
                for rec in self.diseases:
                    self.completed[self._record_key(rec)] = rec.get("source", "")
            except Exception as exc:  # noqa: BLE001
                logger.warning("读取已有输出文件失败，将忽略旧数据：%s", exc)
                self.diseases = []
                self._names = set()

        if CHECKPOINT_FILE.exists():
            try:
                ckpt = json.loads(CHECKPOINT_FILE.read_text(encoding="utf-8"))
                for key, source in (ckpt.get("completed") or {}).items():
                    self.completed.setdefault(key, source)
                self.failed = list(ckpt.get("failed") or [])
            except Exception as exc:  # noqa: BLE001
                logger.warning("读取断点文件失败，将重新开始：%s", exc)

    @staticmethod
    def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)

    def _save_output(self) -> None:
        DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
        source_counter = Counter(d.get("source", "unknown") for d in self.diseases)
        payload = {
            "metadata": {
                "total_diseases": len(self.diseases),
                "sources": dict(source_counter),
                "updated_at": _now_iso(),
            },
            "diseases": self.diseases,
        }
        self._atomic_write_json(OUTPUT_FILE, payload)

    def _save_checkpoint(self) -> None:
        DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
        payload = {
            "completed": self.completed,
            "failed": self.failed[-200:],
            "updated_at": _now_iso(),
        }
        self._atomic_write_json(CHECKPOINT_FILE, payload)

    # ------------------------------------------------------------------
    # 主流程
    # ------------------------------------------------------------------
    @staticmethod
    def _iter_seeds():
        for dept, items in PREDEFINED_DISEASES.items():
            for slug, name in items:
                yield dept, slug, name

    def run(
        self,
        max_diseases: int = DEFAULT_MAX_DISEASES,
        use_backup: bool = True,
        use_predefined: bool = True,
    ) -> Dict[str, Any]:
        """运行爬虫：好大夫主源 + 寻医问药补充源，支持断点续爬。"""
        self.use_backup = use_backup
        self._load_state()

        if use_predefined:
            seeds = list(self._iter_seeds())
        else:
            seeds = [(None, slug, None) for slug in self.crawl_haodf_list()]

        logger.info(
            "开始爬取：种子 %d 种，目标上限 %d 种，已有 %d 种（断点续爬：跳过已完成项）",
            len(seeds), max_diseases, len(self.diseases),
        )

        for dept, slug, name in seeds:
            if len(self.diseases) >= max_diseases:
                break
            key = f"haodf:{slug}"
            if key in self.completed:
                continue

            record = self.crawl_haodf_detail(slug, seed_name=name, dept_hint=dept)

            # 补充源：好大夫失败时用寻医问药网兜底
            if record is None and self.use_backup and name:
                xywy_id = XYWY_FALLBACK_SEEDS.get(name)
                if xywy_id:
                    logger.info("好大夫失败，使用寻医问药网补充：%s（id=%s）", name, xywy_id)
                    record = self.crawl_xywy_detail(xywy_id, seed_name=name)

            if record and record.get("name") and record["name"] not in self._names:
                self.diseases.append(record)
                self._names.add(record["name"])
                self.completed[key] = record.get("source", "")
                self._save_output()
                self._save_checkpoint()
                logger.info(
                    "[%d/%d] 爬取成功：%s（%s，科室：%s，症状 %d 个）",
                    len(self.diseases), max_diseases, record["name"],
                    record.get("source", ""), record.get("department", "") or "未知",
                    len(record.get("symptoms", [])),
                )
            elif record and record.get("name") in self._names:
                self.completed[key] = record.get("source", "")
                self._save_checkpoint()
                logger.info("跳过重复疾病：%s", record.get("name"))
            else:
                self.failed.append({
                    "key": key,
                    "slug": slug,
                    "name": name or "",
                    "time": _now_iso(),
                })
                self._save_checkpoint()
                logger.warning("爬取失败：%s（slug=%s）", name or "?", slug)

        self._save_output()
        self._save_checkpoint()
        return self.summarize()

    def summarize(self) -> Dict[str, Any]:
        """汇总爬取结果统计。"""
        source_counter = Counter(d.get("source", "unknown") for d in self.diseases)
        dept_counter = Counter(
            dept for d in self.diseases for dept in (d.get("departments") or [d.get("department") or "未知"])
        )
        total = len(self.diseases)

        def cover(field: str) -> str:
            hit = sum(1 for d in self.diseases if d.get(field))
            pct = (hit / total * 100) if total else 0.0
            return f"{hit}/{total} ({pct:.1f}%)"

        stats = {
            "total": total,
            "by_source": dict(source_counter),
            "by_department": dict(dept_counter.most_common()),
            "coverage": {
                "description": cover("description"),
                "symptoms": cover("symptoms"),
                "department": cover("departments"),
                "drugs": cover("drugs"),
                "treatment": cover("treatment"),
            },
            "failed_count": len(self.failed),
            "output": str(OUTPUT_FILE),
            "checkpoint": str(CHECKPOINT_FILE),
        }
        return stats


def main(argv: Optional[List[str]] = None) -> int:
    # Windows 控制台默认 GBK，统一改 UTF-8 防止中文/符号输出异常
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    parser = argparse.ArgumentParser(description="智慧问诊Agent系统 - 医疗网站爬虫")
    parser.add_argument(
        "--max", type=int, default=DEFAULT_MAX_DISEASES,
        help=f"目标累计疾病数量（默认 {DEFAULT_MAX_DISEASES}）",
    )
    parser.add_argument("--reset", action="store_true", help="清空已有输出与断点后重新爬取")
    parser.add_argument("--no-backup", action="store_true", help="不使用寻医问药网作为补充源")
    args = parser.parse_args(argv)

    if args.reset:
        for path in (OUTPUT_FILE, CHECKPOINT_FILE):
            if path.exists():
                path.unlink()
                logger.info("已删除：%s", path)

    crawler = MedicalCrawler(use_backup=not args.no_backup)
    try:
        stats = crawler.run(max_diseases=args.max, use_backup=not args.no_backup, use_predefined=True)
    except KeyboardInterrupt:
        logger.warning("用户中断，保存断点（重新运行可继续）…")
        crawler._save_output()
        crawler._save_checkpoint()
        return 130

    print("\n" + "=" * 60)
    print("爬取结果统计")
    print("=" * 60)
    print(f"疾病总数：{stats['total']}")
    print(f"数据来源：{stats['by_source']}")
    print(f"失败数量：{stats['failed_count']}")
    print("字段覆盖：")
    for field, desc in stats["coverage"].items():
        print(f"  - {field}: {desc}")
    print("科室分布（Top 15）：")
    for dept, cnt in list(stats["by_department"].items())[:15]:
        print(f"  - {dept}: {cnt}")
    print(f"输出文件：{stats['output']}")
    print(f"断点文件：{stats['checkpoint']}")
    print("=" * 60)

    logger.info("爬取结束：%s", json.dumps(stats, ensure_ascii=False))
    return 0 if stats["total"] > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
