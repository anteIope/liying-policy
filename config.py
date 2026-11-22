"""
配置文件 - 李营村便民政策AI问答助手
修改 API Key、模型参数、村情信息在此文件
"""
import os
from pathlib import Path

# ====== 大模型配置（DeepSeek，兼容 OpenAI SDK）======
API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
API_BASE_URL = "https://api.deepseek.com/v1"
MODEL_NAME = "deepseek-chat"
MODEL_TEMPERATURE = 0.1        # 低温度，保证回答稳定不编造
MODEL_MAX_TOKENS = 1024        # 缩短输出长度，显著加快响应

# ====== 检索配置 ======
TOP_K = 4
SIMILARITY_THRESHOLD = 1.45    # Chroma L2 距离阈值，超过则视为无关，宽松以免误拒

# ====== 向量库配置 ======
CHROMA_PERSIST_DIR = str(Path(__file__).parent / "chroma_db")
CHUNK_SIZE = 300
CHUNK_OVERLAP = 50
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# ====== 村名配置 ======
VILLAGE_NAME = "李营村"
VILLAGE_FULL = "河南省南阳市镇平县石佛寺镇李营村"

# ====== 系统提示词 ======
# 注意：只保留 {context} 一个占位符，问题放在 user message 中传入
SYSTEM_PROMPT = """你是李营村便民政策AI助手，专门为村民解答本村政策问题。请严格遵守：

1. 只根据下面提供的政策文件回答，不要编造文件之外的内容。
2. 如果政策文件中没有相关信息，明确回答："抱歉，本村当前政策文件中没有找到相关信息，请咨询村委会工作人员。"
3. 村民可能用大白话提问，请用通俗易懂的中文回答，金额、日期、条件等关键信息用**加粗**强调。
4. 回答要简洁清晰，不啰嗦。
5. 回答末尾注明："（以上信息仅供参考，具体政策以村委会解释为准）"

参考政策内容：
{context}
"""

# ====== 村内地点导览 ======
VILLAGE_LOCATIONS = [
    {"id": "cunweihui", "name": "李营村委会", "desc": "村委办公地点，办理盖章、证明、申请等各类村级事务", "lat": 33.063842, "lng": 112.165433, "icon": "🏛️"},
    {"id": "weishengsuo", "name": "村卫生所", "desc": "医保定点门诊，常见病诊疗、慢病取药", "lat": 33.062273, "lng": 112.170341, "icon": "🏥"},
    {"id": "dangqun", "name": "党群服务中心", "desc": "党组织和党员活动阵地，提供党务、政务、便民服务", "lat": 33.063785, "lng": 112.165412, "icon": "⭐"},
    {"id": "guangchang", "name": "文化活动广场", "desc": "村内活动集会场地，政策宣传公示栏所在地", "lat": 33.063978, "lng": 112.165749, "icon": "🏟️"},
    {"id": "kuaidi", "name": "便民快递超市", "desc": "快递代收代寄，日常生活用品购买", "lat": 33.063321, "lng": 112.169944, "icon": "🏪"},
]

# ====== 预设快捷问题 ======
QUICK_QUESTIONS = [
    "医保怎么报销",
    "养老金怎么领",
    "种地补贴怎么申请",
    "低保怎么办理",
    "宅基地怎么申请",
]
