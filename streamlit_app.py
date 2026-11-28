"""
李营村便民政策AI问答助手 - Streamlit 网页版
基于 RAG（检索增强生成）技术，修复版：
1. 流式输出 + 会话缓存，显著加快响应
2. 去掉脆弱的关键词白名单，改为语义相似度判断，任何问题都能正常提问
3. 恢复 3D 高德交互地图（搜索/标记/导航），修复容器尺寸适配
4. 标签栏三等分居中；提问后自动滚动到最新回复
"""
import os
import glob
import logging
from pathlib import Path
from urllib.parse import quote

import streamlit as st

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from openai import OpenAI, AuthenticationError, BadRequestError, RateLimitError, APITimeoutError

# ====== 密钥：优先 Streamlit Cloud secrets，其次环境变量 ======
try:
    if "DEEPSEEK_API_KEY" in st.secrets:
        os.environ["DEEPSEEK_API_KEY"] = st.secrets["DEEPSEEK_API_KEY"]
except Exception:
    pass

from config import *

# ====== 高德地图 Key：优先 secrets，其次环境变量，最后用项目原有 Key 保证 demo 可显示 ======
DEFAULT_AMAP_KEY = "7737390acdd3346faa50a63dfb1b7a41"
try:
    AMAP_KEY = st.secrets.get("AMAP_KEY", "") or os.getenv("AMAP_KEY", "") or DEFAULT_AMAP_KEY
except Exception:
    AMAP_KEY = os.getenv("AMAP_KEY", "") or DEFAULT_AMAP_KEY

# ====== 导航引导层（微信内无法唤起 App，改为复制 + 提示浏览器打开）======
# 普通字符串（非 f-string）：内部 JS 花括号原样保留，插入到 f-string 时不再被解析
NAV_GUIDE_BLOCK = r"""
<div id="navguide" style="display:none;position:fixed;inset:0;z-index:2147483647;background:rgba(0,0,0,.6);align-items:center;justify-content:center;padding:18px;font-family:sans-serif;">
  <div style="background:#fff;border-radius:16px;padding:20px;max-width:340px;width:100%;box-shadow:0 8px 30px rgba(0,0,0,.3);">
    <div style="font-size:18px;font-weight:700;color:#1a73e8;margin-bottom:10px;">📍 在浏览器中打开导航</div>
    <div style="font-size:14px;color:#444;line-height:1.7;margin-bottom:12px;">微信内无法直接打开高德地图。请<b>复制导航链接</b>，再点微信右上角 <b>· · ·</b> → <b>在浏览器中打开</b>，粘贴链接即可导航。</div>
    <input id="navguide-url" readonly style="width:100%;box-sizing:border-box;border:1px solid #ddd;border-radius:8px;padding:9px;font-size:12px;color:#555;margin-bottom:12px;" />
    <div style="display:flex;gap:10px;">
      <button id="navguide-copy" style="flex:1;padding:11px;background:#1a73e8;color:#fff;border:none;border-radius:22px;font-size:15px;font-weight:600;cursor:pointer;">复制导航链接</button>
      <button id="navguide-close" style="padding:11px 18px;background:#eee;color:#555;border:none;border-radius:22px;font-size:15px;cursor:pointer;">关闭</button>
    </div>
  </div>
</div>
<script>
(function(){
  var uv = navigator.userAgent || '';
  var isWx = /MicroMessenger/i.test(uv);
  var ov = document.getElementById('navguide');
  var inp = document.getElementById('navguide-url');
  var copyBtn = document.getElementById('navguide-copy');
  var closeBtn = document.getElementById('navguide-close');
  function fallbackCopy(){
    try { inp.select(); inp.setSelectionRange(0, 99999); document.execCommand('copy'); copyBtn.textContent='✅ 已复制'; }
    catch(e){ copyBtn.textContent='请长按上方链接复制'; }
  }
  if (copyBtn) copyBtn.addEventListener('click', function(){
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(inp.value).then(function(){copyBtn.textContent='✅ 已复制';}, fallbackCopy);
    } else { fallbackCopy(); }
  });
  if (closeBtn) closeBtn.addEventListener('click', function(){ ov.style.display='none'; });
  if (ov) ov.addEventListener('click', function(e){ if(e.target===ov) ov.style.display='none'; });
  window.__openNav = function(url){
    if(!isWx || !ov || !inp){ window.open(url,'_blank'); return; }
    inp.value = url;
    ov.style.display='flex';
  };
})();
</script>
"""

# ====== 页面配置 ======
st.set_page_config(
    page_title=f"{VILLAGE_NAME}便民政策AI助手",
    page_icon="🏘️",
    layout="centered",
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).parent
CHROMA_PERSIST_DIR = str(Path(__file__).parent / "chroma_db")
POLICIES_DIR = Path(__file__).parent / "policies"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", force=True)
logger = logging.getLogger(__name__)


# ====================================================================
#  缓存资源
# ====================================================================

@st.cache_resource(show_spinner=False)
def get_embeddings():
    """本地 Embedding 模型，只加载一次"""
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


@st.cache_resource(show_spinner=False)
def get_vectorstore():
    """加载或构建向量库，只执行一次"""
    embeddings = get_embeddings()
    if os.path.exists(os.path.join(CHROMA_PERSIST_DIR, "chroma.sqlite3")):
        try:
            vs = Chroma(persist_directory=CHROMA_PERSIST_DIR, embedding_function=embeddings)
            logger.info("向量库加载成功")
            return vs
        except Exception as e:
            logger.warning(f"加载已有向量库失败，将重建: {e}")
    docs = load_policy_documents()
    chunks = split_documents(docs)
    if not chunks:
        logger.warning("没有加载到任何政策文档！")
        return None
    try:
        vs = Chroma.from_documents(documents=chunks, embedding=embeddings, persist_directory=CHROMA_PERSIST_DIR)
        logger.info(f"向量库构建完成，共 {len(chunks)} 个文本块")
        return vs
    except Exception as e:
        logger.error(f"构建向量库失败: {e}")
        return None


def load_policy_documents():
    docs = []
    for ext in ["*.txt", "*.md"]:
        for filepath in glob.glob(str(POLICIES_DIR / "**" / ext), recursive=True):
            try:
                docs.extend(TextLoader(filepath, encoding="utf-8").load())
            except Exception as e:
                logger.warning(f"加载文件失败 {filepath}: {e}")
    return docs


def split_documents(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", "。", "，", " ", ""],
    )
    return splitter.split_documents(docs)


def rebuild_vectorstore():
    st.cache_resource.clear()


# ====================================================================
#  检索 + 生成（修复核心）
# ====================================================================

@st.cache_data(show_spinner=False, ttl=3600)
def cached_retrieve(question):
    """相同问题一小时内直接复用检索结果，减少等待。
    返回 (context, sources)，无相关内容时返回空字符串。"""
    vs = get_vectorstore()
    if vs is None:
        return "", []
    try:
        # 用带分数的检索，按距离阈值判断是否相关
        results = vs.similarity_search_with_score(question, k=TOP_K)
    except Exception as e:
        logger.error(f"检索失败: {e}")
        return "", []
    useful = [(doc, score) for doc, score in results if score <= SIMILARITY_THRESHOLD]
    if not useful:
        return "", []
    docs = [doc for doc, _ in useful]
    context = "\n\n".join(d.page_content for d in docs)
    sources = sorted(set(
        d.metadata.get("source", "未知文件").replace("\\", "/").split("/")[-1]
        for d in docs if d.metadata.get("source")
    ))
    return context, sources


def call_llm_stream(system_prompt, user_message):
    """流式调用大模型，边生成边输出，显著改善等待体验"""
    api_key = os.environ.get("DEEPSEEK_API_KEY", "")
    if not api_key:
        yield "⚠️ API Key 未配置，请在 Streamlit Cloud 设置 DEEPSEEK_API_KEY"
        return
    try:
        client = OpenAI(api_key=api_key, base_url=API_BASE_URL)
        stream = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            temperature=MODEL_TEMPERATURE,
            max_tokens=MODEL_MAX_TOKENS,
            top_p=0.9,
            stream=True,
        )
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
    except AuthenticationError:
        yield "⚠️ API Key 认证失败，请检查配置。"
    except (BadRequestError, RateLimitError) as e:
        yield f"⚠️ 请求异常：{str(e)[:100]}"
    except APITimeoutError:
        yield "⚠️ 请求超时，请稍后重试。"
    except Exception as e:
        logger.error(f"调用大模型失败: {e}")
        yield "⚠️ 服务暂时不可用，请稍后重试。"


def get_history_text(max_pairs=3):
    lines = []
    count = 0
    for msg in reversed(st.session_state.messages):
        if count >= max_pairs:
            break
        if msg["role"] in ("user", "assistant"):
            label = "村民" if msg["role"] == "user" else "助手"
            lines.insert(0, f"{label}: {msg['content']}")
            if msg["role"] == "assistant":
                count += 1
    return "\n".join(lines)


# ====================================================================
#  会话状态
# ====================================================================

if "messages" not in st.session_state:
    st.session_state.messages = [{
        "role": "assistant",
        "content": (f"您好！我是 **{VILLAGE_NAME}便民政策AI助手**，您可以问我关于 "
                    "**医保、养老、种地补贴、低保、宅基地** 等政策问题，"
                    "我会根据咱村的政策文件为您解答！"),
    }]


# ====================================================================
#  顶部标题
# ====================================================================

st.markdown(f"""
<div style="text-align:center;padding:16px 16px 12px;
     background:linear-gradient(135deg,#1a73e8,#1557b0);color:white;
     border-radius:12px;margin-bottom:16px;">
  <h1 style="margin:0;font-size:28px;letter-spacing:2px;">🏘️ {VILLAGE_NAME}便民政策AI助手</h1>
  <p style="margin:4px 0 0;font-size:14px;opacity:0.85;">{VILLAGE_FULL} · 大学生社会实践项目</p>
</div>
""", unsafe_allow_html=True)

# ====== 标签栏样式：三等分 + 文字居中 ======
st.markdown("""
<style>
  /* tab 列表平均分成三份 */
  .stTabs [data-baseweb="tab-list"] {
    display: flex;
    width: 100%;
  }
  .stTabs [data-baseweb="tab-list"] > button,
  .stTabs [role="tab"] {
    flex: 1 1 0;
    display: flex;
    justify-content: center;
    align-items: center;
    text-align: center;
    padding: 10px 4px;
  }
  .stTabs [data-baseweb="tab"] p {
    text-align: center;
    width: 100%;
    margin: 0;
  }
</style>
""", unsafe_allow_html=True)

tab_intro, tab_qa, tab_map = st.tabs(["🏘️ 李营村简介", "💬 政策问答", "🗺️ 村地图导览"])

# ====================================================================
#  标签页1: 村简介
# ====================================================================
with tab_intro:
    st.markdown(f"""
    <div style="background:linear-gradient(135deg,#1a73e8,#1557b0);color:white;
         border-radius:14px;padding:24px 20px;margin-bottom:16px;text-align:center;">
      <h1 style="margin:0;font-size:30px;letter-spacing:3px;">🏘️ {VILLAGE_NAME}</h1>
      <p style="margin:8px 0 0;font-size:16px;opacity:0.9;">
        河南省南阳市镇平县石佛寺镇 · 玉雕之乡 · 五星创建示范村</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("##### 📊 村情概览")
    kpi_cols = st.columns(5)
    for i, (icon, label, value) in enumerate([
        ("👥", "总人口", "6,124人"), ("🏠", "村民小组", "11个"), ("⭐", "党员", "60人"),
        ("👔", "两委干部", "7人"), ("🌾", "自然村", "1个"),
    ]):
        with kpi_cols[i]:
            st.markdown(f"""
            <div style="text-align:center;padding:14px 6px;background:white;border-radius:12px;
                 box-shadow:0 2px 8px rgba(0,0,0,0.06);">
              <div style="font-size:28px;line-height:1.2;">{icon}</div>
              <div style="font-size:13px;color:#888;margin:4px 0 2px;">{label}</div>
              <div style="font-size:18px;font-weight:700;color:#222;">{value}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("##### 📍 位置与概况")
    col_loc, col_desc = st.columns([1, 2])
    with col_loc:
        st.info("**位置**\n\n镇平县石佛寺镇\n南1公里处·紧邻主镇区")
    with col_desc:
        st.markdown(f"""{VILLAGE_NAME}地处石佛寺镇南1公里处，紧邻主镇区。近年来，村「两委」在县委县政府、
        镇党委、政府的领导支持下，积极探索乡村治理新模式，以「五星」支部创建为牵引，在基层治理、
        项目建设、民生改善等方面走出了一条适合本村良性发展的新路子。""")

    st.markdown("---")
    st.markdown("##### ✨ 五大亮点")
    for title, desc in [
        ("⭐ 党建引领", "锻造过硬干部队伍，培育3名年轻大学生作为后备力量，打造肯吃苦、能干事的过硬队伍。"),
        ("🏛️ 乡里中心", "高标准打造占地6000㎡的党群服务中心，集乡村治理、便民服务、文化娱乐、就业创业于一体。"),
        ("💼 产业富民", "成立劳务输出合作社和专业机械合作社，提供就业岗位90多个，村办玉雕厂已投入量产。"),
        ("🌳 环境整治", "维修生产道路4000米，安装太阳能路灯136盏，种植绿植3800㎡，村容村貌焕然一新。"),
        ("🤝 基层治理", "划分4个四级网格、21个五级网格，累计走访群众300余户，化解矛盾纠纷60余起。"),
    ]:
        st.markdown(f"""
        <div style="background:white;border-radius:12px;padding:16px 18px;margin-bottom:10px;
             box-shadow:0 1px 6px rgba(0,0,0,0.06);border-left:4px solid #1a73e8;">
          <div style="font-size:17px;font-weight:700;color:#1a73e8;margin-bottom:4px;">{title}</div>
          <div style="font-size:14px;color:#555;line-height:1.7;">{desc}</div>
        </div>
        """, unsafe_allow_html=True)

# ====================================================================
#  标签页2: 政策问答（修复：流式输出 + 语义判断）
# ====================================================================
with tab_qa:
    st.markdown("##### 📌 常见问题快速提问")
    qq_cols = st.columns(len(QUICK_QUESTIONS))
    for i, q in enumerate(QUICK_QUESTIONS):
        if qq_cols[i].button(q, key=f"qq_{i}", use_container_width=True):
            st.session_state["user_input"] = q
            st.rerun()

    # 辅助控件放在输入栏之前，避免把固定输入栏顶下去
    if st.session_state.messages and st.button("🗑️ 清空对话", type="secondary", use_container_width=True):
        st.session_state.messages = [{"role": "assistant", "content": "对话已清空，有什么政策问题尽管问我！"}]
        st.cache_data.clear()
        st.rerun()

    with st.expander("📂 政策文件管理（村委使用）"):
        uploaded_files = st.file_uploader("选择 .txt 或 .md 文件上传", type=["txt", "md"],
                                          accept_multiple_files=True, key="policy_uploader")
        if uploaded_files:
            POLICIES_DIR.mkdir(exist_ok=True)
            n = 0
            for f in uploaded_files:
                (POLICIES_DIR / f.name).write_bytes(f.getvalue())
                n += 1
            rebuild_vectorstore()
            st.cache_data.clear()
            st.success(f"✅ 成功上传 {n} 个文件，知识库将在下次提问时更新！")
        if POLICIES_DIR.exists():
            files = sorted(POLICIES_DIR.glob("*.txt")) + sorted(POLICIES_DIR.glob("*.md"))
            if files:
                st.markdown("**📄 已有政策文件：** " + ", ".join(f"`{f.name}`" for f in files))
            else:
                st.info("📭 暂无政策文件")

    # 对话区：独立滚动容器；输入栏 st.chat_input 在容器之外，始终固定在底部
    chat_container = st.container(height=520)
    with chat_container:
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg.get("sources"):
                    st.info(f"📄 **参考文件：** {'、'.join(msg['sources'])}")

    if prompt := st.chat_input("输入您的问题，如：医保怎么报销？", key="user_input"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        # 本轮消息也渲染进同一个滚动容器，保持对话连贯
        with chat_container:
            with st.chat_message("user"):
                st.markdown(prompt)
            with st.chat_message("assistant"):
                with st.status("🔍 正在查询政策文件...", expanded=False) as status:
                    context, sources = cached_retrieve(prompt)
                    status.update(label="📚 检索完成，正在生成回答", state="complete")
                if context:
                    history = get_history_text()
                    user_message = f"对话历史：\n{history}\n\n村民问题：{prompt}" if history else prompt
                    system_prompt = SYSTEM_PROMPT.format(context=context)
                    answer = st.write_stream(call_llm_stream(system_prompt, user_message))
                    answer = answer.strip() if answer else "抱歉，暂时无法生成回答，请稍后重试。"
                else:
                    answer = "抱歉，本村当前政策文件中没有找到相关信息，请咨询村委会工作人员。"
                    st.markdown(answer)
                if sources:
                    st.info(f"📄 **参考文件：** {'、'.join(sources)}")
        st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})

    # 自适应高度（视口-200px）+ 新消息后滚到对话区底部
    st.components.v1.html(
        """
        <script>
        (function () {
          function apply() {
            var w = window;
            for (var i = 0; i < 4 && w; i++) {
              try { if (w.document && w.document.querySelector('[data-testid="stChatMessage"]')) break; } catch (e) {}
              w = w.parent;
              if (!w) return false;
            }
            var doc = w.document;
            var msgs = doc.querySelectorAll('[data-testid="stChatMessage"]');
            if (!msgs.length) return false;
            var el = msgs[msgs.length - 1];
            while (el && el !== doc.body) {
              var oy = '';
              try { oy = w.getComputedStyle(el).overflowY; } catch (e) {}
              if (oy === 'auto' || oy === 'scroll') {
                var vh = w.innerHeight || 800;
                el.style.setProperty('height', Math.max(280, vh - 200) + 'px', 'important');
                el.scrollTop = el.scrollHeight;
                return true;
              }
              el = el.parentElement;
            }
            return false;
          }
          var n = 0, timer = setInterval(function () {
            if (apply() || ++n > 25) clearInterval(timer);
          }, 120);
        })();
        </script>
        """,
        height=0,
    )

# ====================================================================
#  标签页3: 地图导览（修复：静态图 + URI 导航，不用 iframe）
# ====================================================================
with tab_map:
    st.markdown(f"""
    <div style="background:white;border-radius:14px;padding:20px;margin-bottom:15px;
         box-shadow:0 2px 12px rgba(0,0,0,0.08);">
      <h2 style="font-size:24px;color:#1a73e8;margin-bottom:8px;">🗺️ {VILLAGE_NAME}地图导览</h2>
      <p style="font-size:16px;color:#666;line-height:1.6;">
        点击下方"导航到这里"按钮，即可打开高德地图导航至目的地。
      </p>
    </div>
    """, unsafe_allow_html=True)

    center_lng, center_lat = 112.1674, 33.0634

    # ----- 3D 高德交互地图（搜索 / 标记 / 信息窗 / 导航）-----
    map_html = f"""
    <!DOCTYPE html>
    <html><head>
    <meta name="viewport" content="width=device-width,initial-scale=1.0,maximum-scale=1.0,user-scalable=no">
    <style>
      *{{margin:0;padding:0;box-sizing:border-box;}}
      html,body{{width:100%;height:100%;background:transparent;font-family:sans-serif;}}
      #map_container{{width:100%;height:100%;border-radius:14px;overflow:hidden;background:#e8e4dc;}}
    </style>
    </head><body>
    <div id="search_box" style="position:absolute;top:12px;left:12px;right:12px;z-index:999;
         display:flex;gap:6px;background:rgba(255,255,255,0.95);padding:6px 6px 6px 14px;
         border-radius:24px;box-shadow:0 2px 10px rgba(0,0,0,0.15);backdrop-filter:blur(4px);">
      <span style="font-size:18px;line-height:36px;">🔍</span>
      <input id="search_input" type="text" placeholder="搜索目的地，如：村委会、卫生所..."
             style="flex:1;border:none;outline:none;font-size:16px;background:transparent;
                    padding:6px 0;line-height:24px;">
      <button id="search_btn" style="background:#1a73e8;color:#fff;border:none;
             padding:8px 22px;border-radius:20px;font-size:15px;font-weight:600;cursor:pointer;
             white-space:nowrap;">搜索</button>
    </div>
    <div id="map_container" style="width:100%;height:100%;border-radius:14px;overflow:hidden;background:#e8e4dc;"></div>
    <div id="map_error" style="display:none;position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);text-align:center;color:#666;font-size:14px;padding:20px;z-index:999;">
      ⚠️ 地图加载失败，请检查网络连接</div>
    <script src="https://webapi.amap.com/maps?v=2.0&key={AMAP_KEY}"></script>
    <script>
    (function() {{
        var errorDiv = document.getElementById('map_error');
        function tryInit() {{
            // 地图位于第3个标签页，未激活时容器隐藏(offsetHeight=0)。
            // 此处不报错、不放弃，返回 false 让外层持续轮询，等标签页激活后再初始化。
            if (typeof AMap === 'undefined') return false;
            var container = document.getElementById('map_container');
            if (!container || container.offsetHeight < 10) return false;
            try {{
                var locs = [
                    {{"name":"李营村委会","desc":"村委办公地点，办理盖章、证明、申请等各类村级事务","lat":33.063842,"lng":112.165433,"icon":"🏛️"}},
                    {{"name":"村卫生所","desc":"医保定点门诊，常见病诊疗、慢病取药","lat":33.062273,"lng":112.170341,"icon":"🏥"}},
                    {{"name":"党群服务中心","desc":"党组织和党员活动阵地，提供党务、政务、便民服务","lat":33.063785,"lng":112.165412,"icon":"⭐"}},
                    {{"name":"文化活动广场","desc":"村内活动集会场地，政策宣传公示栏所在地","lat":33.063978,"lng":112.165749,"icon":"🏟️"}},
                    {{"name":"便民快递超市","desc":"快递代收代寄，日常生活用品购买","lat":33.063321,"lng":112.169944,"icon":"🏪"}},
                ];
                var map = new AMap.Map('map_container', {{
                    zoom: 16,
                    center: [{center_lng}, {center_lat}],
                    viewMode: '3D',
                    pitch: 55,
                    rotation: -15,
                    showIndoorMap: false,
                }});
                AMap.plugin(['AMap.ToolBar', 'AMap.Scale', 'AMap.Geolocation'], function() {{
                    map.addControl(new AMap.ToolBar({{position:'RT'}}));
                    map.addControl(new AMap.Scale());
                    var geolocation = new AMap.Geolocation({{
                        enableHighAccuracy: true,
                        timeout: 10000,
                        buttonPosition: 'RB',
                        showButton: true,
                        buttonOffset: new AMap.Pixel(10, 20),
                        zoomToAccuracy: true,
                    }});
                    map.addControl(geolocation);
                }});
                locs.forEach(function(loc) {{
                    var marker = new AMap.Marker({{
                        position: [loc.lng, loc.lat],
                        title: loc.name,
                        label: {{
                            content: '<div style="background:#1a73e8;color:#fff;padding:3px 10px;border-radius:12px;font-size:12px;font-weight:600;white-space:nowrap;box-shadow:0 1px 4px rgba(0,0,0,0.2);">'+loc.name+'</div>',
                            direction: 'top',
                            offset: new AMap.Pixel(0, -6),
                        }},
                    }});
                    marker.on('click', function() {{
                        // 不带 callnative：浏览器打开时可唤起高德 App；微信内由引导层接管
                        var navUrl = 'https://uri.amap.com/navigation?from={center_lng},{center_lat},'+encodeURIComponent('{VILLAGE_NAME}')+'&to='+loc.lng+','+loc.lat+','+encodeURIComponent(loc.name)+'&mode=car&coordinate=gaode&src=liying';
                        var info = new AMap.InfoWindow({{
                            content: '<div style="padding:10px;font-size:14px;line-height:1.6;max-width:220px;">'+
                                '<div style="font-size:18px;font-weight:700;color:#222;margin-bottom:4px;">'+loc.name+'</div>'+
                                '<div style="color:#666;font-size:13px;margin-bottom:10px;">'+loc.desc+'</div>'+
                                '<a href="javascript:void(0)" onclick="__openNav(\\''+navUrl+'\\')" style="display:inline-block;padding:8px 20px;background:#1a73e8;color:#fff;border-radius:20px;text-decoration:none;font-size:14px;font-weight:600;cursor:pointer;">📍 导航到这里</a>'+
                                '</div>',
                            offset: new AMap.Pixel(0, -28),
                        }});
                        info.open(map, marker.getPosition());
                    }});
                    map.add(marker);
                }});
                // 容器尺寸就绪后强制重绘，修复 iframe 内高度异常
                function resizeMap() {{ try {{ map.resize(); }} catch (e) {{}} }}
                setTimeout(resizeMap, 100);
                setTimeout(resizeMap, 800);
                window.addEventListener("resize", resizeMap);
                // 搜索功能
                var searchInput = document.getElementById('search_input');
                var searchBtn = document.getElementById('search_btn');
                function doSearch() {{
                    var keyword = searchInput.value.trim();
                    if (!keyword) return;
                    var matched = null;
                    for (var i = 0; i < locs.length; i++) {{
                        if (locs[i].name.indexOf(keyword) > -1 || locs[i].desc.indexOf(keyword) > -1) {{
                            matched = locs[i];
                            break;
                        }}
                    }}
                    if (matched) {{
                        map.setCenter([matched.lng, matched.lat]);
                        map.setZoom(18);
                        return;
                    }}
                    // 全国范围兴趣点搜索：PlaceSearch 直接全国搜（city='全国'），不先用 Geocoder 推断城市
                    // 高德 PlaceSearch 在 city='全国' 时按关键词全国检索，能搜到外地地点
                    AMap.plugin(['AMap.PlaceSearch', 'AMap.Geocoder'], function() {{
                        var placeSearch = new AMap.PlaceSearch({{city: '全国', pageSize: 5, extensions: 'base'}});
                        placeSearch.search(keyword, function(st, rs) {{
                            var pois = (rs && rs.poiList && rs.poiList.pois) || [];
                            if (st === 'complete' && pois.length) {{
                                var poi = pois[0];
                                map.setCenter(poi.location);
                                map.setZoom(16);
                                map.add(new AMap.Marker({{position: poi.location, title: poi.name}}));
                                var navU = 'https://uri.amap.com/navigation?from={center_lng},{center_lat},'+encodeURIComponent('{VILLAGE_NAME}')+'&to='+poi.location.lng+','+poi.location.lat+','+encodeURIComponent(poi.name)+'&mode=car&coordinate=gaode&src=liying';
                                var info = new AMap.InfoWindow({{
                                    content: '<div style="padding:10px;font-size:14px;line-height:1.6;max-width:220px;">'+
                                        '<div style="font-size:16px;font-weight:700;color:#222;margin-bottom:4px;">'+poi.name+'</div>'+
                                        '<div style="color:#666;font-size:12px;margin-bottom:10px;">'+(poi.address||'')+'</div>'+
                                        '<a href="javascript:void(0)" onclick="__openNav(\\''+navU+'\\')" style="display:inline-block;padding:8px 20px;background:#1a73e8;color:#fff;border-radius:20px;text-decoration:none;font-size:14px;font-weight:600;">📍 导航到这里</a>'+
                                        '</div>',
                                    offset: new AMap.Pixel(0, -28),
                                }});
                                info.open(map, poi.location);
                            }} else {{
                                // POI 无结果时回退地理编码（可搜行政区/街道/门牌等）
                                var geocoder = new AMap.Geocoder({{}});
                                geocoder.getLocation(keyword, function(gs, gr) {{
                                    if (gs === 'complete' && gr.geocodes.length) {{
                                        var lnglat = gr.geocodes[0].getLocation();
                                        map.setCenter(lnglat);
                                        map.setZoom(16);
                                        map.add(new AMap.Marker({{position: lnglat, title: keyword}}));
                                    }} else {{
                                        alert('未找到 "'+keyword+'" 相关位置，试试更具体的名称');
                                    }}
                                }});
                            }}
                        }});
                    }});
                }}
                searchBtn.addEventListener('click', doSearch);
                searchInput.addEventListener('keydown', function(e) {{ if(e.keyCode===13) doSearch(); }});
                return true;
            }} catch(e) {{
                errorDiv.textContent = '地图加载失败: ' + (e.message || '未知错误');
                errorDiv.style.display = 'block';
                return true;
            }}
        }}
        // 持续轮询：地图 tab 未激活时容器隐藏，等它可见（offsetHeight>=10）再初始化。
        // 初始化成功后 clearInterval 停止；不再 5 秒放弃，避免点开 tab 时早已失败。
        var mapTimer = setInterval(function() {{
            if (tryInit()) {{ clearInterval(mapTimer); }}
        }}, 200);
    }})();
    </script>
    {NAV_GUIDE_BLOCK}
    </body></html>
    """
    st.components.v1.html(map_html, height=510)

    st.markdown("##### 📍 村内地点")
    # 卡片放进组件渲染：st.markdown 注入的 <script> 会被 sanitize 不执行，
    # 用 components.html 才能在卡片 iframe 内注入引导层脚本
    cards_html = '<div style="display:grid;grid-template-columns:repeat(2,1fr);gap:12px;font-family:sans-serif;">'
    for loc in VILLAGE_LOCATIONS:
        nav_url = (f"https://uri.amap.com/navigation?from={center_lng},{center_lat},{quote(VILLAGE_NAME, safe='')}"
                   f"&to={loc['lng']},{loc['lat']},{quote(loc['name'], safe='')}&mode=car&coordinate=gaode&src=liying")
        cards_html += (
            '<div style="background:white;border-radius:14px;padding:16px;box-shadow:0 2px 10px rgba(0,0,0,0.08);">'
            f'<div style="font-size:36px;margin-bottom:6px;">{loc.get("icon", "📍")}</div>'
            f'<div style="font-size:20px;font-weight:700;color:#222;margin-bottom:4px;">{loc["name"]}</div>'
            f'<div style="font-size:14px;color:#666;line-height:1.6;margin-bottom:10px;">{loc["desc"]}</div>'
            f'<a href="javascript:void(0)" onclick="__openNav(\'{nav_url}\')" '
            'style="display:block;text-align:center;padding:11px 20px;background:#1a73e8;'
            'color:white;border-radius:25px;font-size:16px;font-weight:600;text-decoration:none;cursor:pointer;">📍 导航到这里</a>'
            '</div>'
        )
    cards_html += '</div>' + NAV_GUIDE_BLOCK
    st.components.v1.html(cards_html, height=560)

    st.info("📱 点击导航按钮：手机/电脑浏览器可直接唤起高德地图；微信内会提示复制链接后在浏览器打开。")

st.markdown("---")
st.markdown(f"""
<div style="text-align:center;padding:20px 10px;">
  <div style="color:#1a73e8;font-size:16px;font-weight:600;">大学生社会实践助力乡村振兴 🌾</div>
  <div style="color:#888;font-size:13px;margin-top:6px;">本服务已在 {VILLAGE_FULL} 提供服务</div>
  <div style="color:#aaa;font-size:12px;margin-top:4px;">（以上信息仅供参考，具体政策以村委会解释为准）</div>
</div>
""", unsafe_allow_html=True)
