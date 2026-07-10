import os
import time
import logging
from pathlib import Path
import gradio as gr
from dotenv import load_dotenv

# 加载环境配置
load_dotenv()

from data_preparation import DataPreparationModule
from index_construction import IndexConstructionModule
from generation_integration import GenerationIntegrationModule

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(message)s"
)
logger = logging.getLogger("RAG_Gradio")

# 初始化全局 RAG 模块
logger.info("正在加载 RAG 模型与索引...")
indexer = IndexConstructionModule(index_save_path="./vector_index")
vectorstore = indexer.load_index()

if not vectorstore:
    logger.info("未检测到本地向量索引，正在扫描 dishes/ 并构建...")
    dp = DataPreparationModule("./dishes")
    dp.load_documents()
    dp.chunk_documents()
    indexer.build_vector_index(dp.chunks)
    indexer.save_index()
    logger.info("向量索引构建成功并保存。")
else:
    logger.info("成功从本地缓存加载向量索引。")

generator = GenerationIntegrationModule()
logger.info("RAG 引擎初始化完毕。")


def load_stats():
    dp = DataPreparationModule("./dishes")
    try:
        dp.load_documents()
        dp.chunk_documents()
        return dp.get_statistics()
    except Exception as e:
        logger.error(f"加载数据统计失败: {e}")
        return {}


stats_data = load_stats()


def get_stats_html():
    if not stats_data:
        return "<p>暂无数据统计</p>"

    categories = stats_data.get("categories", {})
    difficulties = stats_data.get("difficulties", {})

    cat_icons = {
        "荤菜": "🍖", "素菜": "🥬", "汤品": "🥣", "甜品": "🍰",
        "早餐": "🍳", "主食": "🍚", "水产": "🐟", "调料": "🧂", "饮品": "🍹", "其他": "🍽️",
    }
    cat_tags = " ".join(
        f'<span class="stat-tag"><span>{cat_icons.get(c, "🍽️")}</span> {c} <span class="stat-count">{n}</span></span>'
        for c, n in categories.items()
    )

    diff_icons = {
        "非常简单": "🟢", "简单": "🔵", "中等": "🟡", "困难": "🟠", "非常困难": "🔴", "未知": "⚪",
    }
    diff_tags = " ".join(
        f'<span class="stat-tag"><span>{diff_icons.get(d, "⚪")}</span> {d} <span class="stat-count">{n}</span></span>'
        for d, n in difficulties.items()
    )

    return f"""
    <div class="stats-box">
      <div class="stats-cards">
        <div class="stat-card">
          <div class="stat-label">菜谱总数</div>
          <div class="stat-value">{stats_data.get("total_documents", 0)} <span class="stat-unit">篇</span></div>
        </div>
        <div class="stat-card">
          <div class="stat-label">文档分块</div>
          <div class="stat-value accent">{stats_data.get("total_chunks", 0)} <span class="stat-unit">块</span></div>
        </div>
      </div>
      <div class="stat-section">
        <div class="stat-section-title">分类统计</div>
        <div class="stat-tags">{cat_tags}</div>
      </div>
      <div class="stat-section">
        <div class="stat-section-title">难度分布</div>
        <div class="stat-tags">{diff_tags}</div>
      </div>
    </div>
    """


def format_docs_to_html(docs):
    if not docs:
        return "<p class='muted'>暂无检索到的文档片段</p>"

    parts = []
    for i, doc in enumerate(docs, 1):
        dish = doc.metadata.get("dish_name", "未知菜品")
        cat = doc.metadata.get("category", "其他")
        diff = doc.metadata.get("difficulty", "未知")
        src = Path(doc.metadata.get("source", "")).name
        parts.append(f"""
        <div class="doc-card">
          <div class="doc-card-header">
            <span class="doc-card-title">召回块 {i}：《{dish}》</span>
            <span class="doc-card-meta">{cat} · {diff}</span>
          </div>
          <pre class="doc-card-body">{doc.page_content}</pre>
          <div class="doc-card-footer">来源: {src}</div>
        </div>
        """)
    return "".join(parts)


def rag_chat(message, history, top_k, temperature, route_override):
    rewritten = generator.query_rewrite(message)

    if route_override == "自动判断":
        route = generator.query_router(rewritten)
    else:
        route_map = {
            "列表推荐类 (list)": "list",
            "步骤指南类 (detail)": "detail",
            "一般性问答 (general)": "general",
        }
        route = route_map.get(route_override, "general")

    logger.info(f"用户问题: {message} -> 重写为: {rewritten} -> 路由类型: {route}")

    docs = indexer.similarity_search(rewritten, k=int(top_k))

    route_desc = {
        "list": "列表推荐 — 返回精简菜品列表",
        "detail": "步骤指南 — 食材清单 + 详细步骤",
        "general": "一般问答 — 简要回答烹饪问题",
    }.get(route, route)

    debug_info = f"**查询重写：** `{rewritten}`\n\n**决策路由：** `{route_desc}`"
    docs_html = format_docs_to_html(docs)

    if route == "list":
        ans = generator.generate_list_answer(rewritten, docs)
        current = ""
        for ch in ans:
            current += ch
            yield current, debug_info, docs_html
            time.sleep(0.01)
    elif route == "detail":
        stream = generator.generate_step_by_step_answer_stream(rewritten, docs)
        current = ""
        for chunk in stream:
            current += chunk
            yield current, debug_info, docs_html
    else:
        stream = generator.generate_basic_answer_stream(rewritten, docs)
        current = ""
        for chunk in stream:
            current += chunk
            yield current, debug_info, docs_html


def chat_wrapper(message, history, top_k, temperature, route_override):
    for ans, debug_info, docs_html in rag_chat(message, history, top_k, temperature, route_override):
        yield ans, debug_info, docs_html


# ── CSS ──────────────────────────────────────────────────
custom_css = """
* { box-sizing: border-box; }

.gradio-container {
    max-width: 1320px !important;
    margin: 0 auto !important;
    padding: 28px 24px !important;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif !important;
    background: #f8f9fa !important;
}

/* ===== 全局颜色 ===== */
.gradio-container, .gradio-container div, .gradio-container span,
.gradio-container p, .gradio-container label, .gradio-container h1,
.gradio-container h2, .gradio-container h3, .gradio-container h4,
.gradio-container pre, .gradio-container li, .gradio-container a {
    color: #1a1a2e !important;
}

/* ===== Header ===== */
.header-bar {
    text-align: center;
    padding: 32px 24px 28px 24px;
    margin-bottom: 28px;
}
.header-bar h1 {
    font-size: 2rem !important;
    font-weight: 700 !important;
    color: #ea580c !important;
    margin: 0 0 8px 0 !important;
}
.header-bar p {
    font-size: 0.95rem !important;
    color: #6b7280 !important;
    margin: 0 !important;
}

/* ===== 侧边栏 ===== */
.stats-box { }
.stats-cards {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
    margin-bottom: 20px;
}
.stat-card {
    background: #ffffff;
    border: 1px solid #e5e7eb;
    border-radius: 10px;
    padding: 14px 16px;
    text-align: center;
}
.stat-label {
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.4px;
    color: #9ca3af !important;
    margin-bottom: 6px;
}
.stat-value {
    font-size: 1.6rem;
    font-weight: 700;
    color: #1a1a2e !important;
}
.stat-value.accent { color: #ea580c !important; }
.stat-unit {
    font-size: 0.75rem;
    font-weight: 400;
    color: #9ca3af !important;
}
.stat-section { margin-bottom: 16px; }
.stat-section-title {
    font-size: 0.78rem;
    font-weight: 600;
    color: #6b7280 !important;
    margin-bottom: 8px;
    padding-left: 8px;
    border-left: 3px solid #ea580c;
}
.stat-tags { display: flex; flex-wrap: wrap; gap: 6px; }
.stat-tag {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    background: #ffffff;
    border: 1px solid #e5e7eb;
    border-radius: 20px;
    padding: 4px 10px;
    font-size: 0.78rem;
    color: #374151 !important;
}
.stat-count {
    background: #fef3c7;
    color: #d97706 !important;
    padding: 1px 7px;
    border-radius: 10px;
    font-size: 0.7rem;
    font-weight: 600;
}

/* ===== 文档卡片 ===== */
.doc-card {
    background: #ffffff;
    border: 1px solid #e5e7eb;
    border-radius: 10px;
    padding: 14px 16px;
    margin-bottom: 10px;
}
.doc-card-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 8px;
    padding-bottom: 8px;
    border-bottom: 1px dashed #e5e7eb;
}
.doc-card-title {
    font-weight: 600;
    font-size: 0.88rem;
    color: #ea580c !important;
}
.doc-card-meta {
    font-size: 0.72rem;
    color: #9ca3af !important;
    background: #f3f4f6;
    padding: 2px 8px;
    border-radius: 4px;
}
.doc-card-body {
    white-space: pre-wrap;
    font-size: 0.85rem;
    line-height: 1.6;
    color: #374151 !important;
    margin: 0;
}
.doc-card-footer {
    text-align: right;
    font-size: 0.7rem;
    color: #d1d5db !important;
    margin-top: 8px;
    padding-top: 6px;
    border-top: 1px solid #f9fafb;
}

/* ===== 按钮 ===== */
button.primary {
    background: #ea580c !important;
    border: none !important;
    color: #fff !important;
    font-weight: 600 !important;
}
button.secondary {
    background: #ffffff !important;
    border: 1px solid #e5e7eb !important;
    color: #374151 !important;
}

/* ===== 输入框 ===== */
textarea, input[type="text"] {
    border: 1px solid #e5e7eb !important;
    border-radius: 8px !important;
    background: #ffffff !important;
    color: #1a1a2e !important;
    font-size: 0.9rem !important;
}
textarea:focus, input:focus {
    border-color: #ea580c !important;
    box-shadow: 0 0 0 2px rgba(234,88,12,0.12) !important;
}

/* ===== Chatbot ===== */
.chatbot {
    border: 1px solid #e5e7eb !important;
    border-radius: 12px !important;
    background: #ffffff !important;
}

/* ===== 工具类 ===== */
.muted { color: #9ca3af !important; }
.divider {
    border: none;
    border-top: 1px solid #e5e7eb;
    margin: 16px 0;
}
"""

# ── 界面 ──────────────────────────────────────────────────
with gr.Blocks(title="菜谱 RAG 智能问答系统", css=custom_css, theme=gr.themes.Base()) as demo:

    # 头部
    gr.HTML("""
    <div class="header-bar">
        <h1>菜谱 RAG 智能问答系统</h1>
        <p>基于本地知识检索与大语言模型的智能烹饪助理</p>
    </div>
    """)

    with gr.Row(equal_height=False):

        # ── 左侧 ──
        with gr.Column(scale=1, min_width=280):
            gr.HTML(get_stats_html())
            gr.HTML('<hr class="divider">')

            gr.Markdown("#### 检索与生成配置")
            top_k_slider = gr.Slider(
                minimum=1, maximum=10, value=4, step=1,
                label="检索召回块数量 (Top-K)",
            )
            temp_slider = gr.Slider(
                minimum=0.0, maximum=1.0, value=0.1, step=0.1,
                label="LLM 生成温度 (Temperature)",
            )
            route_dropdown = gr.Dropdown(
                choices=["自动判断", "列表推荐类 (list)", "步骤指南类 (detail)", "一般性问答 (general)"],
                value="自动判断",
                label="强制路由模式 (Debug)",
            )

        # ── 右侧 ──
        with gr.Column(scale=3):
            chatbot = gr.Chatbot(label="智能助手", height=520)

            with gr.Row():
                user_input = gr.Textbox(
                    placeholder="输入菜谱问题，例如：推荐几道清淡的素菜、红烧肉怎么做？",
                    show_label=False,
                    scale=8,
                )
                submit_btn = gr.Button("发送", variant="primary", scale=1)

            with gr.Row():
                clear_btn = gr.Button("清除历史", variant="secondary", size="sm")
                gr.HTML(
                    '<span style="font-size:0.78rem;color:#9ca3af;align-self:center;">按 Enter 可直接发送</span>',
                )

            # 快捷按钮
            with gr.Row():
                gr.HTML('<span style="font-size:0.82rem;color:#6b7280;align-self:center;white-space:nowrap;">试试这样问:</span>')
                q_btn1 = gr.Button("推荐几道清淡的素菜", variant="secondary", size="sm")
                q_btn2 = gr.Button("红烧肉具体怎么做？", variant="secondary", size="sm")
                q_btn3 = gr.Button("西红柿炒鸡蛋要放糖吗？", variant="secondary", size="sm")

            gr.HTML('<div style="height:20px;"></div>')

            # Debug 面板
            with gr.Accordion("RAG 检索召回与路由追踪", open=True):
                debug_info_md = gr.Markdown("*等待用户发送问题...*")
                gr.HTML('<h4 style="color:#1a1a2e;border-bottom:1px solid #e5e7eb;padding-bottom:6px;margin:12px 0 8px;">召回分块</h4>')
                retrieved_docs_html = gr.HTML("<p class='muted'>暂无召回分块</p>")

    # ── 逻辑 ──────────────────────────────────────────────
    def respond(message, history, top_k, temp, route_override):
        if not message.strip():
            return "", history, "*请输入有效的问题*", "<p class='muted'>暂无召回分块</p>"

        if history is None:
            history = []
        updated_history = history + [
            {"role": "user", "content": message},
            {"role": "assistant", "content": ""},
        ]

        for ans, debug_info, docs_html in chat_wrapper(message, history, top_k, temp, route_override):
            updated_history[-1]["content"] = ans
            yield "", updated_history, debug_info, docs_html

    submit_btn.click(
        respond,
        inputs=[user_input, chatbot, top_k_slider, temp_slider, route_dropdown],
        outputs=[user_input, chatbot, debug_info_md, retrieved_docs_html],
    )
    user_input.submit(
        respond,
        inputs=[user_input, chatbot, top_k_slider, temp_slider, route_dropdown],
        outputs=[user_input, chatbot, debug_info_md, retrieved_docs_html],
    )

    def quick(text):
        return text

    for btn in [q_btn1, q_btn2, q_btn3]:
        btn.click(quick, inputs=[btn], outputs=[user_input]).then(
            respond,
            inputs=[user_input, chatbot, top_k_slider, temp_slider, route_dropdown],
            outputs=[user_input, chatbot, debug_info_md, retrieved_docs_html],
        )

    def clear_chat():
        return [], "*等待用户发送问题...*", "<p class='muted'>暂无召回分块</p>"

    clear_btn.click(clear_chat, outputs=[chatbot, debug_info_md, retrieved_docs_html])

if __name__ == "__main__":
    demo.queue().launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
    )
