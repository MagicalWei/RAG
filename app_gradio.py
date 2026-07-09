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

# 统计本地菜谱数据并缓存
def load_stats():
    dp = DataPreparationModule("./dishes")
    try:
        dp.load_documents()
        dp.chunk_documents()
        stats = dp.get_statistics()
        return stats
    except Exception as e:
        logger.error(f"加载数据统计失败: {e}")
        return {}

stats_data = load_stats()

# 格式化统计信息为 HTML 徽章胶囊（亮色模式）
def get_stats_html():
    if not stats_data:
        return "<p style='color: #71717a; font-style: italic;'>⚠️ 未能加载菜谱数据统计</p>"
    
    categories = stats_data.get('categories', {})
    difficulties = stats_data.get('difficulties', {})
    
    cat_chips = ""
    cat_icons = {
        '荤菜': '🍖', '素菜': '🥬', '汤品': '🥣', '甜品': '🍰', 
        '早餐': '🍳', '主食': '🍚', '水产': '🐟', '调料': '🧂', '饮品': '🍹', '其他': '🍽️'
    }
    for cat, count in categories.items():
        icon = cat_icons.get(cat, '🍽️')
        cat_chips += f"""
        <div style="background: #f4f4f5; 
                    border: 1px solid #e4e4e7; 
                    padding: 6px 12px; 
                    border-radius: 20px; 
                    display: inline-flex; 
                    align-items: center; 
                    gap: 6px; 
                    margin: 4px; 
                    font-size: 12.5px; 
                    color: #18181b;">
            <span>{icon}</span>
            <strong style="color: #18181b; font-weight: 500;">{cat}</strong>
            <span style="color: #ea580c; background: rgba(234, 88, 12, 0.1); padding: 1px 6px; border-radius: 10px; font-size: 11px; font-weight: bold;">{count}</span>
        </div>
        """
        
    diff_chips = ""
    diff_icons = {
        '非常简单': '🟢', '简单': '🔵', '中等': '🟡', '困难': '🟠', '非常困难': '🔴', '未知': '⚪'
    }
    for diff, count in difficulties.items():
        icon = diff_icons.get(diff, '⚪')
        diff_chips += f"""
        <div style="background: #f4f4f5; 
                    border: 1px solid #e4e4e7; 
                    padding: 6px 12px; 
                    border-radius: 20px; 
                    display: inline-flex; 
                    align-items: center; 
                    gap: 6px; 
                    margin: 4px; 
                    font-size: 12.5px; 
                    color: #18181b;">
            <span>{icon}</span>
            <strong style="color: #18181b; font-weight: 500;">{diff}</strong>
            <span style="color: #ea580c; background: rgba(234, 88, 12, 0.1); padding: 1px 6px; border-radius: 10px; font-size: 11px; font-weight: bold;">{count}</span>
        </div>
        """

    html = f"""
    <div style="font-family: inherit;">
        <div style="margin-bottom: 20px; display: grid; grid-template-columns: 1fr 1fr; gap: 10px;">
            <div style="background: #f4f4f5; border: 1px solid #e4e4e7; padding: 10px; border-radius: 12px; text-align: center;">
                <div style="font-size: 11px; color: #71717a; text-transform: uppercase; letter-spacing: 0.5px; font-weight: bold;">菜谱总数</div>
                <div style="font-size: 22px; font-weight: 800; color: #18181b; margin-top: 4px;">{stats_data.get('total_documents', 0)} <span style="font-size: 12px; font-weight: normal; color: #71717a;">篇</span></div>
            </div>
            <div style="background: #f4f4f5; border: 1px solid #e4e4e7; padding: 10px; border-radius: 12px; text-align: center;">
                <div style="font-size: 11px; color: #71717a; text-transform: uppercase; letter-spacing: 0.5px; font-weight: bold;">文档分块</div>
                <div style="font-size: 22px; font-weight: 800; color: #ea580c; margin-top: 4px;">{stats_data.get('total_chunks', 0)} <span style="font-size: 12px; font-weight: normal; color: #71717a;">块</span></div>
            </div>
        </div>
        
        <div style="margin-bottom: 18px;">
            <div style="font-size: 12.5px; font-weight: bold; color: #71717a; margin-bottom: 8px; border-left: 3px solid #ea580c; padding-left: 8px;">📁 分类统计</div>
            <div style="display: flex; flex-wrap: wrap; margin-left: -4px;">{cat_chips}</div>
        </div>
        
        <div>
            <div style="font-size: 12.5px; font-weight: bold; color: #71717a; margin-bottom: 8px; border-left: 3px solid #f97316; padding-left: 8px;">⚡ 难度分布</div>
            <div style="display: flex; flex-wrap: wrap; margin-left: -4px;">{diff_chips}</div>
        </div>
    </div>
    """
    return html

# 格式化检索召回文档为 HTML（亮色卡片式）
def format_docs_to_html(docs):
    if not docs:
        return "<p style='color: #71717a; font-style: italic;'>暂无检索到的文档片段</p>"
    
    html = ""
    for i, doc in enumerate(docs, 1):
        dish_name = doc.metadata.get('dish_name', '未知菜品')
        category = doc.metadata.get('category', '其他')
        difficulty = doc.metadata.get('difficulty', '未知')
        source_file = Path(doc.metadata.get('source', '')).name
        
        html += f"""
        <div class="doc-card" style="background: #f8fafc; 
                    border: 1px solid #e2e8f0; 
                    border-radius: 12px; 
                    padding: 14px; 
                    margin-bottom: 12px; 
                    font-size: 13.5px;
                    transition: all 0.2s ease;">
            <div style="display: flex; justify-content: space-between; margin-bottom: 8px; border-bottom: 1px dashed #e2e8f0; padding-bottom: 6px;">
                <span style="font-weight: bold; color: #ea580c;">🔍 召回块 {i} : 《{dish_name}》</span>
                <span style="color: #4b5563; font-size: 11px; background: rgba(234, 88, 12, 0.08); padding: 2px 6px; border-radius: 4px;">分类: {category} | 难度: {difficulty}</span>
            </div>
            <pre style="white-space: pre-wrap; font-family: inherit; margin: 0; line-height: 1.5; color: #334155; font-size: 13px;">{doc.page_content}</pre>
            <div style="text-align: right; font-size: 11px; color: #94a3b8; margin-top: 8px; border-top: 1px solid #f1f5f9; padding-top: 4px;">
                数据源: {source_file}
            </div>
        </div>
        """
    return html

# 核心 RAG 检索问答函数
def rag_chat(message, history, top_k, temperature, route_override):
    # 1. 查询重写
    rewritten = generator.query_rewrite(message)
    
    # 2. 路由判断
    if route_override == "自动判断":
        route = generator.query_router(rewritten)
    else:
        route_map = {"列表推荐类 (list)": "list", "步骤指南类 (detail)": "detail", "一般性问答 (general)": "general"}
        route = route_map.get(route_override, "general")
        
    logger.info(f"用户问题: {message} -> 重写为: {rewritten} -> 路由类型: {route}")
    
    # 3. 向量检索
    docs = indexer.similarity_search(rewritten, k=int(top_k))
    
    # 准备页面上的调试信息
    debug_route_desc = {
        "list": "列表推荐类 (list) - 提取并返回简炼菜品列表",
        "detail": "步骤指南类 (detail) - 生成结构清晰的食材清单及详细步骤",
        "general": "一般性问答 (general) - 简要回答用户烹饪相关的问题"
    }.get(route, route)
    
    debug_info = f"""**查询重写：** `{rewritten}`
**决策路由：** `{debug_route_desc}`"""
    
    docs_html = format_docs_to_html(docs)
    
    # 4. 根据路由分发生成，流式 yield
    if route == "list":
        ans = generator.generate_list_answer(rewritten, docs)
        current_ans = ""
        for char in ans:
            current_ans += char
            yield current_ans, debug_info, docs_html
            time.sleep(0.01)
    elif route == "detail":
        stream = generator.generate_step_by_step_answer_stream(rewritten, docs)
        current_ans = ""
        for chunk in stream:
            current_ans += chunk
            yield current_ans, debug_info, docs_html
    else:
        stream = generator.generate_basic_answer_stream(rewritten, docs)
        current_ans = ""
        for chunk in stream:
            current_ans += chunk
            yield current_ans, debug_info, docs_html

def chat_wrapper(message, history, top_k, temperature, route_override):
    for ans, debug_info, docs_html in rag_chat(message, history, top_k, temperature, route_override):
        yield ans, debug_info, docs_html

# 强制亮色模式的 CSS
custom_css = """
:root, .gradio-container {
    --primary-500: #ea580c !important;
    --primary-600: #c2410c !important;
    --neutral-900: #fafafa !important;
    --neutral-800: #f4f4f5 !important;
    --neutral-700: #e4e4e7 !important;
    --neutral-100: #09090b !important;
    --neutral-200: #18181b !important;
    --neutral-300: #27272a !important;
    --neutral-400: #52525b !important;
    --neutral-500: #71717a !important;
    
    --body-background-fill: #fafafa !important;
    --block-background-fill: #ffffff !important;
    --block-border-color: #e4e4e7 !important;
    --block-border-width: 1px !important;
    --block-title-text-color: #09090b !important;
    --block-label-text-color: #71717a !important;
    
    --input-background-fill: #ffffff !important;
    --input-border-color: #e4e4e7 !important;
    --input-border-width: 1px !important;
    --input-placeholder-color: #a1a1aa !important;
    
    --chatbot-message-background-user: #ffedd5 !important;
    --chatbot-message-text-user: #9a3412 !important;
    --chatbot-message-border-user: 1px solid #ffddb0 !important;
    --chatbot-message-background-bot: #f4f4f5 !important;
    --chatbot-message-text-bot: #18181b !important;
    --chatbot-message-border-bot: 1px solid #e4e4e7 !important;
    
    --button-primary-background-fill: linear-gradient(135deg, #f97316 0%, #ea580c 100%) !important;
    --button-primary-background-fill-hover: linear-gradient(135deg, #ea580c 0%, #c2410c 100%) !important;
    --button-primary-text-color: #ffffff !important;
    
    --button-secondary-background-fill: #f4f4f5 !important;
    --button-secondary-background-fill-hover: #e4e4e7 !important;
    --button-secondary-border-color: #e4e4e7 !important;
    --button-secondary-text-color: #18181b !important;
}

/* 核心：无差别强制覆盖所有背景颜色和文字颜色 */
html, body, .gradio-container, .wrapper, .container, .row, .col, 
.sidebar-panel, .chat-panel, .doc-accordion, .doc-card, .block, .form, .group, 
input, textarea, select, .chatbot, .chatbot .wrapper, .chatbot .message-wrap, .chatbot .message-row {
    background-color: #fafafa !important;
    background: #fafafa !important;
    color: #18181b !important;
    border-color: #e4e4e7 !important;
}

/* 白底区域（侧边栏、对话背景等） */
.sidebar-panel, .chat-panel, .doc-accordion, .block, .form, .group, 
input, textarea, select, .chatbot, .chatbot .wrapper, .chatbot .message-wrap {
    background-color: #ffffff !important;
    background: #ffffff !important;
}

.gradio-container {
    max-width: 1280px !important;
    margin: 20px auto !important;
    border: none !important;
    padding: 24px !important;
    font-family: 'Outfit', 'Inter', -apple-system, sans-serif !important;
}

.header-bar {
    background: linear-gradient(135deg, rgba(249, 115, 22, 0.08) 0%, rgba(234, 88, 12, 0.02) 100%) !important;
    border: 1px solid rgba(249, 115, 22, 0.15) !important;
    padding: 28px 24px !important;
    border-radius: 16px !important;
    text-align: center;
    margin-bottom: 28px;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.02) !important;
}

.header-bar h1 {
    font-size: 2.25rem !important;
    background: linear-gradient(to right, #ea580c, #f97316) !important;
    -webkit-background-clip: text !important;
    -webkit-text-fill-color: transparent !important;
    font-weight: 800 !important;
    letter-spacing: -0.5px !important;
    margin: 0 !important;
}

.header-bar p {
    color: #52525b !important;
    margin: 10px 0 0 0 !important;
    font-size: 15px;
}

.sidebar-panel {
    border-radius: 16px !important;
    padding: 18px !important;
    box-shadow: 0 4px 15px rgba(0, 0, 0, 0.03) !important;
}

.chat-panel {
    border-radius: 16px !important;
    padding: 16px !important;
    box-shadow: 0 4px 15px rgba(0, 0, 0, 0.03) !important;
}

.doc-accordion {
    border-radius: 12px !important;
    box-shadow: 0 4px 15px rgba(0, 0, 0, 0.02) !important;
    overflow: hidden !important;
}

input, textarea {
    border-radius: 10px !important;
    transition: all 0.2s ease-in-out !important;
    color: #09090b !important;
    background-color: #ffffff !important;
    border: 1px solid #e4e4e7 !important;
}

input:focus, textarea:focus {
    box-shadow: 0 0 0 2px rgba(249, 115, 22, 0.15) !important;
    border-color: #f97316 !important;
}

.doc-card:hover {
    transform: translateY(-2px);
    border-color: rgba(249, 115, 22, 0.4) !important;
    background: #f1f5f9 !important;
    box-shadow: 0 4px 15px rgba(0, 0, 0, 0.05) !important;
}

.quick-btn {
    border-radius: 20px !important;
    border: 1px solid #e4e4e7 !important;
    background: #ffffff !important;
    color: #4b5563 !important;
    font-size: 12.5px !important;
    transition: all 0.2s ease !important;
    padding: 6px 14px !important;
    cursor: pointer !important;
}

.quick-btn:hover {
    border-color: #ea580c !important;
    color: #ea580c !important;
    background: rgba(234, 88, 12, 0.05) !important;
    transform: translateY(-1px) !important;
}

/* 强制文字全部为黑灰色 */
label, span, h1, h2, h3, h4, p, strong, pre {
    color: #18181b !important;
}

.header-bar h1 {
    background: linear-gradient(to right, #ea580c, #f97316) !important;
    -webkit-background-clip: text !important;
    -webkit-text-fill-color: transparent !important;
}

.header-bar p {
    color: #52525b !important;
}

/* Chatbot 消息区域样式微调 */
.chatbot .message-row.user-row .message, [data-testid="user"] {
    background-color: #ffedd5 !important;
    background: #ffedd5 !important;
    color: #9a3412 !important;
    border: 1px solid #ffddb0 !important;
    border-radius: 18px 18px 2px 18px !important;
    box-shadow: 0 2px 8px rgba(249, 115, 22, 0.05) !important;
}

.chatbot .message-row.bot-row .message, [data-testid="bot"] {
    background-color: #f4f4f5 !important;
    background: #f4f4f5 !important;
    border: 1px solid #e4e4e7 !important;
    color: #18181b !important;
    border-radius: 18px 18px 18px 2px !important;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.02) !important;
}
"""

# JavaScript 脚本：完全阻断任何 dark 类名挂载，强行复位 Light 状态
force_light_mode_js = """
() => {
    // 立即移除 HTML 和 Body 上的 dark 类名
    document.documentElement.classList.remove('dark');
    document.body.classList.remove('dark');
    
    // 设置本地缓存指示器为 light
    localStorage.setItem('color-theme', 'light');
    localStorage.setItem('theme', 'light');
    
    // 监听节点属性变动，如果 Gradio 动态强加 dark 类名，立即捕获并移除
    const observer = new MutationObserver((mutations) => {
        mutations.forEach((mutation) => {
            if (mutation.type === 'attributes' && (mutation.attributeName === 'class' || mutation.attributeName === 'style')) {
                if (document.documentElement.classList.contains('dark')) {
                    document.documentElement.classList.remove('dark');
                }
                if (document.body.classList.contains('dark')) {
                    document.body.classList.remove('dark');
                }
            }
        });
    });
    
    observer.observe(document.documentElement, { attributes: true });
    observer.observe(document.body, { attributes: true });
    
    logger.info("JS强制亮色模式生效，并已开启全局属性变化监听");
}
"""

with gr.Blocks(title="🍳 菜谱 RAG 智能问答系统") as demo:
    # 头部标题 Banner
    gr.HTML("""
    <div class="header-bar">
        <h1>🍳 菜谱 RAG 智能问答系统</h1>
        <p>基于本地知识检索与大语言模型的智能烹饪助理，助您轻松驾驭美味佳肴</p>
    </div>
    """)
    
    with gr.Row():
        # 左侧控制与统计侧边栏
        with gr.Column(scale=1, min_width=300):
            with gr.Group(elem_classes="sidebar-panel"):
                # 数据统计展示
                gr.HTML(get_stats_html())
                
                gr.HTML("<hr style='border-color: #e4e4e7; margin: 16px 0;'>")
                
                # RAG 参数调节
                gr.Markdown("### ⚙️ 检索与生成配置")
                top_k_slider = gr.Slider(
                    minimum=1, maximum=10, value=4, step=1,
                    label="🔍 检索召回块数量 (Top-K)"
                )
                temp_slider = gr.Slider(
                    minimum=0.0, maximum=1.0, value=0.1, step=0.1,
                    label="🌡️ LLM 生成温度 (Temperature)"
                )
                route_dropdown = gr.Dropdown(
                    choices=["自动判断", "列表推荐类 (list)", "步骤指南类 (detail)", "一般性问答 (general)"],
                    value="自动判断",
                    label="🔄 强制路由模式 (Debug)"
                )
                
        # 右侧核心问答区
        with gr.Column(scale=3):
            with gr.Group(elem_classes="chat-panel"):
                chatbot = gr.Chatbot(
                    label="💬 智能助手机器人",
                    height=500
                )
                
                with gr.Row():
                    user_input = gr.Textbox(
                        placeholder="请输入关于菜谱的问题（例如：推荐几道清淡的素菜、红烧肉怎么做？）...",
                        show_label=False,
                        scale=9
                    )
                    submit_btn = gr.Button("发送", variant="primary", scale=1)
                
                with gr.Row():
                    clear_btn = gr.Button("🗑️ 清除历史", variant="secondary")
                    gr.Markdown("<p style='text-align: right; font-size: 12px; color: #666; padding-top: 8px;'>提示: 按回车可以直接发送</p>", scale=2)
            
            # 快捷问答按钮
            with gr.Row():
                gr.HTML("<span style='font-size: 13px; color: #888; align-self: center;'>💡 试试这样问:</span>", scale=1)
                q_btn1 = gr.Button("推荐几道清淡的素菜", variant="secondary", size="sm", scale=3, elem_classes="quick-btn")
                q_btn2 = gr.Button("红烧肉具体怎么做？", variant="secondary", size="sm", scale=3, elem_classes="quick-btn")
                q_btn3 = gr.Button("西红柿炒鸡蛋要放糖吗？", variant="secondary", size="sm", scale=3, elem_classes="quick-btn")
            
            gr.HTML("<div style='height: 16px;'></div>")
            
            # RAG 检索可视化追踪器
            with gr.Accordion("🔍 RAG 检索召回与路由追踪 (RAG Debugger)", open=True, elem_classes="doc-accordion"):
                debug_info_md = gr.Markdown("*等待用户发送问题进行分析...*")
                gr.HTML("<h4 style='color: #18181b; border-bottom: 1px solid #e4e4e7; padding-bottom: 6px; margin: 12px 0 8px 0;'>召回的本地菜谱文本分块 (Chunks)</h4>")
                retrieved_docs_html = gr.HTML("<p style='color: #71717a; font-style: italic;'>暂无召回分块</p>")

    # 问答处理链路
    def respond(message, history, top_k, temp, route_override):
        if not message.strip():
            return "", history, "*请输入有效的问题*", "<p style='color: #71717a; font-style: italic;'>暂无召回分块</p>"
        
        updated_history = history + [[message, ""]]
        
        for ans, debug_info, docs_html in chat_wrapper(message, history, top_k, temp, route_override):
            updated_history[-1][1] = ans
            yield "", updated_history, debug_info, docs_html

    # 事件绑定
    submit_event = submit_btn.click(
        respond,
        inputs=[user_input, chatbot, top_k_slider, temp_slider, route_dropdown],
        outputs=[user_input, chatbot, debug_info_md, retrieved_docs_html]
    )
    
    user_input.submit(
        respond,
        inputs=[user_input, chatbot, top_k_slider, temp_slider, route_dropdown],
        outputs=[user_input, chatbot, debug_info_md, retrieved_docs_html]
    )
    
    def quick_question_click(text):
        return text
    
    q_btn1.click(quick_question_click, inputs=[q_btn1], outputs=[user_input]).then(
        respond,
        inputs=[user_input, chatbot, top_k_slider, temp_slider, route_dropdown],
        outputs=[user_input, chatbot, debug_info_md, retrieved_docs_html]
    )
    q_btn2.click(quick_question_click, inputs=[q_btn2], outputs=[user_input]).then(
        respond,
        inputs=[user_input, chatbot, top_k_slider, temp_slider, route_dropdown],
        outputs=[user_input, chatbot, debug_info_md, retrieved_docs_html]
    )
    q_btn3.click(quick_question_click, inputs=[q_btn3], outputs=[user_input]).then(
        respond,
        inputs=[user_input, chatbot, top_k_slider, temp_slider, route_dropdown],
        outputs=[user_input, chatbot, debug_info_md, retrieved_docs_html]
    )

    def clear_chat():
        return [], "*等待用户发送问题进行分析...*", "<p style='color: #71717a; font-style: italic;'>暂无召回分块</p>"
    clear_btn.click(clear_chat, outputs=[chatbot, debug_info_md, retrieved_docs_html])

if __name__ == "__main__":
    demo.queue().launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        css=custom_css,
        theme=gr.themes.Soft(),
        js=force_light_mode_js
    )
