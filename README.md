# 🍳 菜谱 RAG 智能问答系统

这是一个基于 LangChain 框架构建的本地 **菜谱检索增强生成 (RAG) 系统**。它可以读取指定文件夹中的菜谱文档，建立本地知识库索引，并根据用户的提问自动检索相关菜谱，智能生成详细、条理清晰的烹饪指南或菜品清单。

## ✨ 系统特性

- 📚 **本地文档处理**：自动读取 `dishes/` 目录下的菜谱数据并进行内容切分 (Chunking)。
- ⚡ **快速向量检索**：结合 `Sentence Transformers` 与本地 `FAISS` 向量数据库，实现快速且精准的语义搜索。
- 🔄 **智能查询路由 (Query Router)**：自动分析用户问题，将查询路由到最合适的生成策略（菜品清单、详细步骤、或基础回答）。
- 📝 **查询重写 (Query Rewrite)**：利用大模型对用户的原始提问进行意图补全与重写，提高检索召回率。

## 🛠️ 快速安装

本项目依赖 Python 3.9+ 环境。建议使用虚拟环境进行安装：

```bash
# 1. 克隆或进入项目目录
cd RAG

# 2. 安装所有依赖
pip install -r requirements.txt
```

## ⚙️ 配置说明

在项目根目录下创建一个 `.env` 文件，并填入所需要的大模型 API 密钥（如 OpenAI API Key）：

```env
OPENAI_API_KEY="sk-xxxxxxxxxxxxxxxxxxxxxxxx"
# 如果使用其他兼容的 API 地址，可同时配置 BASE_URL
# OPENAI_API_BASE="https://api.your-provider.com/v1"
```

## 🚀 使用指南

### 1. 准备菜谱数据

系统默认会读取项目目录下的 `dishes/` 文件夹。请确保在该文件夹及其子文件夹中存有菜谱相关的文本或 Markdown 文档。

### 2. 启动系统

直接运行 `main.py` 启动问答终端：

```bash
python main.py
```

**运行逻辑说明**：
- 首次运行时，系统会自动扫描 `dishes/` 文件夹，将文档分块、向量化，并构建索引，保存在 `vector_index/` 目录下（此过程可能需要一点时间）。
- 再次运行时，系统会直接加载已保存的 `vector_index/` 缓存，实现秒开。

### 3. 命令行交互

启动成功后，即可在终端中输入关于菜谱的问题。例如：

- **列表查询**：“推荐几道清淡的素菜”
- **步骤查询**：“红烧肉具体怎么做？”
- **基础提问**：“西红柿炒鸡蛋需要放糖吗？”

系统会自动判断你的提问类型，并给出排版精美的回答。输入 `quit` 即可退出程序。

## 📂 核心代码结构

- `main.py`: 系统主入口与交互命令行终端。
- `data_preparation.py`: 负责本地文档的读取、解析与切片 (Chunking)。
- `index_construction.py`: 封装了基于 FAISS 的向量索引构建与检索逻辑。
- `generation_integration.py`: 包含了大模型交互核心逻辑（查询重写、路由分发、答案生成）。
- `requirements.txt`: 项目所依赖的所有第三方 Python 包列表。
