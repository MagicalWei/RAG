"""
菜谱 RAG 系统 — 主入口
"""

import logging
from data_preparation import DataPreparationModule
from index_construction import IndexConstructionModule
from generation_integration import GenerationIntegrationModule

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(message)s"
)
logger = logging.getLogger(__name__)


def build_or_load_index(data_path: str = "./dishes", index_path: str = "./vector_index"):
    """构建向量索引（如已存在则直接加载）"""
    indexer = IndexConstructionModule(index_save_path=index_path)

    # 尝试加载已有索引
    vectorstore = indexer.load_index()
    if vectorstore:
        return indexer

    # 没有索引，从头构建
    dp = DataPreparationModule(data_path)
    dp.load_documents()
    dp.chunk_documents()

    indexer.build_vector_index(dp.chunks)
    indexer.save_index()
    return indexer


def ask(indexer: IndexConstructionModule, generator: GenerationIntegrationModule, question: str):
    """一次完整的 RAG 问答"""
    # 1. 查询重写
    rewritten = generator.query_rewrite(question)

    # 2. 路由判断
    route = generator.query_router(rewritten)
    logger.info(f"路由类型: {route}")

    # 3. 向量检索
    docs = indexer.similarity_search(rewritten, k=5)

    # 4. 根据路由选择生成方式
    if route == "list":
        answer = generator.generate_list_answer(rewritten, docs)
    elif route == "detail":
        answer = generator.generate_step_by_step_answer(rewritten, docs)
    else:
        answer = generator.generate_basic_answer(rewritten, docs)

    return answer


def main():
    # 初始化
    indexer = build_or_load_index()
    generator = GenerationIntegrationModule()

    print("\n🍳 菜谱问答系统已就绪，输入问题开始查询（输入 quit 退出）\n")

    while True:
        question = input("❓ 请输入问题: ").strip()
        if not question or question.lower() == "quit":
            break

        answer = ask(indexer, generator, question)
        print(f"\n💬 回答:\n{answer}\n")
        print("-" * 60)


if __name__ == "__main__":
    main()
