"""向量检索包（TDD §2.1 vector_store/）。

公开接口：
- ``VectorRetriever``：FAISS 语义召回 + Neo4j 图谱检索混合，合并去重；
- ``get_shared_retriever``：进程级单例检索器。
"""

from src.vector_store.search import VectorRetriever, get_shared_retriever

__all__ = ["VectorRetriever", "get_shared_retriever"]
