import os
from typing import List, Dict, Any
import chromadb
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from pathlib import Path

class RAGEngine:
    def __init__(self, db_path: str = "./chroma_db", collection_name: str = "ocr_documents"):
        self.db_path = Path(db_path)
        self.collection_name = collection_name
        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        self.vector_db = Chroma(
            collection_name=collection_name,
            embedding_function=self.embeddings,
            persist_directory=str(self.db_path)
        )

    def add_chunks(self, chunks: List[Dict[str, Any]]):
        """
        Chunks should be a list of dicts: {"id": str, "text": str, "metadata": dict}
        """
        texts = [c["text"] for c in chunks if c["text"].strip()]
        metadatas = [c.get("metadata", {}) for c in chunks if c["text"].strip()]
        ids = [c["id"] for c in chunks if c["text"].strip()]
        
        if texts:
            self.vector_db.add_texts(texts=texts, metadatas=metadatas, ids=ids)

    def query(self, question: str, top_k: int = 3) -> List[Dict[str, Any]]:
        results = self.vector_db.similarity_search_with_relevance_scores(question, k=top_k)
        
        formatted_results = []
        for doc, score in results:
            formatted_results.append({
                "text": doc.page_content,
                "metadata": doc.metadata,
                "score": score
            })
        return formatted_results

    def as_retriever(self):
        return self.vector_db.as_retriever()
