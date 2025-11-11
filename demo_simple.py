#!/usr/bin/env python3
"""
Simplified RAG Demo - No external dependencies required
This demonstrates the core RAG functionality using only standard Python libraries.
"""

import os
import re
from typing import List, Dict, Any

class SimpleDocumentProcessor:
    def __init__(self, chunk_size: int = 500):
        self.chunk_size = chunk_size
        self.documents = []
    
    def process_file(self, file_path: str, filename: str) -> List[Dict[str, Any]]:
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                text = f.read()
            chunks = self.chunk_text(text, filename)
            self.documents.extend(chunks)
            return chunks
        except Exception as e:
            print(f"Error processing {filename}: {e}")
            return []
    
    def chunk_text(self, text: str, filename: str) -> List[Dict[str, Any]]:
        chunks = []
        sentences = re.split(r'[.!?]+', text)
        current_chunk = ""
        chunk_id = 0
        
        for sentence in sentences:
            if len(current_chunk) + len(sentence) > self.chunk_size:
                if current_chunk:
                    chunks.append({
                        "id": chunk_id,
                        "text": current_chunk.strip(),
                        "filename": filename
                    })
                    chunk_id += 1
                current_chunk = sentence
            else:
                current_chunk += " " + sentence if current_chunk else sentence
        
        if current_chunk.strip():
            chunks.append({
                "id": chunk_id,
                "text": current_chunk.strip(),
                "filename": filename
            })
        return chunks

class SimpleVectorStore:
    def __init__(self):
        self.documents = []
    
    def add_documents(self, documents: List[Dict[str, Any]]):
        self.documents.extend(documents)
    
    def search(self, query: str, k: int = 3) -> List[Dict[str, Any]]:
        query_words = set(query.lower().split())
        scores = []
        
        for doc in self.documents:
            doc_words = set(doc["text"].lower().split())
            common_words = query_words.intersection(doc_words)
            if common_words:
                score = len(common_words) / len(query_words.union(doc_words))
                result = doc.copy()
                result["similarity_score"] = score
                scores.append(result)
        
        scores.sort(key=lambda x: x["similarity_score"], reverse=True)
        return scores[:k]

def demo():
    print("🤖 RAG Document Q&A System - Simple Demo")
    print("=" * 50)
    
    rag = SimpleDocumentProcessor()
    vector_store = SimpleVectorStore()
    
    demo_file = "/Users/sanaaghandi/Desktop/rag_app/demo_document.txt"
    if os.path.exists(demo_file):
        chunks = rag.process_file(demo_file, "demo_document.txt")
        vector_store.add_documents(chunks)
        print(f"✅ Loaded {len(chunks)} chunks from demo document")
    else:
        print("❌ Demo document not found!")
        return
    
    print("\n📚 Demo Document Loaded!")
    print("You can ask questions about the RAG system.")
    print("Try: 'What is RAG?' or 'What features are supported?'")
    print("Type 'quit' to exit.\n")
    
    while True:
        question = input("❓ Your question: ").strip()
        if question.lower() in ['quit', 'exit', 'q']:
            print("👋 Thanks for trying the RAG demo!")
            break
        if not question:
            continue
        
        results = vector_store.search(question, k=3)
        if results:
            print(f"\n🤖 Found {len(results)} relevant sections:")
            for i, result in enumerate(results, 1):
                print(f"{i}. {result['text'][:200]}...")
            print()
        else:
            print("No relevant information found.\n")

if __name__ == "__main__":
    demo()