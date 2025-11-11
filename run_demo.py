#!/usr/bin/env python3
"""
Interactive RAG Demo - Run this to test your RAG system!
"""

import re
import os

def run_rag_demo():
    print("🤖 RAG Document Q&A System - Interactive Demo")
    print("=" * 55)
    
    # Load and process the demo document
    try:
        with open('demo_document.txt', 'r') as f:
            text = f.read()
    except FileNotFoundError:
        print("❌ demo_document.txt not found!")
        return
    
    # Simple text chunking
    sentences = re.split(r'[.!?]+', text)
    documents = []
    for i, sentence in enumerate(sentences):
        if sentence.strip():
            documents.append({
                'id': i,
                'text': sentence.strip(),
                'filename': 'demo_document.txt'
            })
    
    print(f"✅ Loaded {len(documents)} document chunks from demo_document.txt")
    print()
    print("📚 Ready to answer questions about RAG system!")
    print("Try asking:")
    print('  - "What is RAG?"')
    print('  - "What features are supported?"')
    print('  - "What file formats are supported?"')
    print('  - "How does the system work?"')
    print("Type 'quit' to exit")
    print()
    
    # Interactive Q&A
    while True:
        try:
            question = input("❓ Your question: ").strip()
            
            if question.lower() in ['quit', 'exit', 'q']:
                print("👋 Thanks for trying the RAG system!")
                break
            
            if not question:
                continue
            
            # Search for relevant documents
            query_words = set(question.lower().split())
            results = []
            
            for doc in documents:
                doc_words = set(doc['text'].lower().split())
                common_words = query_words.intersection(doc_words)
                if common_words:
                    # Simple relevance scoring
                    score = len(common_words) / len(query_words.union(doc_words))
                    results.append((score, doc))
            
            # Sort by relevance and show top 3
            results.sort(key=lambda x: x[0], reverse=True)
            top_results = results[:3]
            
            if top_results:
                print(f"🤖 Found {len(top_results)} relevant sections:")
                for i, (score, doc) in enumerate(top_results, 1):
                    print(f"   {i}. {doc['text'][:200]}...")
                    print(f"      (Relevance: {score:.2f})")
                    print()
            else:
                print("🤖 No relevant information found in the documents.")
                print("Try rephrasing your question or asking about:")
                print("  - RAG system features")
                print("  - File formats")
                print("  - System architecture")
                print()
                
        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            break

if __name__ == "__main__":
    run_rag_demo()