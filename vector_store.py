import faiss
import numpy as np
from typing import List, Dict, Any, Tuple
import pickle
import os
import logging
from sentence_transformers import SentenceTransformer
import google.generativeai as genai

class VectorStore:
    """FAISS-based vector store for document embeddings"""
    
    def __init__(self, embedding_model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize vector store
        
        Args:
            embedding_model_name: Name of the sentence transformer model to use
        """
        self.embedding_model_name = embedding_model_name
        self.dimension = None
        self.index = None
        self.documents = []
        self.embeddings = None
        self.model = None
        
        # Initialize embedding model
        try:
            self.model = SentenceTransformer(embedding_model_name)
            self.dimension = self.model.get_sentence_embedding_dimension()
            logging.info(f"Initialized embedding model: {embedding_model_name}")
        except Exception as e:
            logging.error(f"Error loading embedding model: {str(e)}")
            raise
    
    def add_documents(self, documents: List[Dict[str, Any]]) -> bool:
        """
        Add documents to the vector store
        
        Args:
            documents: List of document chunks with 'text' and metadata
            
        Returns:
            True if successful, False otherwise
        """
        try:
            if not documents:
                return False
            
            # Extract text from documents
            texts = [doc["text"] for doc in documents]
            
            # Generate embeddings
            embeddings = self.model.encode(texts, show_progress_bar=True)
            
            # Initialize FAISS index if not exists
            if self.index is None:
                self.index = faiss.IndexFlatIP(self.dimension)  # Inner product for cosine similarity
                logging.info(f"Created FAISS index with dimension {self.dimension}")
            
            # Normalize embeddings for cosine similarity
            faiss.normalize_L2(embeddings)
            
            # Add to index
            self.index.add(embeddings.astype(np.float32))
            
            # Store documents and embeddings
            self.documents.extend(documents)
            
            if self.embeddings is None:
                self.embeddings = embeddings
            else:
                self.embeddings = np.vstack([self.embeddings, embeddings])
            
            logging.info(f"Added {len(documents)} documents to vector store")
            return True
            
        except Exception as e:
            logging.error(f"Error adding documents to vector store: {str(e)}")
            return False
    
    def search(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        """
        Search for similar documents
        
        Args:
            query: Search query
            k: Number of results to return
            
        Returns:
            List of similar documents with similarity scores
        """
        try:
            if self.index is None or not self.documents:
                return []
            
            # Generate query embedding
            query_embedding = self.model.encode([query])
            faiss.normalize_L2(query_embedding)
            
            # Search
            scores, indices = self.index.search(query_embedding.astype(np.float32), k)
            
            # Prepare results
            results = []
            for score, idx in zip(scores[0], indices[0]):
                if idx < len(self.documents):  # Valid index
                    result = self.documents[idx].copy()
                    result["similarity_score"] = float(score)
                    results.append(result)
            
            return results
            
        except Exception as e:
            logging.error(f"Error searching vector store: {str(e)}")
            return []
    
    def get_stats(self) -> Dict[str, Any]:
        """Get vector store statistics"""
        return {
            "total_documents": len(self.documents),
            "index_size": self.index.ntotal if self.index else 0,
            "dimension": self.dimension,
            "embedding_model": self.embedding_model_name
        }
    
    def save(self, filepath: str) -> bool:
        """Save vector store to disk"""
        try:
            # Create directory if it doesn't exist
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            
            # Save FAISS index
            index_path = f"{filepath}_index.faiss"
            faiss.write_index(self.index, index_path)
            
            # Save documents and metadata
            data = {
                "documents": self.documents,
                "embeddings": self.embeddings,
                "embedding_model_name": self.embedding_model_name,
                "dimension": self.dimension
            }
            
            with open(f"{filepath}_data.pkl", "wb") as f:
                pickle.dump(data, f)
            
            logging.info(f"Saved vector store to {filepath}")
            return True
            
        except Exception as e:
            logging.error(f"Error saving vector store: {str(e)}")
            return False
    
    def load(self, filepath: str) -> bool:
        """Load vector store from disk"""
        try:
            # Load FAISS index
            index_path = f"{filepath}_index.faiss"
            if os.path.exists(index_path):
                self.index = faiss.read_index(index_path)
            
            # Load documents and metadata
            data_path = f"{filepath}_data.pkl"
            if os.path.exists(data_path):
                with open(data_path, "rb") as f:
                    data = pickle.load(f)
                
                self.documents = data["documents"]
                self.embeddings = data["embeddings"]
                self.embedding_model_name = data["embedding_model_name"]
                self.dimension = data["dimension"]
                
                # Reinitialize model
                self.model = SentenceTransformer(self.embedding_model_name)
            
            logging.info(f"Loaded vector store from {filepath}")
            return True
            
        except Exception as e:
            logging.error(f"Error loading vector store: {str(e)}")
            return False
    
    def clear(self):
        """Clear all documents from the vector store"""
        self.index = None
        self.documents = []
        self.embeddings = None
        logging.info("Cleared vector store")

class GeminiEmbeddings:
    """Wrapper for Google Gemini embeddings API"""
    
    def __init__(self, api_key: str):
        """Initialize with Gemini API key"""
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel('embedding-001')
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of texts"""
        try:
            embeddings = []
            for text in texts:
                result = self.model.embed_content(content=text)
                embeddings.append(result.embedding)
            return embeddings
        except Exception as e:
            logging.error(f"Error generating embeddings with Gemini: {str(e)}")
            return []
    
    def embed_query(self, text: str) -> List[float]:
        """Embed a single query"""
        try:
            result = self.model.embed_content(content=text)
            return result.embedding
        except Exception as e:
            logging.error(f"Error generating query embedding with Gemini: {str(e)}")
            return []