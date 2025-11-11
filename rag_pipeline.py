import os
import logging
from typing import List, Dict, Any, Optional
import json
import time

# Import local modules
from vector_store import VectorStore, GeminiEmbeddings
from document_processor import DocumentProcessor

# Try to import optional dependencies
try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False

try:
    from sentence_transformers import SentenceTransformer
    LOCAL_EMBEDDINGS_AVAILABLE = True
except ImportError:
    LOCAL_EMBEDDINGS_AVAILABLE = False

try:
    import tiktoken
    TIKTOKEN_AVAILABLE = True
except ImportError:
    TIKTOKEN_AVAILABLE = False

class RAGPipeline:
    """Main RAG pipeline orchestrating document processing, retrieval, and generation"""
    
    def __init__(self, 
                 vector_store: VectorStore,
                 document_processor: DocumentProcessor,
                 api_key: Optional[str] = None,
                 use_local: bool = True):
        """
        Initialize RAG pipeline
        
        Args:
            vector_store: Vector store instance
            document_processor: Document processor instance
            api_key: Optional API key for cloud services
            use_local: Whether to use local models (True) or cloud API (False)
        """
        self.vector_store = vector_store
        self.document_processor = document_processor
        self.api_key = api_key
        self.use_local = use_local
        
        # Initialize AI models
        self._initialize_models()
        
        # Setup logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
    
    def _initialize_models(self):
        """Initialize AI models based on configuration"""
        try:
            if not self.use_local and self.api_key and GEMINI_AVAILABLE:
                # Initialize Gemini for text generation
                genai.configure(api_key=self.api_key)
                self.text_model = genai.GenerativeModel('gemini-pro')
                self.embeddings = GeminiEmbeddings(self.api_key)
                self.logger.info("Initialized Gemini models")
                
            elif LOCAL_EMBEDDINGS_AVAILABLE:
                # Fallback to local models
                self.text_model = None  # Will be initialized when needed
                self.logger.info("Using local models for embeddings")
            else:
                raise Exception("No valid model configuration found")
                
        except Exception as e:
            self.logger.error(f"Error initializing models: {str(e)}")
            raise
    
    def add_document(self, file_path: str, filename: str) -> bool:
        """
        Add a document to the RAG pipeline
        
        Args:
            file_path: Path to the document file
            filename: Name of the file
            
        Returns:
            True if successful, False otherwise
        """
        try:
            self.logger.info(f"Processing document: {filename}")
            
            # Process the document
            chunks = self.document_processor.process_file(file_path, filename)
            
            if not chunks:
                self.logger.warning(f"No chunks generated for {filename}")
                return False
            
            # Add chunks to vector store
            success = self.vector_store.add_documents(chunks)
            
            if success:
                self.logger.info(f"Successfully added {len(chunks)} chunks from {filename}")
            else:
                self.logger.error(f"Failed to add chunks from {filename}")
            
            return success
            
        except Exception as e:
            self.logger.error(f"Error adding document {filename}: {str(e)}")
            return False
    
    def build_index(self) -> bool:
        """
        Build the vector search index
        
        Returns:
            True if successful, False otherwise
        """
        try:
            # Vector store automatically builds index when documents are added
            # This method is kept for future optimization needs
            stats = self.vector_store.get_stats()
            self.logger.info(f"Vector store stats: {stats}")
            return True
            
        except Exception as e:
            self.logger.error(f"Error building index: {str(e)}")
            return False
    
    def query(self, 
              question: str, 
              k: int = 5,
              max_tokens: int = 500,
              temperature: float = 0.7) -> Dict[str, Any]:
        """
        Answer a question using RAG
        
        Args:
            question: User question
            k: Number of documents to retrieve
            max_tokens: Maximum tokens for the response
            temperature: Temperature for text generation
            
        Returns:
            Dictionary with answer and source information
        """
        try:
            start_time = time.time()
            
            # Step 1: Retrieve relevant documents
            retrieved_docs = self.vector_store.search(question, k=k)
            
            if not retrieved_docs:
                return {
                    "answer": "I couldn't find any relevant information in the uploaded documents to answer your question.",
                    "sources": [],
                    "retrieval_time": time.time() - start_time
                }
            
            # Step 2: Prepare context
            context = self._prepare_context(retrieved_docs)
            
            # Step 3: Generate answer
            answer = self._generate_answer(question, context, max_tokens, temperature)
            
            # Step 4: Prepare sources
            sources = [
                {
                    "filename": doc["filename"],
                    "chunk_id": doc["id"],
                    "text_preview": doc["text"][:200] + "..." if len(doc["text"]) > 200 else doc["text"],
                    "similarity_score": doc.get("similarity_score", 0.0)
                }
                for doc in retrieved_docs
            ]
            
            response_time = time.time() - start_time
            
            return {
                "answer": answer,
                "sources": sources,
                "retrieval_time": response_time,
                "num_documents_retrieved": len(retrieved_docs)
            }
            
        except Exception as e:
            self.logger.error(f"Error in query processing: {str(e)}")
            return {
                "answer": f"Error processing your question: {str(e)}",
                "sources": [],
                "retrieval_time": 0.0
            }
    
    def _prepare_context(self, retrieved_docs: List[Dict[str, Any]]) -> str:
        """Prepare context from retrieved documents"""
        context_parts = []
        
        for i, doc in enumerate(retrieved_docs, 1):
            context_part = f"[Document {i} - {doc['filename']}, Chunk {doc['id']}]:\n{doc['text']}\n"
            context_parts.append(context_part)
        
        return "\n".join(context_parts)
    
    def _generate_answer(self, question: str, context: str, max_tokens: int, temperature: float) -> str:
        """Generate answer using available AI model"""
        try:
            if not self.use_local and hasattr(self, 'text_model') and self.text_model:
                # Use Gemini API
                return self._generate_with_gemini(question, context, max_tokens, temperature)
            else:
                # Use local model (simplified fallback)
                return self._generate_local_response(question, context)
                
        except Exception as e:
            self.logger.error(f"Error generating answer: {str(e)}")
            return f"I apologize, but I encountered an error while generating the answer: {str(e)}"
    
    def _generate_with_gemini(self, question: str, context: str, max_tokens: int, temperature: float) -> str:
        """Generate answer using Google Gemini"""
        prompt = f"""
Based on the following context from uploaded documents, please answer the question.

Context:
{context}

Question: {question}

Please provide a comprehensive answer based solely on the information in the context. If the context doesn't contain relevant information to answer the question, please say so clearly.
"""
        
        try:
            response = self.text_model.generate_content(
                prompt,
                generation_config={
                    "temperature": temperature,
                    "max_output_tokens": max_tokens
                }
            )
            return response.text
            
        except Exception as e:
            self.logger.error(f"Error with Gemini generation: {str(e)}")
            return f"Error generating response with AI model: {str(e)}"
    
    def _generate_local_response(self, question: str, context: str) -> str:
        """Generate response using local model (simplified implementation)"""
        # This is a simplified local response generator
        # In a real implementation, you would use a local LLM like Ollama
        
        # Check if question keywords appear in context
        question_words = question.lower().split()
        relevant_sentences = []
        
        context_sentences = context.split('.')
        for sentence in context_sentences:
            if any(word in sentence.lower() for word in question_words):
                relevant_sentences.append(sentence.strip())
        
        if relevant_sentences:
            return f"Based on the uploaded documents, here are the relevant findings:\n\n" + \
                   "\n".join(f"• {sentence}" for sentence in relevant_sentences[:3]) + \
                   "\n\nNote: For more detailed responses, please configure a local LLM or API access."
        else:
            return "I found some context in the uploaded documents, but I need additional AI processing capabilities to provide a detailed answer. Please try using a local LLM setup (like Ollama) or configure an API key for cloud-based AI models."
    
    def get_pipeline_stats(self) -> Dict[str, Any]:
        """Get comprehensive pipeline statistics"""
        try:
            doc_stats = self.document_processor.get_document_stats()
            vector_stats = self.vector_store.get_stats()
            
            return {
                "documents": doc_stats,
                "vector_store": vector_stats,
                "configuration": {
                    "use_local": self.use_local,
                    "has_api_key": bool(self.api_key),
                    "gemini_available": GEMINI_AVAILABLE,
                    "local_embeddings_available": LOCAL_EMBEDDINGS_AVAILABLE
                }
            }
            
        except Exception as e:
            self.logger.error(f"Error getting pipeline stats: {str(e)}")
            return {"error": str(e)}
    
    def clear_pipeline(self):
        """Clear all data from the pipeline"""
        try:
            self.document_processor.clear_documents()
            self.vector_store.clear()
            self.logger.info("Pipeline cleared successfully")
            
        except Exception as e:
            self.logger.error(f"Error clearing pipeline: {str(e)}")
    
    def save_pipeline(self, filepath: str) -> bool:
        """Save pipeline state to disk"""
        try:
            success = self.vector_store.save(filepath)
            if success:
                # Save additional pipeline metadata
                metadata = {
                    "api_key": self.api_key,
                    "use_local": self.use_local,
                    "timestamp": time.time()
                }
                
                import pickle
                with open(f"{filepath}_metadata.pkl", "wb") as f:
                    pickle.dump(metadata, f)
                
                self.logger.info(f"Pipeline saved to {filepath}")
            
            return success
            
        except Exception as e:
            self.logger.error(f"Error saving pipeline: {str(e)}")
            return False