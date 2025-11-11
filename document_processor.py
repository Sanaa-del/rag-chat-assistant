import os
import PyPDF2
import docx
import chardet
from bs4 import BeautifulSoup
import re
from typing import List, Dict, Any, Tuple
import nltk
from nltk.tokenize import sent_tokenize
import logging

# Download required NLTK data
try:
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)
except:
    pass

class DocumentProcessor:
    """Handles document parsing and text chunking for RAG system"""
    
    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 100):
        """
        Initialize document processor
        
        Args:
            chunk_size: Maximum number of characters per chunk
            chunk_overlap: Number of characters to overlap between chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.documents = []
        
    def extract_text_from_pdf(self, file_path: str) -> str:
        """Extract text from PDF file"""
        try:
            text = ""
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page in pdf_reader.pages:
                    text += page.extract_text() + "\n"
            return text.strip()
        except Exception as e:
            logging.error(f"Error extracting text from PDF {file_path}: {str(e)}")
            return ""
    
    def extract_text_from_docx(self, file_path: str) -> str:
        """Extract text from DOCX file"""
        try:
            doc = docx.Document(file_path)
            text = []
            for paragraph in doc.paragraphs:
                text.append(paragraph.text)
            return "\n".join(text).strip()
        except Exception as e:
            logging.error(f"Error extracting text from DOCX {file_path}: {str(e)}")
            return ""
    
    def extract_text_from_txt(self, file_path: str) -> str:
        """Extract text from TXT file with encoding detection"""
        try:
            # Detect encoding
            with open(file_path, 'rb') as file:
                raw_data = file.read()
                encoding = chardet.detect(raw_data)['encoding']
            
            # Read with detected encoding
            with open(file_path, 'r', encoding=encoding) as file:
                return file.read().strip()
        except Exception as e:
            logging.error(f"Error extracting text from TXT {file_path}: {str(e)}")
            return ""
    
    def extract_text_from_html(self, file_path: str) -> str:
        """Extract text from HTML file"""
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                content = file.read()
            
            # Parse HTML and extract text
            soup = BeautifulSoup(content, 'html.parser')
            
            # Remove script and style elements
            for script in soup(["script", "style"]):
                script.decompose()
            
            # Get text
            text = soup.get_text()
            
            # Clean up whitespace
            lines = (line.strip() for line in text.splitlines())
            chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
            text = ' '.join(chunk for chunk in chunks if chunk)
            
            return text
        except Exception as e:
            logging.error(f"Error extracting text from HTML {file_path}: {str(e)}")
            return ""
    
    def process_file(self, file_path: str, filename: str) -> List[Dict[str, Any]]:
        """
        Process a single file and return chunks
        
        Args:
            file_path: Path to the file
            filename: Name of the file
            
        Returns:
            List of document chunks with metadata
        """
        # Extract text based on file extension
        file_ext = os.path.splitext(filename)[1].lower()
        
        if file_ext == '.pdf':
            text = self.extract_text_from_pdf(file_path)
        elif file_ext == '.docx':
            text = self.extract_text_from_docx(file_path)
        elif file_ext == '.txt':
            text = self.extract_text_from_txt(file_path)
        elif file_ext == '.html':
            text = self.extract_text_from_html(file_path)
        else:
            logging.warning(f"Unsupported file type: {file_ext}")
            return []
        
        if not text:
            return []
        
        # Split into chunks
        chunks = self.chunk_text(text, filename)
        
        # Add chunks to documents list
        self.documents.extend(chunks)
        
        return chunks
    
    def chunk_text(self, text: str, filename: str) -> List[Dict[str, Any]]:
        """
        Split text into overlapping chunks
        
        Args:
            text: Text to chunk
            filename: Source filename
            
        Returns:
            List of text chunks with metadata
        """
        chunks = []
        
        # Use sentence tokenizer for better context preservation
        try:
            sentences = sent_tokenize(text)
        except:
            # Fallback to simple text splitting
            sentences = re.split(r'[.!?]+', text)
        
        current_chunk = ""
        chunk_id = 0
        
        for sentence in sentences:
            # Check if adding this sentence would exceed chunk size
            if len(current_chunk) + len(sentence) + 1 > self.chunk_size:
                if current_chunk:
                    # Create chunk
                    chunk = {
                        "id": chunk_id,
                        "text": current_chunk.strip(),
                        "filename": filename,
                        "char_count": len(current_chunk),
                        "word_count": len(current_chunk.split())
                    }
                    chunks.append(chunk)
                    chunk_id += 1
                
                # Start new chunk with overlap
                words = current_chunk.split()[-self.chunk_overlap//5:]  # Approximate word-based overlap
                current_chunk = " ".join(words) + " " + sentence
            else:
                if current_chunk:
                    current_chunk += " " + sentence
                else:
                    current_chunk = sentence
        
        # Add the last chunk
        if current_chunk.strip():
            chunk = {
                "id": chunk_id,
                "text": current_chunk.strip(),
                "filename": filename,
                "char_count": len(current_chunk),
                "word_count": len(current_chunk.split())
            }
            chunks.append(chunk)
        
        return chunks
    
    def get_all_documents(self) -> List[Dict[str, Any]]:
        """Get all processed document chunks"""
        return self.documents
    
    def clear_documents(self):
        """Clear all documents from memory"""
        self.documents = []
    
    def get_document_stats(self) -> Dict[str, Any]:
        """Get statistics about processed documents"""
        if not self.documents:
            return {
                "total_chunks": 0,
                "total_characters": 0,
                "total_words": 0,
                "files_processed": 0
            }
        
        filenames = set(doc["filename"] for doc in self.documents)
        
        return {
            "total_chunks": len(self.documents),
            "total_characters": sum(doc["char_count"] for doc in self.documents),
            "total_words": sum(doc["word_count"] for doc in self.documents),
            "files_processed": len(filenames),
            "filenames": list(filenames),
            "average_chunk_size": sum(doc["char_count"] for doc in self.documents) / len(self.documents)
        }