# RAG Document Q&A System

A powerful, free RAG (Retrieval-Augmented Generation) application built with Streamlit, FAISS, and support for both local and cloud-based AI models. Upload documents and ask questions about their content with AI-powered retrieval and generation.

![RAG System Overview](https://img.shields.io/badge/Built%20with-Streamlit-red?style=for-the-badge)
![AI Powered](https://img.shields.io/badge/AI-Powered-blue?style=for-the-badge)
![Open Source](https://img.shields.io/badge/Open%20Source-green?style=for-the-badge)

## 🌟 Features

- **📚 Multi-Format Support**: PDF, TXT, DOCX, HTML files
- **🔍 Semantic Search**: FAISS-powered vector similarity search
- **🤖 AI Models**: Support for Google Gemini, OpenAI, and local models
- **💬 Interactive Chat**: Real-time Q&A with conversation history
- **📖 Source Citations**: Get answers with document source references
- **🆓 Completely Free**: Local models work without any API costs
- **⚡ Fast Setup**: One-command installation and deployment
- **🎨 Clean UI**: Professional Streamlit interface

## 🚀 Quick Start

### 1. Installation

```bash
# Clone or download the project
cd rag_app

# Run the setup script
python setup.py

# Or install manually
pip install -r requirements.txt
```

### 2. Run the Application

```bash
streamlit run app.py
```

### 3. Use the App

1. **Upload Documents**: Drag and drop or select PDF, TXT, or DOCX files
2. **Ask Questions**: Type questions about your documents
3. **Get Answers**: Receive AI-generated answers with source citations
4. **Chat Continuously**: Ask follow-up questions in the same session

## 📋 Requirements

### Minimum Requirements
- Python 3.8+
- 4GB RAM
- 2GB free disk space

### Dependencies
- streamlit >= 1.28.0
- faiss-cpu >= 1.7.4
- numpy >= 1.21.0
- sentence-transformers >= 2.2.0 (for local embeddings)
- PyPDF2 >= 3.0.0 (for PDF processing)
- python-docx >= 0.8.11 (for Word documents)

### Optional (for Enhanced Features)
- google-generativeai >= 0.3.0 (for Gemini API)
- tiktoken >= 0.5.0 (for token counting)

## 🔧 Configuration

### Local Setup (Free)
The app works completely free with local models:
- Uses sentence-transformers for embeddings
- Basic text matching for question answering
- No API keys required

### Cloud Setup (Enhanced)
For better AI responses, add API keys:

#### Google Gemini (Recommended - Free Tier Available)
1. Get your API key from [Google AI Studio](https://aistudio.google.com)
2. Create `.env` file:
```bash
GEMINI_API_KEY=your_api_key_here
USE_LOCAL_MODELS=false
```

#### OpenAI Alternative
1. Get your API key from [OpenAI](https://platform.openai.com)
2. Add to `.env`:
```bash
OPENAI_API_KEY=your_api_key_here
USE_LOCAL_MODELS=false
```

## 🏗️ Architecture

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   Document      │    │   Vector Store   │    │  RAG Pipeline   │
│   Processor     │───▶│     (FAISS)      │───▶│   Orchestrator  │
│                 │    │                  │    │                 │
└─────────────────┘    └──────────────────┘    └─────────────────┘
         │                       │                       │
         ▼                       ▼                       ▼
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   File Upload   │    │   Embeddings     │    │  AI Response    │
│   Interface     │    │   Generation     │    │   Generation    │
│                 │    │                  │    │                 │
└─────────────────┘    └──────────────────┘    └─────────────────┘
```

### Core Components

1. **DocumentProcessor**: Extracts and chunks text from various file formats
2. **VectorStore**: FAISS-based semantic search and similarity matching
3. **RAGPipeline**: Orchestrates retrieval, context preparation, and answer generation
4. **Streamlit App**: User interface with chat, file upload, and configuration

## 📊 How It Works

### 1. Document Processing
- Uploaded files are processed to extract text
- Text is intelligently chunked with overlap for better context
- Chunks are stored with metadata (filename, chunk ID, word count)

### 2. Vector Embedding
- Each text chunk is converted to a numerical vector (embedding)
- Vectors capture semantic meaning of the text
- Vectors are stored in FAISS for fast similarity search

### 3. Question Answering
- User question is converted to an embedding
- FAISS finds the most similar document chunks
- Context from retrieved chunks is sent to AI model
- AI generates answer based on the retrieved context
- Answer includes source citations for transparency

## 🎯 Use Cases

- **Research & Analysis**: Analyze research papers, reports, or documents
- **Legal Review**: Query contracts, legal documents, or policies
- **Educational Support**: Study guides, textbooks, or course materials
- **Business Intelligence**: Analyze reports, meeting transcripts, or documentation
- **Content Analysis**: Extract insights from blogs, articles, or web content
- **Personal Knowledge Management**: Build Q&A systems for your documents

## 🛠️ Advanced Configuration

### Custom Chunk Size
Adjust text chunking for your specific use case:
- Smaller chunks (200-400): Better for precise questions
- Larger chunks (800-1200): Better for comprehensive context

### Model Settings
- **Temperature**: Controls creativity (0.0 = focused, 1.0 = creative)
- **Max Tokens**: Controls response length
- **Top-K Results**: Number of documents to retrieve for context

### Performance Optimization
- Use SSD storage for faster FAISS operations
- Increase RAM for handling larger document sets
- Consider upgrading to FAISS-GPU for better performance

## 🐛 Troubleshooting

### Common Issues

1. **Import Errors**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

2. **FAISS Installation Issues**
   ```bash
   # On macOS
   brew install openblas
   
   # On Ubuntu/Debian
   sudo apt-get install libopenblas-dev
   ```

3. **Memory Issues**
   - Reduce chunk size in configuration
   - Process fewer documents at once
   - Use chunked file processing for large documents

4. **Slow Performance**
   - Use local models for faster processing
   - Reduce search results (k parameter)
   - Consider using GPU acceleration

### Debug Mode
Add to your `.env` file:
```bash
DEBUG=true
LOG_LEVEL=DEBUG
```

## 📈 Performance Tips

1. **Document Preparation**
   - Clean, well-formatted documents work best
   - Remove unnecessary headers, footers, or metadata
   - Consider preprocessing text for better results

2. **Query Optimization**
   - Use specific, well-formed questions
   - Include relevant context in your questions
   - Try different phrasings if answers aren't satisfactory

3. **System Optimization**
   - Keep documents under 50MB each
   - Use shorter, focused documents for better precision
   - Regularly clear and rebuild the index for large document sets

## 🤝 Contributing

Contributions are welcome! Areas for improvement:

- Additional file format support (PowerPoint, Excel, etc.)
- Better local model integration (Ollama, Hugging Face)
- Enhanced UI/UX with custom themes
- Batch document processing
- Export functionality for Q&A sessions
- Multi-language support

## 📄 License

This project is open source and available under the MIT License.

## 🆘 Support

If you encounter issues:

1. Check the troubleshooting section
2. Verify your dependencies are correctly installed
3. Ensure your Python version is 3.8+
4. Check system requirements
5. Open an issue with error logs and system information

## 🔮 Future Enhancements

- **Multi-modal Support**: Images, audio, and video content
- **Real-time Collaboration**: Multiple users sharing sessions
- **Advanced Analytics**: Document insights and question patterns
- **API Integration**: REST API for external applications
- **Mobile App**: React Native or Flutter mobile application
- **Cloud Deployment**: Docker containers and cloud hosting guides

---

**Built with ❤️ for Document Intelligence and AI-Powered Q&A**