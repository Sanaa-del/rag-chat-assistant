# 🚀 Quick Start Guide

## Get Started in 3 Steps

### 1. Install Dependencies
```bash
# Option A: Run the setup script
python setup.py

# Option B: Manual installation
pip install -r requirements.txt
```

### 2. Run the Application
```bash
# Option A: Use the quick start script (recommended)
./run.sh          # On macOS/Linux
run.bat           # On Windows

# Option B: Direct Streamlit command
streamlit run app.py
```

### 3. Use the App
1. **Open Browser**: Navigate to `http://localhost:8501`
2. **Upload Documents**: Drag & drop PDF, TXT, or DOCX files
3. **Ask Questions**: Type questions about your documents
4. **Get Answers**: Receive AI-powered responses with source citations

## 🎯 Try It Now!

Upload the included `demo_document.txt` to test the system:

### Sample Questions to Try:
- "What is RAG?"
- "How does the vector search work?"
- "What are the key features of this system?"
- "What file formats are supported?"

## 💡 Pro Tips

### Free Mode (No API Keys Needed)
- The app works completely free with local models
- No Google Gemini or OpenAI API keys required
- Basic text matching and retrieval will work

### Enhanced Mode (With API Keys)
- Get better AI responses with Google Gemini API
- Get your free API key at: https://aistudio.google.com
- Add to `.env` file: `GEMINI_API_KEY=your_key_here`

### Performance Tips
- Keep documents under 50MB for best performance
- Use clear, well-formatted documents
- Try different phrasings if answers aren't satisfactory
- Use specific questions rather than vague ones

## 🔧 Troubleshooting

**Import Errors?**
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**FAISS Issues on macOS?**
```bash
brew install openblas
```

**Slow Performance?**
- Use local models (faster than API calls)
- Reduce chunk size in settings
- Process fewer documents at once

**Still Having Issues?**
Check the full README.md for detailed troubleshooting guide.

## 📁 What You'll See

```
rag_app/
├── app.py              # Main Streamlit application
├── config.py           # Configuration settings
├── document_processor.py # File processing module
├── vector_store.py     # FAISS vector database
├── rag_pipeline.py     # RAG orchestration
├── requirements.txt    # Dependencies
├── setup.py            # Automated setup
├── demo_document.txt   # Test document
├── run.sh / run.bat    # Quick start scripts
└── README.md           # Full documentation
```

## 🎉 You're Ready!

Your RAG Document Q&A system is ready to use. Enjoy exploring your documents with AI-powered insights!