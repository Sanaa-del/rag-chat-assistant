#!/usr/bin/env python3
"""
Setup script for RAG Document Q&A System
"""
import os
import sys
import subprocess
import platform

def run_command(command):
    """Run a command and return the result"""
    try:
        result = subprocess.run(command, shell=True, check=True, 
                              capture_output=True, text=True)
        return result.stdout.strip()
    except subprocess.CalledProcessError as e:
        print(f"Error running command: {command}")
        print(f"Error: {e.stderr}")
        return None

def check_python_version():
    """Check if Python version is compatible"""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ Python 3.8 or higher is required!")
        return False
    print(f"✅ Python {version.major}.{version.minor}.{version.micro} is compatible")
    return True

def install_dependencies():
    """Install required dependencies"""
    print("\n📦 Installing dependencies...")
    
    # Upgrade pip first
    print("Upgrading pip...")
    run_command(f"{sys.executable} -m pip install --upgrade pip")
    
    # Install from requirements.txt
    if os.path.exists("requirements.txt"):
        print("Installing from requirements.txt...")
        result = run_command(f"{sys.executable} -m pip install -r requirements.txt")
        if result is None:
            print("❌ Failed to install dependencies from requirements.txt")
            return False
    else:
        print("❌ requirements.txt not found!")
        return False
    
    print("✅ Dependencies installed successfully")
    return True

def setup_directories():
    """Create necessary directories"""
    print("\n📁 Creating directories...")
    
    directories = [
        "cache",
        "vector_store", 
        "logs",
        "uploads"
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"✅ Created directory: {directory}")
    
    return True

def download_nltk_data():
    """Download required NLTK data"""
    print("\n📚 Downloading NLTK data...")
    
    try:
        import nltk
        nltk.download('punkt', quiet=True)
        nltk.download('punkt_tab', quiet=True)
        nltk.download('stopwords', quiet=True)
        print("✅ NLTK data downloaded")
        return True
    except Exception as e:
        print(f"⚠️  Warning: Could not download NLTK data: {e}")
        return False

def download_spacy_model():
    """Download spaCy model (optional)"""
    print("\n🔤 Setting up spaCy (optional)...")
    
    try:
        # Check if spaCy is installed
        import spacy
        print("✅ spaCy is available")
        
        # Try to load a model
        try:
            nlp = spacy.load("en_core_web_sm")
            print("✅ spaCy English model is available")
        except OSError:
            print("📥 Downloading spaCy English model...")
            run_command(f"{sys.executable} -m spacy download en_core_web_sm")
            print("✅ spaCy English model downloaded")
        
        return True
    except ImportError:
        print("⚠️  spaCy not installed (optional)")
        return True

def create_env_file():
    """Create .env file template"""
    print("\n🔧 Creating environment configuration...")
    
    env_content = """# RAG Application Environment Configuration
# Copy this file to .env and fill in your API keys

# Google Gemini API Key (optional - for cloud-based AI)
GEMINI_API_KEY=your_gemini_api_key_here

# OpenAI API Key (alternative to Gemini)
OPENAI_API_KEY=your_openai_api_key_here

# Hugging Face Token (optional - for accessing premium models)
HUGGINGFACE_TOKEN=your_hf_token_here

# Application Settings
USE_LOCAL_MODELS=true
DEBUG=false
"""
    
    with open(".env.template", "w") as f:
        f.write(env_content)
    
    print("✅ Created .env.template file")
    print("💡 Copy .env.template to .env and add your API keys")
    
    return True

def test_installation():
    """Test if the installation works"""
    print("\n🧪 Testing installation...")
    
    try:
        # Test core imports
        import streamlit
        print("✅ Streamlit imported successfully")
        
        import faiss
        print("✅ FAISS imported successfully")
        
        import numpy
        print("✅ NumPy imported successfully")
        
        try:
            from sentence_transformers import SentenceTransformer
            print("✅ Sentence Transformers imported successfully")
        except ImportError:
            print("⚠️  Sentence Transformers not available (will use local fallback)")
        
        try:
            import google.generativeai
            print("✅ Google Generative AI imported successfully")
        except ImportError:
            print("⚠️  Google Generative AI not available (optional)")
        
        return True
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False

def main():
    """Main setup function"""
    print("🚀 RAG Document Q&A System Setup")
    print("=" * 50)
    
    # Check Python version
    if not check_python_version():
        sys.exit(1)
    
    # Install dependencies
    if not install_dependencies():
        print("❌ Failed to install dependencies")
        sys.exit(1)
    
    # Setup directories
    if not setup_directories():
        print("❌ Failed to create directories")
        sys.exit(1)
    
    # Download NLTK data
    download_nltk_data()
    
    # Setup spaCy
    download_spacy_model()
    
    # Create environment template
    create_env_file()
    
    # Test installation
    if not test_installation():
        print("❌ Installation test failed")
        print("💡 Some optional dependencies might be missing")
    
    print("\n🎉 Setup completed successfully!")
    print("\nNext steps:")
    print("1. Copy .env.template to .env and add your API keys (optional)")
    print("2. Run: streamlit run app.py")
    print("3. Open your browser to the provided URL")
    
    if platform.system() == "Darwin":  # macOS
        print("\n💡 Tip: On macOS, you might need to install OpenBLAS for FAISS:")
        print("   brew install openblas")
    
    print("\n📚 For more information, see README.md")

if __name__ == "__main__":
    main()