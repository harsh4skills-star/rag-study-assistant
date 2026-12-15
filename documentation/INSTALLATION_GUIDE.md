# Installation Guide

## 1. System Requirements

- **Operating System**: Windows 10/11, Linux, or macOS
- **Python**: 3.10 or higher
- **RAM**: 8 GB minimum (16 GB recommended)
- **GPU (Optional)**: NVIDIA CUDA GPU (tested on NVIDIA T600 4 GB VRAM) or CPU-only fallback
- **Disk Space**: ~4 GB free for Python libraries, `all-MiniLM-L6-v2`, and a 3B quantized Ollama model

## 2. Step-by-Step Setup

### Step 1: Verify Python
```powershell
python --version
```

### Step 2: Install Python Packages
```powershell
pip install -r requirements.txt
```

### Step 3: Download NLP Language Resources
```powershell
python -m spacy download en_core_web_sm
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('stopwords')"
```

### Step 4: Configure OCR (Optional Tesseract Binary)
The application automatically uses **RapidOCR** (`rapidocr-onnxruntime`) out-of-the-box if Tesseract is not installed. To enable **Tesseract OCR** as primary engine on Windows:
1. Install Tesseract OCR to `C:\Program Files\Tesseract-OCR\tesseract.exe`.
2. Or set `TESSERACT_CMD` inside `.env`.

### Step 5: Install and Configure Ollama (Local LLM)
1. Download and install Ollama from `https://ollama.com`.
2. Pull an open-weight model matched to your hardware:
   - **4 GB VRAM GPUs (e.g., NVIDIA T600 / GTX 1650)**:
     ```powershell
     ollama pull qwen2.5:3b
     # or ultra-lightweight:
     ollama pull qwen2.5:1.5b
     ```
   - **8+ GB VRAM GPUs**:
     ```powershell
     ollama pull qwen2.5:7b
     ollama pull llama3.1:8b
     ```
3. Verify installed models:
   ```powershell
   ollama list
   ```

### Step 6: Configure `.env`
```powershell
copy .env.example .env
```
Edit `OLLAMA_MODEL` in `.env` to match a tag from `ollama list` (default: `llmgpu:latest`). Keeping `OLLAMA_NUM_CTX=4096` prevents VRAM overflow on 4 GB GPUs.

### Step 7: Run Tests and Launch App
```powershell
pytest -v
streamlit run app.py
```
Open the local URL printed by Streamlit (typically `http://localhost:8501`).
