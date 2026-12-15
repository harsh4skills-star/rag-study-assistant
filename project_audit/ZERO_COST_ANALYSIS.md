# Zero-Cost Feasibility Analysis (`ZERO_COST_ANALYSIS.md`)

Your goal is to make **EDUJARVIS** free for students. Here is a realistic, engineering-accurate assessment of what is already zero-cost, what breaks or incurs real money at public scale, and what hardware/hosting is required.

---

## 1. Current Paid API Dependencies

**Good news: Currently ZERO.**
- The codebase makes **no calls** to OpenAI, Anthropic, Google Gemini API, Cohere, Pinecone, or any paid SaaS API.
- Every active AI component runs locally:
  - **LLM:** Ollama (local daemon)
  - **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2` (open-source Apache-2.0)
  - **Vector Store:** `faiss-cpu` (open-source MIT)
  - **Lexical Search:** `rank-bm25` (open-source Apache-2.0)
  - **OCR:** `rapidocr-onnxruntime` / Tesseract OCR (open-source Apache-2.0)
  - **Database:** SQLite (built into Python)

---

## 2. Which Models Can Run Locally (Offline / Student PC)

| Component | Current Model / Library | Free Local Alternative / Upgrade | Hardware Needed (Local PC) |
| --- | --- | --- | --- |
| **LLM** | Ollama (`llmgpu:latest` / `qwen2.5:3b` / `phi4:14b` / `Qwen3-8B-GGUF`) | `qwen2.5:1.5b` or `qwen2.5:3b` (English+basic Hindi), `llama3.2:3b`, `gemma2:2b` | **1.5B–3B Q4:** 4 GB VRAM GPU (e.g., NVIDIA T600/GTX 1650) or 8 GB RAM CPU (slower: 5–20s/reply). **7B–14B:** 8–12 GB VRAM. |
| **Embeddings** | `all-MiniLM-L6-v2` (384-d, ~90 MB) | For better **English + Hindi** cross-lingual retrieval: `BAAI/bge-m3` (2.2 GB, heavier) or `intfloat/multilingual-e5-small` (470 MB, 384-d) | Runs cleanly on CPU or any GPU (~0.5–1 GB RAM). |
| **OCR** | Tesseract + `rapidocr-onnxruntime` | Add Tesseract `hin` traineddata (`tesseract-ocr-hin`) or PaddleOCR/EasyOCR for Hindi scans | CPU-only (~300–500 MB RAM). |
| **Voice STT (Future)** | Not implemented | `faster-whisper` (`tiny`/`base` ~150 MB) or Web Speech API (browser-side, zero server cost) | CPU or small GPU. |
| **Voice TTS (Future)** | Not implemented | `edge-tts` (free Microsoft Edge TTS endpoint, requires internet, unofficial), `piper-tts` (local offline ONNX), or browser `window.speechSynthesis` (zero server cost) | Negligible CPU/RAM. |

---

## 3. Honest Reality Check: Local Free vs Public Web Deployment Free

**Critical distinction:** Running locally on a student's own laptop is **100% free ($0)**. Deploying a **public website** for hundreds or thousands of students is **NOT realistically completely free** without strict limits or external API free tiers.

### Why Public Hosting Costs Money
1. **LLM Inference is the Bottleneck:**
   - Streamlit Community Cloud (free tier) gives only **~1 GB RAM and shared CPU, no GPU**. You **cannot** run Ollama (`qwen2.5:3b` alone needs ~2.5–3.5 GB RAM + PyTorch + SentenceTransformers ~1 GB + RapidOCR ~0.5 GB = **~5–6 GB RAM minimum**).
   - Hugging Face Spaces free tier gives **16 GB RAM / 2 vCPU (no GPU)**. It can load `all-MiniLM-L6-v2` + FAISS + RapidOCR, **but running a 3B LLM on 2 shared vCPUs takes 30–120+ seconds per response** and cannot serve concurrent students.
   - Cloud GPU servers (RunPod, Vast.ai, AWS/GCP/Azure T4/L4) cost roughly **\$150–\$500+/month** for 24/7 hosting, or **\$0.20–\$0.70/hour** serverless/on-demand.
2. **Vector & File Storage:**
   - Current architecture stores `faiss.index` and `study_assistant.db` on **local disk**. Ephemeral free PaaS containers (Render free, Fly, HF Spaces without persistent storage) **wipe uploaded data on restart/sleep**.
3. **Free-Tier Cloud LLM APIs Have Rate Limits:**
   - Services like **Groq** (free developer tier), **Google Gemini AI Studio** (free tier), **OpenRouter** (`:free` models), or **Cerebras** allow zero-cost prototyping, **but impose strict RPM/TPM/RPD quotas** and cannot guarantee unlimited free public traffic for a large student base without rate-limiting, BYOK (Bring Your Own Key), or paid upgrades.

---

## 4. Realistic Zero-Cost / Near-Zero-Cost Deployment Strategies

| Strategy | Actual Cost | Pros | Cons / Limitations |
| --- | --- | --- | --- |
| **Option A: Distributable Desktop / Local App** *(Package current app + Ollama setup script or Electron/PyInstaller)* | **\$0 forever** | 100% private, zero server bills, works offline on student laptops/lab PCs. | Students with weak 4 GB RAM laptops or phones cannot run local 3B LLMs smoothly; harder onboarding than a URL. |
| **Option B: Hybrid Free-Tier Web App** *(Frontend/Backend on Render/HF Spaces + Free-tier LLM API like Groq/Gemini with strict per-user daily caps)* | **\$0 to start** *(until free quota/storage exceeded)* | Works on mobile phones & low-end Chromebooks; fast (< 2s) LLM responses. | Subject to provider rate limits, privacy policy changes, and sleeping free-tier servers; needs user auth + quotas immediately. |
| **Option C: Campus / Lab Self-Hosted Server** *(Run on 1 college GPU workstation e.g. RTX 3060 12GB / T4 behind Cloudflare Tunnel)* | **\$0 cloud fee** *(uses existing lab hardware + electricity)* | Full control, fast local Ollama/vLLM, serves ~10–30 concurrent campus students. | Single point of failure; requires IT maintenance and GPU hardware. |

### Verdict on Public "Completely Free" Claim
Public deployment **cannot be guaranteed 100% free at scale**. You can offer EDUJARVIS **completely free as a local/offline desktop app**, or **free for small/quota-capped public usage** using free-tier cloud inference APIs + per-user rate limits, or **free within a university LAN/lab server**.
