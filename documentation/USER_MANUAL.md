# User Manual

## 1. Home Dashboard
Displays real-time metrics (Uploaded Documents, Indexed Chunks, Chat Messages, Average Quiz Score), a Plotly bar chart of chunks per document, a quiz score trend line chart, and your recent study activity log.

## 2. Document Upload & Processing Status
1. Navigate to **Document Upload & Status** in the sidebar.
2. Upload one or more files (`.pdf`, `.docx`, `.pptx`, `.txt`, `.csv`, `.png`, `.jpg`, `.jpeg`, `.bmp`, `.tiff`; max 50 MB each).
3. Click **Process & Index Uploaded Documents**.
4. Review the processing table showing **File Name**, **File Type**, **File Size**, **Pages**, **Extraction Status**, **Processing Status**, and whether **OCR** ran on scanned pages.

## 3. Intelligent Document Chat
1. Navigate to **Intelligent Chat**.
2. Optionally filter to specific documents using **Filter Study Materials**.
3. Switch **Response Language** (`English` or `Hindi`) in the sidebar, or ask directly in Hindi (e.g., *"Explain this in Hindi"*).
4. Use **Quick Study Actions** (e.g., *"Summarize this chapter concisely"*, *"Explain this in simple English"*, *"Give real-world examples"*) or type your own question.
5. Expand **Source Citations** beneath any answer to verify the exact **Document Name**, **Page Number**, **Heading**, **Relevance Score**, and **Extracted Passage**.
6. If a question cannot be answered from your documents, the assistant explicitly states that the information is unavailable instead of guessing.

## 4. Notes Generator & Export
1. Open **Notes Generator**.
2. Choose one of 6 formats: *Short Notes*, *Detailed Notes*, *Chapter Summaries*, *Important Definitions*, *Key Concepts*, or *Exam-Oriented Notes*.
3. Optionally specify a chapter or topic focus, then click **Generate Study Notes**.
4. Export the generated notes as **DOCX** or **PDF**.

## 5. MCQ Generator & Interactive Quiz
1. Open **MCQ Generator**, choose question count (3–15), difficulty (*Easy*, *Medium*, *Hard*), and optional topic, then click **Generate MCQs**.
2. Switch to **Quiz Interface** to take those questions interactively (or generate a fresh quiz directly).
3. Submit your answers to view your **Score (%)**, **Grade**, **Matplotlib Answer Breakdown**, and per-question explanations with source references.

## 6. Viva Preparation
Open **Viva Preparation**, select *Mixed*, *Basic*, *Intermediate*, *Advanced*, or *Technical*, and generate oral exam questions with crisp model answers, explanations, and source references.

## 7. Document Library & Settings
- **Document Library**: Inspect indexed documents or click **Delete** to remove a document from both SQLite and the FAISS vector index.
- **Settings**: Update your learner profile, default language, active Ollama model, `Top-K`, relevance threshold, and hybrid search toggle.
