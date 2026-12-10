# StudyBuddy: PDF Question Answering (RAG)

Upload PDFs and ask questions in English or Bangla. Answers come only from your documents and include page citations.

**Live demo / screenshots:** [add here]

> Learning and portfolio project. Answers can contain mistakes, so check the cited pages.

## Features
- Multiple PDFs, automatic indexing with a progress bar, index saved to disk
- Retrieval with multilingual embeddings (intfloat/multilingual-e5-small)
- Streaming answers with page citation badges and a "View source text" panel
- Replies in the language of the question (English or Bangla)
- Says so when the answer is not in the documents
- Clear chat and download chat
- Black and white dark theme
- Runs in Docker

## How it works
1. PDF text is split into overlapping passages, page by page.
2. Each passage is turned into an embedding (a list of numbers that captures meaning).
3. Your question is embedded too, and the 5 closest passages are found by cosine similarity.
4. Those passages go to an LLM with strict instructions to answer only from them and cite pages.

## Run locally
```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
set LLM_API_KEY=your_key
set LLM_BASE_URL=https://api.groq.com/openai/v1
set LLM_MODEL=llama-3.3-70b-versatile
streamlit run app.py
```

## Run with Docker
Create a `.env` file (never commit it):
```
LLM_API_KEY=your_key
LLM_BASE_URL=https://api.groq.com/openai/v1
LLM_MODEL=llama-3.3-70b-versatile
```
Then:
```
docker build -t studybuddy .
docker run -d --name studybuddy -p 8501:8501 --env-file .env studybuddy
```
Open http://localhost:8501. Add `-v studybuddy_cache:/app/cache` to keep indexes between container restarts.

## Known limitations
- Scanned PDFs (images) have no text and need OCR, which is not included.
- Bangla PDFs made with some legacy fonts extract as garbled text, so retrieval will be poor for those files.
- Tables and charts are not understood, only text.
- Free API tiers have daily limits.

## Next steps
- OCR for scanned PDFs
- A test set of 15 questions to measure answer quality
- Hybrid search (keywords plus embeddings)
