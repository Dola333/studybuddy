import base64
import hashlib
import io
import json
import os
import re
from pathlib import Path

import numpy as np
import streamlit as st
from openai import OpenAI
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

from auth import logout, require_login

# ---------- Settings ----------
EMBED_MODEL = "intfloat/multilingual-e5-small"  # English and Bangla
TOP_K = 5
CHUNK_WORDS = 180
CHUNK_STEP = 150
CACHE_DIR = Path(os.environ.get("CACHE_DIR", "cache"))
DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_MODEL = "openai/gpt-oss-120b"
# Set VISION_MODEL to a vision-capable model name from your provider's models page.
DEFAULT_VISION_MODEL = "qwen/qwen3.8-27b"
OCR_LANGS = os.environ.get("OCR_LANGS", "eng+ben")
WIN_TESSERACT = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

IMAGE_EXT = (".png", ".jpg", ".jpeg")
LANG_RULE = (
    "Always reply in the same language as the user's question: English for English, Bangla for Bangla. "
    "Never use Chinese unless the question is in Chinese."
)
ASK_SYSTEM = (
    "You are StudyBuddy, a patient tutor for school, college and university students. "
    "Answer using ONLY the study material provided: text excerpts labeled like [notes.pdf p.3], "
    "and any images attached to the question. "
    "Cite the label after every fact taken from an excerpt, for example [notes.pdf p.3]. "
    "If the answer is not in the material, say clearly that you could not find it in the uploaded material "
    "and do not guess. Explain simply and keep answers short, with short steps for maths or science. "
    + LANG_RULE
)
EXAMPLES = [
    "Summarize this material in 5 bullet points",
    "What are the key points?",
    "এই বিষয়ের সারাংশ বলো",
]

st.set_page_config(page_title="StudyBuddy", layout="centered", initial_sidebar_state="expanded")
st.markdown(
    """
    <style>
    #MainMenu, footer {visibility: hidden;}
    .block-container {padding-top: 2.2rem; max-width: 820px;}
    h1 {letter-spacing: -0.02em; font-weight: 700;}
    .badge {display: inline-block; border: 1px solid #fff; border-radius: 999px;
            padding: 2px 10px; margin: 2px 6px 2px 0; font-size: 0.78rem;}
    .hint {color: #9a9a9a; font-size: 0.9rem;}
    div.stButton > button, div.stFormSubmitButton > button {
        border: 1px solid #fff; border-radius: 10px; background: #000; color: #fff;}
    div.stButton > button:hover, div.stFormSubmitButton > button:hover {background: #fff; color: #000;}
    [data-testid="stChatInput"] {border-radius: 14px;}
    span[data-baseweb="tag"] {background: #222 !important; border: 1px solid #fff;}
    span[data-baseweb="tag"] span {color: #fff !important;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------- Reading files ----------
def windows(words):
    out = []
    for start in range(0, max(len(words), 1), CHUNK_STEP):
        piece = " ".join(words[start:start + CHUNK_WORDS])
        if len(piece) > 40:
            out.append(piece)
    return out


def chunk_pdf(name, data):
    reader = PdfReader(io.BytesIO(data))
    chunks = []
    for page_no, page in enumerate(reader.pages, start=1):
        for piece in windows((page.extract_text() or "").split()):
            chunks.append({"source": name, "loc": f"p.{page_no}", "text": piece})
    return chunks


def chunk_docx(name, data):
    from docx import Document

    doc = Document(io.BytesIO(data))
    parts = [p.text for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            parts.append(" | ".join(c.text.strip() for c in row.cells))
    words = " ".join(parts).split()
    chunks = []
    for n, start in enumerate(range(0, max(len(words), 1), CHUNK_STEP), start=1):
        piece = " ".join(words[start:start + CHUNK_WORDS])
        if len(piece) > 40:
            chunks.append({"source": name, "loc": f"part {n}", "text": piece})
    return chunks


def ocr_image(data):
    """Read text from an image. Returns '' if OCR is not available."""
    try:
        import pytesseract
        from PIL import Image, ImageOps
    except ImportError:
        return ""
    cmd = os.environ.get("TESSERACT_CMD")
    if cmd:
        pytesseract.pytesseract.tesseract_cmd = cmd
    elif os.name == "nt" and Path(WIN_TESSERACT).exists():
        pytesseract.pytesseract.tesseract_cmd = WIN_TESSERACT
    try:
        img = Image.open(io.BytesIO(data)).convert("L")
        longest = max(img.size)
        if longest < 2400:
            scale = 2400 / longest
            img = img.resize((int(img.width * scale), int(img.height * scale)), Image.LANCZOS)
        img = ImageOps.autocontrast(img)
    except Exception:
        return ""
    for lang in (OCR_LANGS, "eng"):
        try:
            return pytesseract.image_to_string(img, lang=lang)
        except Exception:
            continue
    return ""


def chunk_image(name, data):
    words = ocr_image(data).split()
    return [{"source": name, "loc": "image", "text": p} for p in windows(words)]


def to_data_uri(data):
    from PIL import Image

    img = Image.open(io.BytesIO(data)).convert("RGB")
    img.thumbnail((1280, 1280))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


# ---------- Index ----------
@st.cache_resource(show_spinner="Loading the embedding model...")
def get_embedder():
    return SentenceTransformer(EMBED_MODEL)


def build_index(files, progress):
    h = hashlib.sha256(("studybuddy-v2-" + EMBED_MODEL).encode())
    for name, data in files:
        h.update(name.encode())
        h.update(data)
    key = h.hexdigest()[:24]
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    meta_path, emb_path = CACHE_DIR / f"{key}.json", CACHE_DIR / f"{key}.npy"

    if meta_path.exists() and emb_path.exists():
        progress.progress(1.0, text="Loaded saved index")
        return json.loads(meta_path.read_text(encoding="utf-8")), np.load(emb_path)

    chunks = []
    for i, (name, data) in enumerate(files):
        progress.progress(i / max(len(files), 1), text=f"Reading {name}...")
        low = name.lower()
        if low.endswith(".pdf"):
            chunks += chunk_pdf(name, data)
        elif low.endswith(".docx"):
            chunks += chunk_docx(name, data)
        elif low.endswith(IMAGE_EXT):
            chunks += chunk_image(name, data)
    if not chunks:
        return [], np.zeros((0, 1))

    embedder = get_embedder()
    texts = ["passage: " + c["text"] for c in chunks]
    parts = []
    for i in range(0, len(texts), 16):
        parts.append(embedder.encode(texts[i:i + 16], normalize_embeddings=True))
        done = min(i + 16, len(texts))
        progress.progress(done / len(texts), text=f"Learning the material... {done}/{len(texts)}")
    emb = np.vstack(parts)

    meta_path.write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
    np.save(emb_path, emb)
    return chunks, emb


def retrieve(query, chunks, emb, k=TOP_K):
    if not chunks:
        return []
    q = get_embedder().encode(["query: " + query], normalize_embeddings=True)[0]
    top = np.argsort(-(emb @ q))[:k]
    return [chunks[i] for i in top]


def sample_context(chunks, emb, topic="", n=14):
    """Pick passages for summaries and quizzes: by topic if given, else spread across the material."""
    if topic.strip():
        return retrieve(topic, chunks, emb, k=n)
    if len(chunks) <= n:
        return list(chunks)
    idx = np.linspace(0, len(chunks) - 1, n).astype(int)
    return [chunks[i] for i in sorted(set(idx))]


def label(h):
    return f"{h['source']} {h['loc']}"


def context_text(hits):
    return "\n\n".join(f"[{label(h)}]\n{h['text']}" for h in hits)


# ---------- LLM ----------
def get_client(api_key):
    return OpenAI(api_key=api_key, base_url=os.environ.get("LLM_BASE_URL") or DEFAULT_BASE_URL)


def text_model():
    return os.environ.get("LLM_MODEL") or DEFAULT_MODEL


def vision_model():
    return os.environ.get("VISION_MODEL") or DEFAULT_VISION_MODEL


def complete(api_key, messages, max_tokens=3000):
    r = get_client(api_key).chat.completions.create(
        model=text_model(), max_tokens=max_tokens, messages=messages
    )
    return r.choices[0].message.content or ""


def stream_answer(api_key, question, hits, history, image_uris):
    context = context_text(hits) if hits else "(no text excerpts)"
    text = f"Excerpts:\n{context}\n\nQuestion: {question}"
    messages = [{"role": "system", "content": ASK_SYSTEM}]
    messages += [{"role": m["role"], "content": m["content"]} for m in history[-6:]]
    if image_uris:
        content = [{"type": "text", "text": text}]
        content += [{"type": "image_url", "image_url": {"url": u}} for u in image_uris]
        model = vision_model()
    else:
        content, model = text, text_model()
    messages.append({"role": "user", "content": content})
    stream = get_client(api_key).chat.completions.create(
        model=model, max_tokens=1500, messages=messages, stream=True
    )
    for part in stream:
        if part.choices and part.choices[0].delta.content:
            yield part.choices[0].delta.content


def parse_json(text):
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    s, e = text.find("{"), text.rfind("}")
    if s == -1 or e == -1:
        raise ValueError("The model did not return JSON. Please try again.")
    return json.loads(text[s:e + 1])


def friendly_error(e):
    msg = str(e)
    if "429" in msg or "rate" in msg.lower():
        return "The AI service is busy or the free limit was reached. Please wait a minute and try again."
    return f"The AI service returned an error: {msg[:300]}"


# ---------- UI helpers ----------
def show_sources(hits):
    seen = []
    for h in hits:
        if label(h) not in seen:
            seen.append(label(h))
    st.markdown("".join(f'<span class="badge">{s}</span>' for s in seen), unsafe_allow_html=True)
    with st.expander("View source text"):
        for h in hits:
            st.markdown(f"**{label(h)}**")
            st.caption(h["text"])


def chat_as_text(messages):
    return "\n".join(
        f"{'You' if m['role'] == 'user' else 'StudyBuddy'}: {m['content']}\n" for m in messages
    )


# ---------- Modes ----------
def render_ask(api_key, chunks, emb, images):
    st.markdown('<p class="hint">Answers come only from your material, with citations.</p>', unsafe_allow_html=True)

    attach = []
    if images:
        attach = st.multiselect(
            "Look at images directly (uses the vision model)", list(images.keys()), max_selections=3
        )

    if not st.session_state.messages:
        st.markdown("**Try a question**")
        cols = st.columns(len(EXAMPLES))
        for col, ex in zip(cols, EXAMPLES):
            if col.button(ex, use_container_width=True):
                st.session_state.pending = ex
                st.rerun()

    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("images"):
                st.caption("Images: " + ", ".join(m["images"]))
            if m.get("hits"):
                show_sources(m["hits"])

    question = st.chat_input("Ask a question about your material") or st.session_state.pending
    st.session_state.pending = None
    if not question:
        return

    with st.chat_message("user"):
        st.markdown(question)
    history = list(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("assistant"):
        if not chunks and not attach:
            st.warning("No text could be read from your files. Select an image above to ask about it directly.")
            st.stop()
        try:
            hits = retrieve(question, chunks, emb)
            uris = [to_data_uri(images[n]) for n in attach]
            with st.spinner("Thinking..."):
                gen = stream_answer(api_key, question, hits, history, uris)
            answer = st.write_stream(gen)
            if hits:
                show_sources(hits)
            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "hits": hits, "images": attach}
            )
        except Exception as e:
            st.error(friendly_error(e))


def render_quiz(api_key, chunks, emb):
    st.markdown('<p class="hint">Make a practice quiz from your uploaded material.</p>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    n = c1.slider("Questions", 3, 15, 5)
    level = c2.selectbox("Level", ["Easy", "Medium", "Hard"], index=1)
    lang = c3.selectbox("Language", ["English", "Bangla"])
    topic = st.text_input("Topic (optional)", placeholder="Leave empty to cover the whole material")

    if st.button("Create quiz"):
        hits = sample_context(chunks, emb, topic)
        prompt = (
            f"Write {n} multiple choice questions at {level} level for a student, using ONLY the material below. "
            f"Write the questions, options and explanations in {lang}. Each question has exactly 4 options and one "
            "correct answer. Put the correct answer at a varied position. "
            'Return ONLY JSON in this form: {"questions":[{"question":"...","options":["...","...","...","..."],'
            '"answer_index":0,"explanation":"short reason","source":"file p.3"}]}\n\n'
            f"Material:\n{context_text(hits)}"
        )
        try:
            with st.spinner("Writing your quiz..."):
                data = parse_json(complete(api_key, [{"role": "user", "content": prompt}], max_tokens=4000))
            good = []
            for q in data.get("questions", []):
                opts = q.get("options", [])
                ai = q.get("answer_index")
                if q.get("question") and len(opts) == 4 and isinstance(ai, int) and 0 <= ai < 4:
                    good.append(q)
            if not good:
                st.error("The quiz could not be created. Please try again.")
            else:
                st.session_state.quiz = good
                st.session_state.quiz_id = st.session_state.get("quiz_id", 0) + 1
                st.session_state.quiz_done = False
        except Exception as e:
            st.error(friendly_error(e))

    quiz = st.session_state.get("quiz")
    if not quiz:
        return
    qid = st.session_state.quiz_id
    with st.form(f"quiz_form_{qid}"):
        for i, q in enumerate(quiz):
            st.radio(f"{i + 1}. {q['question']}", q["options"], index=None, key=f"q{qid}_{i}")
        if st.form_submit_button("Submit answers"):
            st.session_state.quiz_done = True

    if st.session_state.get("quiz_done"):
        score = 0
        for i, q in enumerate(quiz):
            picked = st.session_state.get(f"q{qid}_{i}")
            correct = q["options"][q["answer_index"]]
            ok = picked == correct
            score += ok
            with st.expander(f"Question {i + 1}: {'Correct' if ok else 'Not correct'}", expanded=not ok):
                st.markdown(f"**Your answer:** {picked or 'No answer'}")
                st.markdown(f"**Correct answer:** {correct}")
                st.markdown(q.get("explanation", ""))
                if q.get("source"):
                    st.caption(f"Source: {q['source']}")
        st.markdown(f"### Score: {score} / {len(quiz)}")


def render_tools(api_key, chunks, emb):
    st.markdown('<p class="hint">Quick study tools for your material.</p>', unsafe_allow_html=True)
    lang = st.selectbox("Language", ["English", "Bangla"], key="tools_lang")
    topic = st.text_input("Topic (optional)", key="tools_topic", placeholder="Leave empty to cover the whole material")
    c1, c2 = st.columns(2)
    do_sum = c1.button("Summarize", use_container_width=True)
    do_cards = c2.button("Make flashcards", use_container_width=True)

    if do_sum or do_cards:
        hits = sample_context(chunks, emb, topic)
        try:
            if do_sum:
                prompt = (
                    f"Summarize the material below for a student in {lang}. Use short headings and bullet points, "
                    "and cite labels like [file p.3] for key facts. Use ONLY the material.\n\n" + context_text(hits)
                )
                with st.spinner("Summarizing..."):
                    st.session_state.summary = complete(api_key, [{"role": "user", "content": prompt}])
            else:
                prompt = (
                    f"Make 10 flashcards in {lang} from the material below, using ONLY the material. "
                    'Return ONLY JSON: {"cards":[{"front":"question or term","back":"short answer"}]}\n\n'
                    + context_text(hits)
                )
                with st.spinner("Making flashcards..."):
                    data = parse_json(complete(api_key, [{"role": "user", "content": prompt}], max_tokens=3000))
                st.session_state.cards = [c for c in data.get("cards", []) if c.get("front") and c.get("back")]
        except Exception as e:
            st.error(friendly_error(e))

    if st.session_state.get("summary"):
        st.markdown("### Summary")
        st.markdown(st.session_state.summary)
    if st.session_state.get("cards"):
        st.markdown("### Flashcards")
        for i, c in enumerate(st.session_state.cards, start=1):
            with st.expander(f"{i}. {c['front']}"):
                st.markdown(c["back"])


# ---------- Login ----------
user = require_login()

# ---------- State ----------
st.session_state.setdefault("messages", [])
st.session_state.setdefault("pending", None)

# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("### StudyBuddy")
    st.caption(f"Signed in as {user.email}")
    if st.button("Sign out", use_container_width=True):
        logout()
    st.caption("Upload your notes, books and screenshots. Ask, practice and revise in English or Bangla.")
    uploaded = st.file_uploader(
        "Upload files", type=["pdf", "docx", "png", "jpg", "jpeg"], accept_multiple_files=True
    )

    api_key = os.environ.get("LLM_API_KEY")
    if not api_key:
        try:
            api_key = st.secrets.get("LLM_API_KEY")
        except Exception:
            api_key = None
    if not api_key:
        api_key = st.text_input("API key", type="password")

    mode = st.radio("Mode", ["Ask", "Quiz", "Study tools"])
    status = st.empty()
    notes = st.empty()
    if st.session_state.messages:
        if st.button("Clear chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
        st.download_button(
            "Download chat", chat_as_text(st.session_state.messages),
            file_name="chat.txt", use_container_width=True,
        )

# ---------- Main ----------
st.title("StudyBuddy")

if not uploaded:
    st.info("Upload PDF, Word (.docx), image or screenshot files in the sidebar to begin.")
    st.stop()

files = [(f.name, f.getvalue()) for f in uploaded]
images = {n: d for n, d in files if n.lower().endswith(IMAGE_EXT)}

bar = st.sidebar.progress(0.0, text="Preparing...")
chunks, emb = build_index(files, bar)
bar.empty()

status.success(f"{len(files)} file(s), {len(chunks)} passages ready")
read_sources = {c["source"] for c in chunks}
unread = [n for n in images if n not in read_sources]
if unread:
    notes.info(
        "No text found in: " + ", ".join(unread)
        + ". For photos, pick them under 'Look at images directly' in Ask mode."
    )

if not api_key:
    st.warning("Add your API key in the sidebar, or set LLM_API_KEY.")
    st.stop()

if mode == "Ask":
    render_ask(api_key, chunks, emb, images)
elif not chunks:
    st.warning("Quiz and study tools need readable text. Upload a PDF or Word file, or a clear screenshot of text.")
elif mode == "Quiz":
    render_quiz(api_key, chunks, emb)
else:
    render_tools(api_key, chunks, emb)
