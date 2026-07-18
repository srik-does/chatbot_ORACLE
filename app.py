"""
Oracle — a Retrieval-Augmented Generation chatbot.

Feed Oracle raw text, PDFs or web links, and it will answer your questions
using only what you gave it. Generation runs on Groq's LPU-accelerated LLMs;
retrieval runs locally with fastembed (ONNX, no PyTorch).

Run with:
    streamlit run app.py
"""

import os

import streamlit as st

from utils.loader import chunk_text, load_pdf, load_text, load_url
from utils.embedder import Embedder, DEFAULT_MODEL as EMBED_MODEL
from utils.retriever import Retriever

# --------------------------------------------------------------------------- #
#  Constants
# --------------------------------------------------------------------------- #
# Groq production / preview chat models (see https://console.groq.com/docs/models).
GROQ_MODELS = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "qwen/qwen3-32b",
    "Custom…",
]

SYSTEM_PROMPT = (
    "You are Oracle, a precise retrieval-augmented assistant. "
    "Answer the user's question using ONLY the information in the CONTEXT "
    "section below. The context is made of numbered snippets. When you use a "
    "snippet, cite it inline like [1] or [2]. If the context does not contain "
    "enough information to answer, say so honestly instead of guessing, and "
    "tell the user what is missing. Be clear, accurate and concise."
)

# --------------------------------------------------------------------------- #
#  Page setup + styling
# --------------------------------------------------------------------------- #
st.set_page_config(page_title="Oracle · RAG Chatbot", page_icon="🔮", layout="wide")

st.markdown(
    """
    <style>
      .block-container { padding-top: 2.2rem; }
      .oracle-title {
          font-size: 2.6rem; font-weight: 800; letter-spacing: -0.02em;
          background: linear-gradient(90deg, #7c3aed 0%, #2563eb 60%, #06b6d4 100%);
          -webkit-background-clip: text; -webkit-text-fill-color: transparent;
          margin-bottom: 0.1rem;
      }
      .oracle-sub { color: #6b7280; font-size: 1.02rem; margin-top: 0; }
      .kb-pill {
          display:inline-block; padding: 2px 10px; border-radius: 999px;
          background:#eef2ff; color:#4338ca; font-size:0.8rem; font-weight:600;
          margin: 2px 4px 2px 0;
      }
      .src-score { color:#6b7280; font-size:0.8rem; }
      .stChatInput textarea { font-size: 1rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="oracle-title">🔮 Oracle</div>', unsafe_allow_html=True)
st.markdown(
    '<p class="oracle-sub">Ask questions grounded in your own text, PDFs and links — '
    "answers powered by Groq.</p>",
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------- #
#  Cached resources / session state
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading the embedding model…")
def get_embedder(model_name):
    """Load the embedding model once and reuse it across reruns."""
    return Embedder(model_name)


def init_state():
    if "retriever" not in st.session_state:
        st.session_state.retriever = Retriever()
    if "messages" not in st.session_state:
        st.session_state.messages = []


init_state()
embedder = get_embedder(EMBED_MODEL)
retriever = st.session_state.retriever


# --------------------------------------------------------------------------- #
#  Helpers
# --------------------------------------------------------------------------- #
def ingest(text, source, chunk_size, overlap):
    """Chunk -> embed -> store. Returns the number of chunks added."""
    chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
    if not chunks:
        return 0
    embeddings = embedder.embed(chunks)
    retriever.add(chunks, embeddings, source=source)
    return len(chunks)


def build_context(results):
    """Turn retrieved results into a numbered context block + source list."""
    lines = []
    for i, r in enumerate(results, start=1):
        lines.append(f"[{i}] (source: {r['source']})\n{r['chunk']}")
    return "\n\n".join(lines)


def stream_answer(client, model, temperature, max_tokens, history, context, question):
    """Yield the model's answer token-by-token from Groq."""
    user_block = (
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION:\n{question}\n\n"
        "Answer using only the context above and cite snippets like [1]."
        if context
        else (
            f"QUESTION:\n{question}\n\n"
            "There is no context available yet. Tell the user you have no "
            "documents loaded and ask them to add some."
        )
    )

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(history)  # prior turns for follow-ups
    messages.append({"role": "user", "content": user_block})

    stream = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        stream=True,
    )
    for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            yield delta


# --------------------------------------------------------------------------- #
#  Sidebar — configuration
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("⚙️ Settings")

    # --- API key ---------------------------------------------------------- #
    default_key = os.environ.get("GROQ_API_KEY", "")
    try:
        default_key = default_key or st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        pass  # no secrets file present

    api_key = st.text_input(
        "Groq API key",
        value=default_key,
        type="password",
        help="Get one free at console.groq.com/keys. "
        "You can also set the GROQ_API_KEY environment variable.",
    )

    # --- Model ------------------------------------------------------------ #
    model_choice = st.selectbox("Model", GROQ_MODELS, index=0)
    if model_choice == "Custom…":
        model = st.text_input("Custom model ID", value="llama-3.3-70b-versatile")
    else:
        model = model_choice

    # --- Generation controls --------------------------------------------- #
    st.subheader("Generation")
    temperature = st.slider(
        "Temperature",
        0.0,
        2.0,
        0.30,
        0.05,
        help="Lower = focused and factual. Higher = more creative / varied.",
    )
    max_tokens = st.slider("Max answer tokens", 256, 8192, 1024, 64)

    # --- Retrieval controls ---------------------------------------------- #
    st.subheader("Retrieval")
    top_k = st.slider(
        "Chunks to retrieve (top-k)",
        1,
        12,
        4,
        help="How many of the most relevant chunks are fed to the model.",
    )
    with st.expander("Advanced — chunking"):
        chunk_size = st.slider("Chunk size (words)", 80, 500, 220, 10)
        overlap = st.slider("Chunk overlap (words)", 0, 150, 40, 10)

    st.divider()
    if st.button("🗑️ Clear knowledge base", use_container_width=True):
        retriever.clear()
        st.session_state.messages = []
        st.success("Knowledge base cleared.")

    st.caption(f"Embedding model: `{EMBED_MODEL}` (local)")


# --------------------------------------------------------------------------- #
#  Knowledge ingestion
# --------------------------------------------------------------------------- #
st.subheader("📚 Build Oracle's knowledge")

tab_text, tab_pdf, tab_url = st.tabs(["✏️ Text", "📄 PDF", "🔗 Link"])

with tab_text:
    raw = st.text_area(
        "Paste any text",
        height=160,
        placeholder="Paste notes, an article, documentation…",
    )
    if st.button("Add text", key="add_text"):
        if raw.strip():
            n = ingest(load_text(raw), "Pasted text", chunk_size, overlap)
            st.success(f"Added {n} chunk(s) from pasted text.")
        else:
            st.warning("Nothing to add — the text box is empty.")

with tab_pdf:
    uploaded = st.file_uploader(
        "Upload one or more PDFs", type=["pdf"], accept_multiple_files=True
    )
    if st.button("Add PDF(s)", key="add_pdf"):
        if uploaded:
            total = 0
            for f in uploaded:
                try:
                    text = load_pdf(f)
                    total += ingest(text, f.name, chunk_size, overlap)
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Could not read {f.name}: {exc}")
            st.success(f"Added {total} chunk(s) from {len(uploaded)} PDF(s).")
        else:
            st.warning("Upload at least one PDF first.")

with tab_url:
    url = st.text_input("Web page URL", placeholder="https://example.com/article")
    if st.button("Add link", key="add_url"):
        if url.strip():
            try:
                with st.spinner("Fetching page…"):
                    text = load_url(url.strip())
                n = ingest(text, url.strip(), chunk_size, overlap)
                if n:
                    st.success(f"Added {n} chunk(s) from the page.")
                else:
                    st.warning("No readable text found at that URL.")
            except Exception as exc:  # noqa: BLE001
                st.error(f"Could not fetch the page: {exc}")
        else:
            st.warning("Enter a URL first.")

# --- Knowledge base status ------------------------------------------------- #
if retriever.is_empty():
    st.info("Oracle has no knowledge yet. Add some text, a PDF or a link above.")
else:
    pills = "".join(
        f'<span class="kb-pill">{src} · {cnt}</span>'
        for src, cnt in retriever.source_summary().items()
    )
    st.markdown(
        f"**{len(retriever)} chunk(s)** indexed from:&nbsp; {pills}",
        unsafe_allow_html=True,
    )

st.divider()


# --------------------------------------------------------------------------- #
#  Chat
# --------------------------------------------------------------------------- #
st.subheader("💬 Ask Oracle")

# Replay history
for msg in st.session_state.messages:
    with st.chat_message(
        msg["role"], avatar="🔮" if msg["role"] == "assistant" else None
    ):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources used"):
                for i, s in enumerate(msg["sources"], start=1):
                    st.markdown(
                        f"**[{i}] {s['source']}** "
                        f"<span class='src-score'>· similarity {s['score']:.2f}</span>",
                        unsafe_allow_html=True,
                    )
                    st.caption(
                        s["chunk"][:500] + ("…" if len(s["chunk"]) > 500 else "")
                    )

question = st.chat_input("Ask a question about your documents…")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # Guard rails
    if not api_key:
        with st.chat_message("assistant", avatar="🔮"):
            st.error("Please enter your Groq API key in the sidebar.")
        st.session_state.messages.append(
            {"role": "assistant", "content": "⚠️ No Groq API key provided."}
        )
        st.stop()

    # Retrieve
    results = []
    if not retriever.is_empty():
        q_emb = embedder.embed(question)
        results = retriever.retrieve(q_emb, top_k=top_k)
    context = build_context(results)

    # Prior turns (exclude the question we just appended)
    history = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages[:-1]
    ]

    # Generate
    with st.chat_message("assistant", avatar="🔮"):
        try:
            from groq import Groq  # imported here so the app loads even if absent

            client = Groq(api_key=api_key)
            answer = st.write_stream(
                stream_answer(
                    client, model, temperature, max_tokens, history, context, question
                )
            )
        except Exception as exc:  # noqa: BLE001
            answer = f"❌ Groq request failed: {exc}"
            st.error(answer)

        if results:
            with st.expander("Sources used"):
                for i, s in enumerate(results, start=1):
                    st.markdown(
                        f"**[{i}] {s['source']}** "
                        f"<span class='src-score'>· similarity {s['score']:.2f}</span>",
                        unsafe_allow_html=True,
                    )
                    st.caption(
                        s["chunk"][:500] + ("…" if len(s["chunk"]) > 500 else "")
                    )

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": results}
    )
