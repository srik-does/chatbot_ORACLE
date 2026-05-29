# 🔮 Oracle — a RAG Chatbot

Oracle is a Retrieval-Augmented Generation (RAG) chatbot. Feed it **raw text,
PDFs, or web links**, and it answers your questions using *only* the material
you gave it — with inline citations to the snippets it used.

- **Retrieval** runs locally with `fastembed` (ONNX, no PyTorch, no extra API key).
- **Generation** runs on **Groq's** LPU-accelerated LLMs (very fast inference).
- **UI** is an interactive [Streamlit](https://streamlit.io) app with sliders
  for temperature, answer length, retrieval depth, and chunking.

![Oracle demo](screenshots/demo.png)

> The image above is a representative mockup of the interface. After you run the
> app locally, replace `screenshots/demo.png` with a real screenshot.

---

## ✨ Features

- **Three input types** — paste text, upload one or more PDFs, or add a URL.
- **Adjustable temperature** via a slider (0.0 = focused/factual → 2.0 = creative).
- **Tunable retrieval** — choose how many chunks (top-k) feed the model, and
  adjust chunk size / overlap under *Advanced*.
- **Model picker** — switch between current Groq models, or type a custom ID.
- **Streaming answers** with a **Sources used** panel showing each cited snippet
  and its similarity score.
- **No external vector database** — everything runs in memory, so it's trivial
  to set up.

---

## 📁 Project structure

```
oracle-rag-app/
├── app.py                  # Main Streamlit app (UI + chat loop)
├── requirements.txt        # All dependencies (pinned for Python 3.9.6)
├── README.md               # This file
├── data/
│   └── your_document.pdf   # Sample document Oracle can answer questions about
├── utils/
│   ├── __init__.py
│   ├── loader.py           # Document loading + chunking (text / PDF / URL)
│   ├── embedder.py         # Embedding generation (sentence-transformers)
│   └── retriever.py        # In-memory vector store + similarity search
└── screenshots/
    └── demo.png            # Screenshot of the working app
```

---

## 🚀 Setup

Tested with **Python 3.9.6**.

```bash
# 1. (recommended) create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# 2. install dependencies
pip install -r requirements.txt
```

> The first run downloads the `all-MiniLM-L6-v2` ONNX model (~90 MB) once and
> caches it. There is no PyTorch dependency, so installation is quick and light.

### Get a Groq API key

1. Sign up at <https://console.groq.com>
2. Create a key at <https://console.groq.com/keys>
3. Provide it in **one** of these ways:
   - paste it into the **Groq API key** box in the sidebar, **or**
   - set an environment variable before launching:
     ```bash
     export GROQ_API_KEY="gsk_your_key_here"   # Windows: set GROQ_API_KEY=...
     ```
   - or add it to `.streamlit/secrets.toml`:
     ```toml
     GROQ_API_KEY = "gsk_your_key_here"
     ```

---

## ▶️ Run

```bash
streamlit run app.py
```

Streamlit opens the app in your browser (usually <http://localhost:8501>).

### Try it out

1. Open the **PDF** tab and upload `data/your_document.pdf` (then click *Add PDF(s)*),
   or paste text / add a link.
2. Ask a question in the chat box, e.g.:
   - *"What are the five stages of a RAG pipeline?"*
   - *"How does Oracle measure similarity between chunks?"*
   - *"What does the temperature setting do?"*
3. Expand **Sources used** to see exactly which snippets grounded the answer.

---

## ☁️ Deploying to Streamlit Community Cloud

1. Push this folder to a public GitHub repo.
2. At <https://share.streamlit.io>, create a new app pointing at `app.py`.
3. Add your key under **App settings → Secrets**:
   ```toml
   GROQ_API_KEY = "gsk_your_key_here"
   ```
4. Deploy.

This app is built to fit the **free tier**: embeddings use `fastembed` (ONNX)
rather than PyTorch, so the environment installs quickly and stays within the
~1 GB memory limit. (A torch-based stack typically times out building or runs
out of memory on first load — which is why Oracle avoids it.)

---

## 🧠 How it works

```
            ┌── text ──┐
input  ────▶│   PDF    │──▶ chunk ──▶ embed ──▶ in-memory vector store
            └── link ──┘                              │
                                                      ▼
question ──▶ embed ──▶ cosine similarity search ──▶ top-k chunks
                                                      │
                              context + question ─────┘
                                       │
                                       ▼
                            Groq LLM  ──▶  cited answer
```

1. **Load** (`utils/loader.py`) — extract clean text from your input.
2. **Chunk** — split it into overlapping, word-based passages.
3. **Embed** (`utils/embedder.py`) — `fastembed` runs `all-MiniLM-L6-v2`
   through ONNX to turn each chunk into a 384-dimensional, L2-normalised vector.
4. **Retrieve** (`utils/retriever.py`) — the question is embedded and compared to
   every chunk via cosine similarity (a dot product, since vectors are
   normalised); the top-k chunks are selected.
5. **Generate** (`app.py`) — the chunks and question are sent to a Groq model,
   which writes the answer and cites snippets as `[1]`, `[2]`, …

---

## ⚙️ Configuration (sidebar)

| Control | What it does |
|---|---|
| **Groq API key** | Your key (or set `GROQ_API_KEY` / secrets). |
| **Model** | Groq model used for generation; pick a preset or *Custom…*. |
| **Temperature** | Randomness of the answer. Low = factual, high = creative. |
| **Max answer tokens** | Upper bound on answer length. |
| **Chunks to retrieve (top-k)** | How many passages are fed to the model. |
| **Chunk size / overlap** | (Advanced) words per chunk and shared overlap. |
| **Clear knowledge base** | Forget all indexed documents and chat history. |

---

## 🩹 Troubleshooting

- **`Groq request failed: ... model ... decommissioned`** — the model ID changed.
  Pick another preset or check the live list at
  <https://console.groq.com/docs/models>.
- **Slow first launch** — the ONNX embedding model downloads once (~90 MB);
  later launches are fast.
- **A web link returns no text** — some pages block scraping or render content
  with JavaScript. Paste the text directly instead.

---

## 📜 Notes

- The knowledge base lives only in the current Streamlit session; it resets when
  the app restarts.
- `data/your_document.pdf` is a sample primer on RAG so you can demo Oracle out
  of the box. Replace it with your own document anytime.
