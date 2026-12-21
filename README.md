# AI Financial Support Assistant

A conversational financial education assistant that answers questions about debt and credit using the supplied CFPB documents. It retrieves relevant passages before answering and can calculate simple financial metrics, such as a debt-to-income ratio.

> **Project status:** The Flask API and separate static frontend are implemented. The frontend is prepared for Netlify, and `render.yaml` configures the backend for Render. A working `OPENROUTER_API_KEY` is required for live assistant responses and figure summaries.

## Knowledge sources

The primary knowledge base consists of:

- `policy_01.pdf` — *Your Money, Your Goals: Debt Booklet*. Topics include organizing and prioritizing debts, debt repayment, debt collectors, and debt action plans.
- `policy_02.pdf` — *Want Credit to Work for You?*. Topics include credit reports, checking and disputing errors, building and improving credit, credit scores, and identity theft.

These are educational resources, not personalized financial, legal, tax, or credit-repair advice. The assistant should identify the documents as its source and avoid presenting unsupported claims as fact.

## Product requirements

- Provide a live, multi-turn chat: users can ask a follow-up without restating the full conversation.
- Use document retrieval for questions answered by the provided materials.
- Use a calculator for questions requiring arithmetic; show the formula and substituted values.
- Support questions that need both document context and a calculation.
- State when the documents do not contain enough information, rather than inventing an answer.
- Use a simple, readable interface with neutral colours and no purple gradients.

## Architecture

```text
Browser
  └── Netlify static chat UI
        └── Render Flask API (`/api/chat`)
              └── CrewAI assistant / tool selection
              ├── Financial document search
              │     └── Local embeddings → FAISS index → retrieved passages
              ├── Calculator
              └── OpenRouter chat model → grounded response
```

### Technology choices

| Component | Choice | Responsibility |
|---|---|---|
| Frontend | Static HTML, CSS, JavaScript on Netlify | Chat UI and browser-held conversation history |
| Backend | Python, Flask on Render | API, health check, and CORS allow-list |
| Agent orchestration | CrewAI | Decide whether to search documents, calculate, or use both tools |
| LLM endpoint | OpenRouter | Tool-aware reasoning and final response generation |
| Embeddings | Local `sentence-transformers` model (for example, `all-MiniLM-L6-v2`) | Convert document chunks and user queries into vectors |
| Vector store | FAISS, persisted locally | Similarity search over text and figure summaries |
| PDF processing | PyMuPDF | Extract page text and render pages/figure regions for review |

Using local embeddings and FAISS keeps the searchable index on the backend machine. OpenRouter is used for LLM requests; select a vision-capable model for the one-time figure-description step. The configured Hugging Face model is public, so `HF_TOKEN` is optional for basic downloads; setting a read token supports authenticated downloads, higher Hub rate limits, or private/gated models. Store credentials only in the backend's environment, never in the frontend.

## Local setup (Windows PowerShell)

Use Python 3.13 and install the backend dependencies in a virtual environment from the project root:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

The root `app.py` automatically relaunches with `.venv` when run directly, so the local command below uses the project's dependencies even if another Python is first on `PATH`. Select `.venv` as the Python interpreter in VS Code as well. This avoids mixing the project's CrewAI/OpenTelemetry dependencies with packages from a global Anaconda environment.

Set `OPENROUTER_API_KEY` in `.env`; optionally set `HF_TOKEN` to a Hugging Face read token. The configured OpenRouter model IDs are full catalog IDs (for example, `openai/gpt-4o-mini`). The selected vision model must support image input.

If you have not created the FAISS index yet, do this one-time setup from the project root:

```powershell
Set-Location backend
python -m financial_assistant.ingestion
Set-Location ..
```

After setup, checking the chatbot takes one terminal command:

```powershell
python app.py
```

Open `http://127.0.0.1:5000`. When `app.py` is run directly, Flask serves both the local UI and API; the frontend calls the API on the same origin. The first embedding-model load downloads the model from Hugging Face to `HF_HOME`. The deployed backend remains API-only; Netlify serves the production frontend.

## Deployment

### Netlify frontend

Deploy the repository to Netlify using the included [netlify.toml](./netlify.toml). The build uses `frontend` as its base directory, runs the standard-library `build.py` script, and publishes `frontend/dist`.

In the Netlify site environment variables, set:

```text
API_BASE_URL=https://<your-render-service>.onrender.com
```

The build writes this public API base URL into the generated frontend configuration. It is not a secret. The frontend bundle contains no OpenRouter or Hugging Face credentials. Re-deploy the Netlify site after changing the value.

### Render backend

Create the Render service from the included [render.yaml](./render.yaml), or use it as the dashboard configuration reference. It builds from the repository root, installs the root `requirements.txt` (which includes `backend/requirements.txt`), starts the root `app.py` with one Gunicorn worker, and checks `/healthz`. The FAISS index and source PDFs are packaged under `backend/data/`.

Set these backend environment variables in Render:

```text
OPENROUTER_API_KEY=<your OpenRouter key>
HF_TOKEN=<optional Hugging Face read token>
CORS_ALLOWED_ORIGINS=https://<your-site>.netlify.app,https://<your-custom-domain>
```

Use the exact Netlify site/custom-domain origins (scheme and hostname, no path). Keep `OPENROUTER_API_KEY` and `HF_TOKEN` exclusively in Render's backend environment or local `.env`; never add them to Netlify variables or frontend files.

The Render configuration uses a 1 CPU / 2 GB RAM service and a 1 GB persistent disk mounted at `/var/data` for the Hugging Face model cache. This is a paid configuration. If you change the cache location, make sure it remains inside the persistent disk mount. Do not select a free service while retaining this disk configuration.

## Is Render a good fit for the embedding model?

For this project, Render can host the backend, but the free tier is a poor fit for local transformer inference:

- The Hugging Face repository's PyTorch `model.safetensors` checkpoint is **90,868,376 bytes (~91 MB)**. The runtime also downloads tokenizer/config files, installs PyTorch and Sentence Transformers, and loads the model into RAM; the checkpoint size alone is not the memory requirement.
- Render currently lists **512 MB RAM** for a free web service and **2 GB RAM** for its 1 CPU paid plan (listed at **$25/month**). The 512 MB instance is likely to run out of memory during dependency/model load or inference. Start with the configured 2 GB plan and watch Render's memory metrics; for concurrent requests or headroom, test a 4 GB plan.
- Free Render web services have an ephemeral filesystem and cannot use persistent disks. The embedding cache may be downloaded again after spin-down/redeploy. Paid web services support persistent disks; this configuration mounts one for the Hugging Face cache. The FAISS index itself is small and included with the backend.
- The configured 1 GB persistent disk adds about **$0.25/month** at current published rates. Confirm [Render service and disk pricing](https://render.com/pricing) before deploying. Initial model download and cold startup can also add latency.

These are current published figures, not a quote; see Render's [free-tier limits](https://render.com/docs/free) and [persistent disk documentation](https://render.com/docs/disks) before choosing a plan.

**Recommendation:** Render is reasonable for a low-traffic prototype using this small model on a paid 2 GB instance, with one worker and a persistent cache. Do a real deployment and monitor peak memory before relying on it. If minimizing service RAM/cold starts is more important, use a hosted embedding inference endpoint instead of downloading and loading PyTorch on Render; that introduces inference costs/network dependency and means retrieval embeddings are no longer wholly local to the backend.

## Document ingestion and indexing

Run ingestion when the PDFs or their processing configuration change, not for each chat message.

1. Extract text from each PDF while preserving page numbers and source filenames.
2. Inspect rendered pages for meaningful figures, charts, and diagrams. PDF artwork may be vector-based and not appear as an embedded image, so page rendering may be needed in addition to image extraction.
3. For each useful figure, submit its image or page crop once to a vision-capable model through OpenRouter. Save a concise, factual description as a numbered file, for example:

   ```text
   backend/data/figure_summaries/fig_01.txt
   backend/data/figure_summaries/fig_02.txt
   ```

   Include the source PDF, page number, and figure identifier in the file, and review the description for accuracy. Keep these files as durable ingestion inputs so routine re-indexing can reuse them without another vision-model request.
4. Split extracted document text into overlapping chunks (a starting point is approximately 500–800 tokens with 80–120 tokens of overlap). Keep metadata such as `source`, `page`, and `chunk_id`.
5. Treat each figure-summary file as additional retrievable text. Store its `figure_id`, `source`, and `page` metadata with its embedding.
6. Embed the document chunks and figure summaries with the same embedding model, then build and persist a local FAISS index and its corresponding metadata.
7. Rebuild the index when the source PDFs, figure descriptions, or embedding model change. Keep the model name and ingestion settings alongside the index so it can be reproduced.

Suggested data layout:

```text
backend/data/
  source_pdfs/
    policy_01.pdf
    policy_02.pdf
  figure_summaries/
    fig_01.txt
  index/
    financial.faiss
    metadata.json
```

The supplied PDFs are stored in `backend/data/source_pdfs/`.

To summarize selected pages (page numbers are 1-based), run a single vision request for each selected page. Choose pages that visibly contain useful figures; the tool will skip pages the model identifies as having no meaningful figure:

```powershell
python -m financial_assistant.figure_summarizer data/source_pdfs/policy_01.pdf --pages 4 6
python -m financial_assistant.ingestion
```

Existing summaries for the same source and page are reused. Pass `--force` only when intentionally regenerating them in place. The rendered page is sent to OpenRouter for this one-time step; summaries remain local and become searchable when the FAISS index is built.

## Chat and agent workflow

1. Accept a user message and the relevant conversation history.
2. Have the CrewAI assistant select the document-search tool, calculator tool, or both. Questions about debt and credit generally require document search; questions asking for arithmetic require calculation.
3. For document search, embed the question, retrieve the most relevant chunks from FAISS, and pass those passages and their citations to the LLM.
4. For calculations, parse only supported arithmetic expressions using a safe calculator implementation; do not evaluate arbitrary Python. Explain the equation and the values used.
5. Generate a concise answer using retrieved passages and/or the computed result. Cite source document and page when available. If retrieval does not provide adequate support, say so and ask a useful follow-up when appropriate.
6. Return the answer to the same conversation so the user can continue naturally.

Example calculation:

```text
Debt-to-income ratio = monthly debt payments ÷ gross monthly income × 100
                     = $1,500 ÷ $5,000 × 100
                     = 30%
```

The application should clarify which income basis is being used if the user's figures are ambiguous.

## User interface

- A responsive chat layout with a clear title, readable message history, and a persistent input/send control.
- Neutral background and accent colours, sufficient contrast, and restrained styling; avoid purple gradients and unnecessary visual effects.
- Distinguish user messages from assistant responses and display source citations alongside answers.
- Show a visible loading state while the assistant responds, and present recoverable errors clearly.
- Keep the chat usable on mobile as well as desktop.

## Configuration and privacy

Keep credentials out of source control. Configure at least:

```text
OPENROUTER_API_KEY=...
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
OPENROUTER_MODEL=...
OPENROUTER_VISION_MODEL=...
HF_TOKEN=...
HF_HOME=<optional cache path; Render uses /var/data/huggingface>
API_BASE_URL=https://<your-render-service>.onrender.com
CORS_ALLOWED_ORIGINS=https://<your-site>.netlify.app
```

The exact model identifiers are deployment choices. `HF_TOKEN` is a backend-only secret and optional when downloading the public embedding model. The browser keeps conversation history only in memory for the active page; the server does not persist chats. Avoid logging sensitive user-entered financial details. Chat messages and retrieved context are sent to OpenRouter for answer generation. Source PDFs are processed locally; only selected rendered pages are sent to the vision model during the one-time summary process.

## Suggested implementation structure

```text
frontend/
  index.html
  config.js
  build.py
  static/css/styles.css
  static/js/chat.js
app.py
requirements.txt
.python-version
backend/
  requirements.txt
  financial_assistant/
    config.py
    web.py
    agent.py
    calculator.py
    retrieval.py
    ingestion.py
    figure_summarizer.py
  data/
    source_pdfs/
    figure_summaries/  # Optional saved one-time summaries
    index/             # Packaged FAISS index and metadata
  tests/
.env.example
netlify.toml
render.yaml
```

For deployment steps, see [DEPLOYMENT_GUIDE.md](./DEPLOYMENT_GUIDE.md). For the Cloud Run free-tier alternative, see [FREE_DEPLOYMENT_GUIDE.md](./FREE_DEPLOYMENT_GUIDE.md).

## Validation checklist

- Confirm extracted text and page metadata for both PDFs.
- Confirm each saved figure summary has the correct source and page.
- Test that representative debt and credit questions retrieve relevant passages and show citations.
- Test that an unsupported question receives an explicit limitation instead of an invented policy.
- Test calculator inputs, including zero/invalid values and unsupported expressions.
- Test a multi-turn follow-up, visible loading/errors, and the responsive chat layout.
- Confirm that ingestion can reuse saved figure summaries and does not call the vision model again unless explicitly requested.

## Scope and limitations

The assistant is intended for general financial education based on the two supplied documents. It is not a substitute for a qualified financial counselor or legal professional, does not verify a user's credit report or account details, and should direct users to appropriate official resources when the documents do not address their situation.
