# AI Financial Support Assistant

A conversational financial education assistant that answers questions about debt and credit using the supplied CFPB documents. It retrieves relevant passages before answering and can calculate simple financial metrics, such as a debt-to-income ratio.

> **Project status:** The Flask API and separate static frontend are implemented. The frontend is prepared for Netlify, and `render.yaml` configures the backend for Render. Live chat requires `OPENROUTER_API_KEY`; embeddings run locally and do not require a Hugging Face token or paid inference credits.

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
              ├── FastEmbed / ONNX Runtime → local query embedding
              ├── FAISS index → retrieved passages
              ├── Safe calculator
              └── OpenRouter chat completion → grounded response
```

### Technology choices

| Component | Choice | Responsibility |
|---|---|---|
| Frontend | Static HTML, CSS, JavaScript on Netlify | Chat UI and browser-held conversation history |
| Backend | Python, Flask on Render | API, health check, and CORS allow-list |
| Assistant logic | Direct Python flow and OpenAI-compatible function calling | Retrieve relevant passages and use the safe calculator without an orchestration framework |
| LLM endpoint | OpenRouter | Grounded answer generation and calculator tool selection |
| Embeddings | FastEmbed with ONNX Runtime (`all-MiniLM-L6-v2`) | Create query and ingestion vectors locally using a quantized model |
| Vector store | FAISS, persisted locally | Similarity search over text and figure summaries |
| PDF processing | PyMuPDF | Extract page text and render pages/figure regions for review |

The FAISS index and embedding inference both run locally in the backend. FastEmbed uses a quantized ONNX version of `all-MiniLM-L6-v2`; the model files are downloaded from the public Hugging Face Hub on first use, but user questions and document text are not sent there. This removes the paid embedding API dependency and avoids PyTorch. The download requires network access once per fresh machine/deployment; local CPU and memory are still required. OpenRouter remains the external service for chat generation and one-time figure summaries, so its usage may have separate charges.




## Backend memory and local embeddings

FastEmbed uses quantized ONNX Runtime rather than PyTorch/Sentence Transformers and performs inference on the backend CPU. This has no per-embedding API charge, but consumes local CPU and RAM. Monitor Render memory and startup time after deployment; the app is configured for one worker and a single embedding thread.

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
6. Embed the document chunks and figure summaries through the configured Hugging Face Inference Provider, then build and persist a local FAISS index and its metadata. This uses the HF token and may incur inference usage.
7. Rebuild the index when the source PDFs, figure descriptions, embedding model, or embedding provider change. The backend verifies that the saved index's model/provider match runtime configuration.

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

## Chat and retrieval workflow

1. Accept a user message and the relevant conversation history.
2. Embed the user's question locally through FastEmbed, retrieve the most relevant chunks from FAISS, and pass the passages and citations to the LLM.
3. Use OpenRouter function calling for arithmetic; evaluate only supported expressions using the safe calculator, never arbitrary Python.
4. Generate a concise answer using retrieved passages and/or the computed result. Cite source document and page when available. If retrieval does not provide adequate support, say so and ask a useful follow-up when appropriate.
5. Return the answer to the same conversation so the user can continue naturally.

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


## LINK FOR THE CHATBOT

[LINK HERE](https://finassistme.netlify.app/)