# 🔍 Multi-Agent Research System

A LangChain + LangGraph pipeline that researches any topic end-to-end using a team of cooperating agents: **search → scrape → write → critique**.

Built with [LangChain](https://python.langchain.com/), [LangGraph](https://langchain-ai.github.io/langgraph/), Google Gemini, and [Exa](https://exa.ai/) search, with a Streamlit interface.

---

## ✨ Features

- **Search agent** — finds recent, reliable sources with URLs via Exa
- **Reader agent** — picks the most relevant URL and scrapes clean article text (multi-strategy extraction with browser fallback)
- **Writer chain** — drafts a structured, cited report from the combined research
- **Critic chain** — reviews the draft and returns scored feedback
- **Streamlit UI** — run the pipeline from the browser with live progress and downloadable outputs
- **CLI entry point** — run from the terminal and save reports to disk
- **Resilient scraping** — PDF text extraction, non-PDF preference, binary-junk guard, front-matter stripping

---

## 🧠 How it works

```
┌──────────────┐     ┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│  Search      │ ──▶ │  Reader      │ ──▶ │  Writer      │ ──▶ │  Critic      │
│  agent       │     │  agent       │     │  chain       │     │  chain       │
│  (Exa)       │     │  (scrape_url)│     │  (draft)     │     │  (feedback)  │
└──────────────┘     └──────────────┘     └──────────────┘     └──────────────┘
       │                    │                    │                    │
   URLs + summary      page text            report (.md)        score + issues
```

1. **Search** — the search agent calls the Exa tool and returns a summary with source URLs.
2. **Scrape** — URLs are extracted from the search output (non-PDFs preferred), and the reader agent calls `scrape_url` on the best match.
3. **Write** — the writer chain receives the search results plus scraped content and produces a cited report.
4. **Critique** — the critic chain reviews the report against the research and returns a score and issues to fix.

---

## 📁 Project structure

```
langchain_multi_agent_research_system/
├── app.py                          # Streamlit interface
├── main.py                         # CLI entry point
├── requirements.txt
├── .env.example
└── src/
    ├── agents/
    │   └── agents.py               # build_search_agent, build_reader_agent, chains
    ├── pipelines/
    │   └── pipeline.py             # run_research_pipeline
    └── tools/
        └── tools.py                # web_search, scrape_url
```

---

## 🚀 Getting started

### Prerequisites

- Python 3.11+
- Conda (recommended) or `venv`
- API keys:
  - **Google Gemini** — `GOOGLE_API_KEY`
  - **Exa** — `EXA_API_KEY`

### 1. Clone the repo

```bash
git clone https://github.com/<your-username>/langchain_multi_agent_research_system.git
cd langchain_multi_agent_research_system
```

### 2. Create the environment

With Conda:

```bash
conda create -n langagent python=3.11
conda activate langagent
```

Or with `venv`:

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

Optional but recommended — enables headless browser fallback for JS-heavy pages:

```bash
pip install playwright
playwright install chromium
```

### 4. Configure environment variables

Copy `.env.example` to `.env` and fill in your keys:

```bash
cp .env.example .env
```

```env
GOOGLE_API_KEY=your_google_api_key_here
EXA_API_KEY=your_exa_api_key_here
```

---

## 🖥️ Usage

### Streamlit interface

```bash
streamlit run app.py
```

Opens at `http://localhost:8501`. Enter a topic in the sidebar and click **Run research**. Results appear in tabs (Report, Critic Feedback, Search Results, Scraped Content, Raw State) with download buttons.

### CLI

```bash
python main.py "The impact of AI on the job market in 2026"
```

Or run interactively:

```bash
python main.py
```

Reports and feedback are saved to `outputs/`.

---

## ⚙️ Configuration

### Environment variables

| Variable | Required | Description |
|----------|----------|-------------|
| `GOOGLE_API_KEY` | ✅ | Gemini API key |
| `EXA_API_KEY` | ✅ | Exa search API key |

### Model

The default model is `gemini-3.5-flash-lite`. To change it, edit the `llm` definition in `src/agents/agents.py`.

> ⚠️ Gemini 3.5 Flash Lite uses fixed sampling defaults — the `temperature` parameter is ignored and logs a warning. This is harmless.

### Scraper tuning

In `src/tools/tools.py`, `scrape_url`:

- **Truncation limit** — default ~4000 chars; raise it if the writer needs more source text
- **Extraction strategies** — readability → semantic → density → body → browser fallback
- **PDF handling** — handled by `_extract_pdf_text` via `pypdf`

---

## 🧩 Pipeline API

```python
from src.pipelines.pipeline import run_research_pipeline

state = run_research_pipeline("The Ethiopian economy in 2026")

print(state["report"])          # markdown report
print(state["feedback"])        # critic feedback
print(state["search_results"])  # raw search output
print(state["scraped_content"]) # scraped page text (may be empty)
```

### Returned state

| Key | Type | Description |
|-----|------|-------------|
| `search_results` | `str` | Search agent output with URLs |
| `scraped_content` | `str` | Extracted page text; empty if scraping failed |
| `report` | `str` | Final drafted report (markdown) |
| `feedback` | `str` | Critic score and issues |

---

## 🛠️ Troubleshooting

| Symptom | Cause | Fix |
|---------|-------|-----|
| `EnvironmentNameNotFound: langaagent` | Typo in env name | Use `conda activate langagent` |
| `ValueError: contents are required.` | Wrong input key to agent | Use `"messages"`, not `"message"` |
| `WARNING: scrape_url tool was not called` | Agent answered from memory | Prompt forces tool call; check tool binding in `build_reader_agent()` |
| `WARNING: scraper returned binary data` | PDF fetched as raw bytes | Install `pypdf`; `_fetch` should detect PDFs |
| `WARNING: scraped content is suspiciously short` | Scrape failed or page is empty | Pipeline retries with next URL; writer falls back to search results |
| Scraped content is front matter (title/TOC) | Truncation hit before body | Raise truncation limit in `scrape_url` or rely on `_strip_front_matter` |
| `temperature will be ignored` warning | Gemini Lite fixed sampling | Harmless — ignore |
| `search_and_contents() is deprecated` | `langchain_exa` internal | Harmless until package update |

---

## 🔒 Security notes

- **Never commit `.env`** — it's in `.gitignore`. Use `.env.example` for documentation.
- The Streamlit app uses `unsafe_allow_html=True` for styling. No user input is interpolated into HTML blocks; if you add any, escape it with `html.escape()`.
- `scrape_url` fetches arbitrary URLs. If you deploy this publicly, add URL allow-listing or SSRF protection.

---

## 🗺️ Roadmap

- [ ] Add a revision step using `revision_chain` (re-draft from critic feedback)
- [ ] Per-step progress callbacks in the pipeline for accurate Streamlit progress
- [ ] Cache agents across Streamlit reruns with `@st.cache_resource`
- [ ] Source-ranking before scraping (instead of first/best-match)
- [ ] PDF, HTML, and TXT extraction as first-class options
- [ ] Harsher critic prompt with score caps for missing quantitative data

---

## 🤝 Contributing

1. Fork the repo
2. Create a branch: `git checkout -b feature/your-feature`
3. Commit your changes: `git commit -m "Add your feature"`
4. Push: `git push origin feature/your-feature`
5. Open a pull request

---

## 📄 License

MIT — see [LICENSE](LICENSE) for details.

---

## 🙏 Acknowledgements

- [LangChain](https://python.langchain.com/) and [LangGraph](https://langchain-ai.github.io/langgraph/)
- [Google Gemini](https://ai.google.dev/)
- [Exa](https://exa.ai/) search
- [Streamlit](https://streamlit.io/)
