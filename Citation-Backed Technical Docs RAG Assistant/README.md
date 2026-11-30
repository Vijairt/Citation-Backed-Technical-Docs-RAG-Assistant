# Citation-Backed Technical Docs RAG Assistant

A dependency-light RAG reference implementation for Markdown, Python, and PDF technical documentation. It preserves source metadata, retrieves with a local TF-IDF index, and refuses to answer when the retrieved context is insufficient.

## Quick start

```powershell
python -m pip install -r requirements.txt
python cli.py ingest ./docs --index-path index.json
python cli.py ask "How is authentication configured?" --index-path index.json
streamlit run app.py
```

PDF extraction uses `pypdf`. The Streamlit UI and OpenAI generation adapter are optional; the local retrieval and deterministic grounded answer path work without them.

## Design

- Markdown chunks follow headings and carry `section_header` and line ranges.
- Python chunks prefer top-level classes/functions and carry line ranges.
- Every chunk has a 10% overlap by default, plus `file_name`, `source_path`, and optional `page_number`.
- The persisted JSON index stores the vocabulary, document chunks, and vectors.
- Answers cite every supported claim as `[file, lines start-end]` or `[file, page N]`; unsupported questions return `I don't know based on the provided documentation.`
- `tests/test_rag.py` includes an out-of-scope refusal case and retrieval accuracy checks.
