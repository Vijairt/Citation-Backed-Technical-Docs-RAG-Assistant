# Citation-Backed Technical Docs RAG Assistant

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Status](https://img.shields.io/badge/status-active-success)

A retrieval-augmented generation (RAG) assistant for technical documentation that answers questions with traceable source citations. The project ingests Markdown, Python, text, and PDF files, preserves source metadata during chunking, retrieves relevant context with a local TF-IDF index, and refuses to answer when the documentation does not support a response.

The default implementation is dependency-light and runs locally. An optional OpenAI adapter and Streamlit interface are included for richer generation and interactive exploration.

## Demo

The following mock run shows the Streamlit workflow: an indexed documentation folder, a technical question, a grounded answer, inline citations, and the retrieved source context.

![Citation-Backed Technical Docs RAG Assistant demo](demo/rag-assistant-demo.svg)

## Why this project exists

Technical documentation assistants need more than semantic similarity. They must preserve enough source structure to make answers useful and verifiable:

- Code chunks should not arbitrarily split a function or class.
- Markdown chunks should retain their heading context.
- Every answer should identify where its claims came from.
- The assistant should explicitly acknowledge when the answer is not in the indexed documentation.

This project demonstrates those concerns as a small, inspectable software system rather than hiding them behind a single API call.

## Features

- **Multi-format ingestion:** Markdown, Python, plain text, and PDF documents.
- **Language-aware chunking:** Markdown headings and Python top-level functions/classes are preferred chunk boundaries.
- **Overlap:** 10% overlap by default helps preserve context across chunk boundaries.
- **Citation metadata:** File names, source paths, section/function names, line ranges, and PDF page numbers are retained.
- **Local retrieval:** Deterministic TF-IDF vectors and cosine similarity require no external vector database.
- **Persistent indexes:** Vocabulary, vectors, chunks, and metadata can be saved to and restored from JSON.
- **Grounded responses:** Answers are generated only from retrieved chunks and include inline source tags.
- **Hallucination fallback:** Unsupported or low-confidence questions return `I don't know based on the provided documentation.`
- **Two interfaces:** A command-line interface for automation and a Streamlit UI for interactive use.
- **Optional LLM generation:** OpenAI-compatible generation can be enabled without changing the retrieval pipeline.
- **Automated tests:** Tests cover chunking, metadata, ranking, persistence, citations, and out-of-scope refusal.

## System architecture

```text
Documents
   |
   v
Ingestion and parsing
   |  Markdown headings / Python AST / PDF pages
   v
Language-aware chunks + metadata
   |
   v
Local TF-IDF index (JSON persistence)
   |
   +--------------------+
   |                    |
   v                    v
CLI question       Streamlit question
   |                    |
   +--------> Query retrieval <--------+
					|
					v
		  Grounded answer generation
					|
					v
		  Answer with inline citations
```

### Ingestion pipeline

`rag_assistant.ingestion` discovers supported files, extracts their contents, and creates `DocumentChunk` objects. Each chunk contains the text plus metadata such as:

```text
file_name       auth_service.py
source_path     docs/auth_service.py
section_header  authenticate
start_line      40
end_line        65
page_number     None
```

Markdown files are split around headings. Python files are parsed with the standard-library `ast` module when possible, so top-level functions and classes remain coherent. PDF files are processed page by page through the optional `pypdf` package.

### Retrieval pipeline

`rag_assistant.retrieval` builds a local TF-IDF representation for every chunk. A query is transformed using the same vocabulary, scored with cosine similarity, filtered by a minimum score, and returned as ranked `SearchResult` objects.

This local backend makes the project reproducible and easy to run. It is intentionally replaceable: the ingestion and citation contracts can remain the same if the retrieval backend is later changed to ChromaDB, FAISS, or a hosted embedding service.

### Generation and citations

`rag_assistant.generation` constructs a prompt that instructs a model to:

1. Use only the retrieved context.
2. Add a source tag after every factual claim.
3. Never invent file names, line numbers, page numbers, APIs, or behavior.
4. Return an explicit refusal when the answer is unsupported.

The local mode returns retrieved excerpts with citations, making the complete pipeline usable without an API key. The optional OpenAI mode uses the same grounded prompt and adds a citation fallback if a generated response omits a source tag.

Example citation formats:

```text
[auth_service.py, lines 40-65]
[deployment-guide.pdf, page 7]
```

## Project structure

```text
.
├── app.py                              # Streamlit application
├── cli.py                              # Indexing and question-answering CLI
├── requirements.txt                    # Runtime and test dependencies
├── pyproject.toml                      # Project metadata and pytest settings
├── rag_assistant/
│   ├── __init__.py
│   ├── ingestion.py                     # Loaders, chunkers, and metadata
│   ├── retrieval.py                     # TF-IDF index and persistence
│   └── generation.py                    # Grounded prompts and answers
└── tests/
	└── test_rag.py                      # Unit and evaluation tests
```

## Installation

### Requirements

- Python 3.10 or newer
- `pip`
- Optional: an OpenAI API key for hosted generation

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For a minimal local installation, install only the package extras you need:

```powershell
python -m pip install -e ".[test]"
python -m pip install -e ".[app]"
```

`pypdf` is required for PDF ingestion. `streamlit` is required for the web interface. `openai` is required only when using the optional OpenAI generator.

## Quick start

Place documentation in a directory such as `docs/` and build an index:

```powershell
python cli.py ingest ./docs --index-path index.json
```

Ask a question using the deterministic local answer mode:

```powershell
python cli.py ask "How is authentication configured?" --index-path index.json
```

Start the interactive UI:

```powershell
streamlit run app.py
```

The UI lets you select a source directory, configure chunk size, build an index, ask questions, and inspect the retrieved chunks and similarity scores.

## CLI usage

### Build an index

```text
python cli.py ingest PATHS [--index-path INDEX] [--max-chars SIZE]
```

Examples:

```powershell
python cli.py ingest .\docs .\src --index-path .\data\technical-docs.json
python cli.py ingest .\README.md --max-chars 1200
```

Supported extensions are `.md`, `.markdown`, `.py`, `.pyw`, `.txt`, and `.pdf`.

### Ask a question

```text
python cli.py ask QUESTION [--index-path INDEX] [--top-k COUNT] [--openai]
```

Examples:

```powershell
python cli.py ask "Where are session tokens stored?" --index-path index.json --top-k 5
python cli.py ask "Explain the deployment process" --index-path index.json --openai
```

When `--openai` is used, configure the model and key through environment variables:

```powershell
$env:OPENAI_API_KEY = "your-api-key"
$env:OPENAI_MODEL = "gpt-4o-mini"
python cli.py ask "How does authentication work?" --index-path index.json --openai
```

Do not commit API keys or generated index files containing private documentation to GitHub.

## Testing

Run the test suite from the repository root:

```powershell
python -m pytest -q
```

The tests verify:

- Markdown section metadata and line ranges
- Python function-boundary preservation
- Retrieval ranking for relevant documents
- JSON index save/load behavior
- Inline citation generation
- Prompt grounding instructions
- Refusal for an out-of-scope question

For a larger evaluation, extend `tests/test_rag.py` with 15–20 representative question/answer pairs covering both supported and unsupported questions. Useful metrics include retrieval hit rate, citation validity, refusal precision, and answer faithfulness.

## Configuration and extension points

### Chunking

The ingestion API accepts `max_chars` and `overlap` values:

```python
from rag_assistant.ingestion import ingest_paths

chunks = ingest_paths(
	["docs"],
	max_chars=1800,
	overlap=0.10,
)
```

Increase `max_chars` for longer explanations or decrease it when precise citations are more important. An overlap between 0.10 and 0.15 is a reasonable starting point for technical content.

### Retrieval

```python
from rag_assistant.retrieval import LocalIndex

index = LocalIndex(chunks)
results = index.search(
	"How are OAuth tokens rotated?",
	top_k=5,
	min_score=0.05,
)
```

The `min_score` threshold is also the primary safety boundary for the local implementation: no sufficiently similar chunk means no answer.

### Custom generation

The answerer accepts a callable, so another model provider can be added without changing ingestion or retrieval:

```python
from rag_assistant.generation import GroundedAnswerer

answerer = GroundedAnswerer(llm=my_model_completion_function)
answer = answerer.answer(question, results)
```

The callable receives the complete grounded prompt and should return a string response.

## Limitations

- TF-IDF is lexical retrieval; synonyms and paraphrases may not match as well as dense embeddings.
- PDF text extraction depends on document layout and the quality of `pypdf` extraction.
- The local answer mode presents relevant excerpts rather than synthesizing a natural-language response.
- The JSON index is designed for a small-to-medium local project, not concurrent production writes.
- Citation enforcement for arbitrary external model output is prompt-assisted and should be evaluated before production use.
- The current project provides a CLI and Streamlit interface; a FastAPI service can be added around the same index and answerer interfaces.

## Roadmap

- Add dense embeddings with a selectable local or hosted embedding provider.
- Add ChromaDB and FAISS persistence backends.
- Add a FastAPI endpoint for programmatic access.
- Add automated citation verification against retrieved chunk IDs.
- Add retrieval and answer-quality benchmarks with a larger labeled dataset.
- Add file watching and incremental index updates.
- Add document filters by source, language, section, and page.

## Security and privacy

This project can process private source files locally when using the default retrieval and answer modes. If OpenAI generation is enabled, retrieved context is sent to the configured provider. Review your organization’s data-handling requirements before indexing confidential documentation or enabling hosted generation.

Generated `index.json` files may contain complete document chunks and should be treated as sensitive if the source documents are sensitive.

## Contributing

1. Create a feature branch.
2. Add or update tests for behavioral changes.
3. Run `python -m pytest -q`.
4. Keep changes focused and preserve citation metadata across new pipeline components.
5. Open a pull request describing the design decision and validation performed.

## License

No license has been selected for this repository yet. Add a `LICENSE` file and update this section and the status badges before publishing the project publicly.
