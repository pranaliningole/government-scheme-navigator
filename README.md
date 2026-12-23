# 🎓 Government Scheme Navigator

A Retrieval-Augmented Generation (RAG) assistant that helps students discover government scholarships and check their eligibility, with answers cited by source file and page.

## The problem

Scholarship information is spread across long official documents with detailed eligibility rules. Students can miss schemes they qualify for simply because finding and understanding those rules takes time.

## What it does

- Collects the student’s details before searching
- Retrieves the most relevant passages from scheme documents
- Checks eligibility condition by condition
- Cites the source file and page
- Says it does not know when the documents do not contain the answer

## How it works

```mermaid
flowchart LR
    A[Scheme documents] --> B[Chunks] --> C[BGE embeddings] --> D[(ChromaDB)]
    E[Student details and question] --> F[MMR retriever]
    D --> F --> G[Prompt with rules] --> H[Gemini] --> I[Cited answer]
```

MMR (Maximal Marginal Relevance) picks passages that are relevant but not repetitive.

## Tech stack

| Part | Tool |
|---|---|
| Language | Python |
| Framework | LangChain |
| Embeddings | bge-small-en-v1.5 |
| Vector database | ChromaDB |
| LLM | Google Gemini |
| Package manager | uv |

## Getting started

**You need:** Git, [uv](https://docs.astral.sh/uv/) and a Gemini API key.

```bash
git clone https://github.com/pranaliningole/government-scheme-navigator.git
cd government-scheme-navigator
uv sync
```

Create a `.env` file in the project root:

```
GOOGLE_API_KEY=your_api_key
```

Build the database once, then start the assistant:

```bash
uv run python src/government_scheme_navigator/create_database.py
uv run python src/government_scheme_navigator/main.py
```

Press `0` to exit.

## Example

**Question:** Which engineering scholarships are available for OBC students in Maharashtra?

**Answer:**

```
TODO: paste the real output from your program
```

## Limitations

- Answers are limited to the documents in the database
- Terminal interface and English only, for now
- Your details and question are sent to the Gemini API, so avoid entering ID or bank numbers
- This is a student project, not an official service. Always confirm eligibility and deadlines on the official portal.

## Roadmap

- [ ] Web interface
- [ ] Hindi and Marathi support
- [ ] Deadline checking
- [ ] Schemes for farmers

## Author

**Pranali Ingole** · [GitHub](https://github.com/pranaliningole) · [LinkedIn](https://www.linkedin.com/in/pranali-n-ingole/)