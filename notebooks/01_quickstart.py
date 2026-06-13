import marimo

__generated_with = "0.21.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    from src.picosearch import PicoSearch

    return PicoSearch, mo


@app.cell
def _(mo):
    mo.md("""
    # PicoSearch quickstart playground

    This is an interactive playground:

    1. edit documents in the text area or upload a .txt/.md file
    2. edit your query and top-k
    3. inspect ranked results immediately
    """)


@app.cell
def _(mo):
    default_documents_text = """Python is a practical language for data analysis, scripting, and automation.
    Machine learning systems learn patterns from examples and make predictions.
    Natural language processing helps software understand search queries and text.
    PicoSearch combines keyword extraction with BM25 retrieval for fast search.
    BM25 is a ranking method that scores how well documents match a query."""

    documents_text = mo.ui.text_area(
        value=default_documents_text,
        label="Documents (one document per line)",
        rows=8,
    )
    query_text = mo.ui.text(
        value="BM25 retrieval",
        label="Query",
    )
    top_k_input = mo.ui.slider(
        start=1,
        stop=10,
        value=3,
        label="Top K",
    )
    use_uploaded_file = mo.ui.switch(
        value=False,
        label="Use uploaded document file",
    )
    uploaded_documents_file = mo.ui.file(
        filetypes=[".txt", ".md"],
        multiple=False,
        kind="area",
        label="Optional: Upload a text file with one document per line",
    )
    return (
        documents_text,
        query_text,
        top_k_input,
        uploaded_documents_file,
        use_uploaded_file,
    )


@app.cell
def _(
    documents_text,
    mo,
    query_text,
    top_k_input,
    uploaded_documents_file,
    use_uploaded_file,
):
    mo.md("## Controls")
    mo.vstack(
        [
            mo.hstack([query_text, top_k_input], justify="start"),
            documents_text,
            use_uploaded_file,
            uploaded_documents_file,
        ],
        justify="start",
    )


@app.cell
def _(documents_text, uploaded_documents_file, use_uploaded_file):
    documents_from_text_area = [line.strip() for line in documents_text.value.splitlines() if line.strip()]

    uploaded_contents = uploaded_documents_file.contents()
    if use_uploaded_file.value and uploaded_contents:
        uploaded_text = uploaded_contents.decode("utf-8", errors="ignore")
        active_documents = [line.strip() for line in uploaded_text.splitlines() if line.strip()]
        documents_source = "uploaded file"
    else:
        active_documents = documents_from_text_area
        documents_source = "text area"
    return active_documents, documents_source


@app.cell
def _(active_documents, documents_source):
    documents_preview = {
        "documents_source": documents_source,
        "documents_ingested": len(active_documents),
        "sample_document": active_documents[0] if active_documents else "No documents yet",
    }
    return (documents_preview,)


@app.cell
def _(PicoSearch, active_documents, query_text, top_k_input):
    search_engine = None
    results = []
    run_message = ""

    if not active_documents:
        run_message = "Add at least one document to run search."
    elif not query_text.value.strip():
        run_message = "Add a non-empty query to run search."
    else:
        search_engine = PicoSearch(verbose=False)
        search_engine.ingest(active_documents)

        top_k = min(top_k_input.value, search_engine.corpus_size)
        results = search_engine.search(query_text.value, top_k=top_k)
    return results, run_message, search_engine


@app.cell
def _(mo, run_message):
    if run_message:
        mo.md(f"### Status\n\n{run_message}")


@app.cell
def _(active_documents, search_engine):
    corpus_summary = {
        "documents_ingested": len(active_documents),
        "corpus_size": 0,
        "keyword_vocabulary_size": 0,
    }

    if search_engine is not None:
        corpus_summary["corpus_size"] = search_engine.corpus_size
        corpus_summary["keyword_vocabulary_size"] = len(search_engine.keyword_vocabulary)
    return (corpus_summary,)


@app.cell
def _(mo):
    mo.md("""
    ## Corpus summary
    """)


@app.cell
def _(corpus_summary, documents_preview, mo):
    mo.vstack([
        documents_preview,
        corpus_summary,
    ])


@app.cell
def _(mo, query_text, top_k_input):
    mo.md(
        f"""
        ## Search request

        - Query: `{query_text.value}`
        - Requested results: `{top_k_input.value}`
        """,
    )


@app.cell
def _(results):
    result_rows = [
        {
            "rank": rank,
            "document_index": result.document_index,
            "score": round(result.score, 3),
            "document_text": result.document_text,
        }
        for rank, result in enumerate(results, start=1)
    ]
    return (result_rows,)


@app.cell
def _(mo):
    mo.md("""
    ## Ranked results
    """)


@app.cell
def _(result_rows):
    result_rows


if __name__ == "__main__":
    app.run()
