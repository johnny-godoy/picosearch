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
    mo.md(
        """
    # Incremental updates playground

    This notebook shows how results change as your corpus grows.

    - Provide an initial document set
    - Provide an additional document set
    - Optionally upload additional documents from file
    - Compare search results before and after ingestion
    """,
    )


@app.cell
def _(mo):
    default_initial_documents_text = """Employees can request new hardware through the IT service desk portal.
Travel expenses must be submitted within 30 days of the trip."""
    default_new_documents_text = """Remote employees can request a home office stipend once per year.
Conference tickets are reimbursed after manager approval and receipt upload.
The support team answers hardware replacement requests within two business days."""

    initial_documents_text = mo.ui.text_area(
        value=default_initial_documents_text,
        label="Initial documents (one per line)",
        rows=5,
    )
    new_documents_text = mo.ui.text_area(
        value=default_new_documents_text,
        label="New documents to add (one per line)",
        rows=6,
    )
    query_text = mo.ui.text(
        value="How do I get help paying for work equipment?",
        label="Query",
    )
    top_k_input = mo.ui.slider(start=1, stop=10, value=3, label="Top K")
    use_uploaded_new_documents = mo.ui.switch(value=False, label="Use uploaded file for new documents")
    uploaded_new_documents_file = mo.ui.file(
        filetypes=[".txt", ".md"],
        multiple=False,
        kind="area",
        label="Optional: Upload new documents file",
    )

    return (
        initial_documents_text,
        new_documents_text,
        query_text,
        top_k_input,
        uploaded_new_documents_file,
        use_uploaded_new_documents,
    )


@app.cell
def _(
    initial_documents_text,
    mo,
    new_documents_text,
    query_text,
    top_k_input,
    uploaded_new_documents_file,
    use_uploaded_new_documents,
):
    mo.md("## Controls")
    mo.vstack(
        [
            initial_documents_text,
            new_documents_text,
            mo.hstack([query_text, top_k_input], justify="start"),
            use_uploaded_new_documents,
            uploaded_new_documents_file,
        ],
        justify="start",
    )


@app.cell
def _(initial_documents_text):
    initial_documents = [line.strip() for line in initial_documents_text.value.splitlines() if line.strip()]
    return (initial_documents,)


@app.cell
def _(new_documents_text, uploaded_new_documents_file, use_uploaded_new_documents):
    text_area_new_documents = [line.strip() for line in new_documents_text.value.splitlines() if line.strip()]
    new_document_file_contents = uploaded_new_documents_file.contents()

    if use_uploaded_new_documents.value and new_document_file_contents:
        new_document_file_text = new_document_file_contents.decode("utf-8", errors="ignore")
        new_documents = [line.strip() for line in new_document_file_text.splitlines() if line.strip()]
        new_documents_source = "uploaded file"
    else:
        new_documents = text_area_new_documents
        new_documents_source = "text area"

    return new_documents, new_documents_source


@app.cell
def _(PicoSearch, initial_documents, new_documents, query_text, top_k_input):
    search_engine = None
    before_results = []
    after_results = []
    run_message = ""

    if not initial_documents:
        run_message = "Add at least one initial document."
    elif not new_documents:
        run_message = "Add at least one new document."
    elif not query_text.value.strip():
        run_message = "Add a non-empty query."
    else:
        search_engine = PicoSearch(verbose=False)
        search_engine.ingest(initial_documents)

        before_top_k = min(top_k_input.value, search_engine.corpus_size)
        before_results = search_engine.search(query_text.value, top_k=before_top_k)

        search_engine.ingest(new_documents)

        after_top_k = min(top_k_input.value, search_engine.corpus_size)
        after_results = search_engine.search(query_text.value, top_k=after_top_k)

    return search_engine, before_results, after_results, run_message


@app.cell
def _(mo, run_message):
    if run_message:
        mo.md(f"### Status\n\n{run_message}")


@app.cell
def _(after_results, before_results):
    comparison_rows = [
        {
            "phase": "before update",
            "rank": rank,
            "score": round(result.score, 3),
            "document_text": result.document_text,
        }
        for rank, result in enumerate(before_results, start=1)
    ]
    comparison_rows.extend(
        {
            "phase": "after update",
            "rank": rank,
            "score": round(result.score, 3),
            "document_text": result.document_text,
        }
        for rank, result in enumerate(after_results, start=1)
    )
    return (comparison_rows,)


@app.cell
def _(initial_documents, new_documents, new_documents_source, search_engine):
    index_summary = {
        "initial_documents": len(initial_documents),
        "new_documents": len(new_documents),
        "new_documents_source": new_documents_source,
        "final_corpus_size": 0,
        "keyword_vocabulary_size": 0,
    }

    if search_engine is not None:
        index_summary["final_corpus_size"] = search_engine.corpus_size
        index_summary["keyword_vocabulary_size"] = len(search_engine.keyword_vocabulary)

    return (index_summary,)


@app.cell
def _(mo, query_text):
    mo.md(
        f"""
        ## Query used in both searches

        `{query_text.value}`
        """,
    )


@app.cell
def _(mo):
    mo.md("""
    ## Index summary
    """)


@app.cell
def _(index_summary):
    index_summary


@app.cell
def _(mo):
    mo.md("""
    ## Results before and after adding documents
    """)


@app.cell
def _(comparison_rows):
    comparison_rows


if __name__ == "__main__":
    app.run()
