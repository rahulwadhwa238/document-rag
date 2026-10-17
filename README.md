# Document RAG — Architecture, Low-Level Design, and How the Code Works

Let's treat this as a proper software engineering project review, not just a description of which files we created.

Your project, `document-rag`, is a Python-based document retrieval system. Its purpose is to let a user ask questions about documents and retrieve the most relevant passages, with source metadata such as document name, page number, and line range. This is the foundation of a Retrieval-Augmented Generation (RAG) system.

So far, we've built the document ingestion, chunking, embedding, semantic retrieval, basic in-memory indexing, storage utilities, tests, and GitHub CI setup. We have not yet completed the full question-answering application, integrated persistent storage into the index, or built the mobile interface.

I'll explain the design from the outside in, then follow a document and a query through the code, and finally discuss the engineering trade-offs and what remains to be built.

## 1. The architecture: what we have today

PDF document

Input document, currently a five-page URL-shortener design PDF

Ingestion pipeline

PDF Parser

Text + page/line metadata

Chunker

Overlapping text chunks

Retrieval layer

Embedding Service

Text → 384-dimensional vectors

Retriever / LocalIndex

Similarity ranking + space filter

Retrieved passages

Text, similarity score, document ID, page and line range

This diagram describes the core pipeline. The parser and chunker are used by `main.py`; the embedding service and retriever have been implemented and tested; `LocalIndex` adds in-memory vector reuse. The separate `IndexStorage` component has been written and tested, but it is not yet integrated into the index lifecycle.

The GitHub repository and CI workflow are separate from this runtime pipeline. They manage source code and test execution, not user documents or query processing.

### The key architectural distinction

A RAG system has two conceptually separate flows:

- Ingestion flow: transform a document into searchable units.
- Query flow: transform a question into a vector, retrieve relevant units, and eventually use those units to generate a grounded answer.

Our current implementation has most of the foundations for both flows, but it returns retrieved passages rather than a generated answer.

## 2. Project structure and responsibilities

Your current project structure is approximately:

```
document-rag/
├── app/
│   ├── __init__.py
│   ├── ingestion/
│   │   ├── __init__.py
│   │   ├── pdf_parser.py
│   │   └── chunker.py
│   └── retrieval/
│       ├── __init__.py
│       ├── embedding_service.py
│       ├── retriever.py
│       ├── local_index.py
│       └── index_storage.py
├── tests/
│   ├── test_pdf_parser.py
│   ├── test_chunker.py
│   ├── test_embedding_service.py
│   ├── test_retriever.py
│   ├── test_local_index.py
│   └── test_index_storage.py
├── data/
│   ├── documents/
│   ├── processed/
│   └── index/
├── main.py
├── requirements.txt
├── .gitignore
└── .github/
    └── workflows/
        └── tests.yml
```

The files under `tests/` correspond to the components above. Some details of the storage tests and the CI test fixture have been discussed and implemented incrementally, so treat the structure above as the intended current layout; we should verify it against the actual repository if we want an exact code audit.

Here is the responsibility of each layer.

| Component              | Responsibility                                         | What it should not do                                |
| ---------------------- | ------------------------------------------------------ | ---------------------------------------------------- |
| `pdf_parser.py`        | Read a PDF and extract text with source positions      | Generate answers or calculate embeddings             |
| `chunker.py`           | Split extracted text into retrieval-sized passages     | Read files or call an embedding model                |
| `embedding_service.py` | Convert text into vectors                              | Decide which document a user is authorized to access |
| `retriever.py`         | Rank eligible chunks by similarity                     | Parse PDFs or generate natural-language answers      |
| `local_index.py`       | Keep chunks and vectors together for repeated searches | Handle user authentication                           |
| `index_storage.py`     | Serialize chunks and vectors to disk                   | Decide which chunks are relevant                     |
| `main.py`              | Coordinate the current prototype                       | Become the home of every future feature              |
| `tests/`               | Verify behavior and protect against regressions        | Depend on your private documents being present in CI |

This separation is an example of separation of concerns. If we replace the embedding model, we shouldn't need to rewrite the PDF parser. If we change storage, we shouldn't need to rewrite the chunking algorithm.

## 3. Document ingestion: how a PDF becomes structured data

Let's start with `app/ingestion/pdf_parser.py`.

The parser uses PyMuPDF, imported as `pymupdf`, to open the PDF and extract text.

Its public function is:

```
def extract_document(file_path: str) -> dict:
```

It receives a file path and returns a Python dictionary containing the extracted document.

### 3.1 The execution sequence

1. Convert the supplied path into a `Path` object.
2. Check whether the path refers to an existing file. Raise `FileNotFoundError` if it does not.
3. Open the PDF with a context manager, so the document is closed after extraction.
4. Iterate over each page, using zero-based indexes internally and one-based page numbers in the output.
5. Extract page text with `page.get_text("text", sort=True)`.
6. Split the extracted text into lines, remove surrounding whitespace, and omit blank lines from the structured `lines` list.
7. Return document metadata and page content.

The key point is that the parser is not returning only a giant string. It preserves page boundaries, which are important for source citations later.

### 3.2 Example output

For the URL-shortener design PDF, the result has this general shape:

```
{    "document_name": "sample.pdf",    "page_count": 5,    "pages": [        {            "page_number": 1,            "text": "TECHNICAL DESIGN DOCUMENT\n...",            "lines": [                {                    "line_number": 1,                    "text": "TECHNICAL DESIGN DOCUMENT"                }            ]        }    ]}
```

The example is abbreviated, but the actual output includes the pages and their extracted content.

Why keep both `text` and `lines`?

- `text` preserves the extracted page text for general processing.
- `lines` gives the chunker a structured sequence of non-empty lines.
- `page_number` allows us to cite the correct page.

The parser uses `enumerate(extracted_text.splitlines(), start=1)` before filtering blank lines. Therefore, `line_number` reflects the original split-line position, not the position within the filtered list.

That distinction matters. If a chunk contains 12 non-empty lines, its original line range might be `1–29`, because blank lines between those lines have been omitted from the chunk.

### 3.3 Why the parser uses a context manager

The code follows this pattern:

```
with pymupdf.open(path) as document:    ...
```

This ensures that the PDF resource is closed when the block exits, including when an exception occurs.

It is preferable to opening a file and relying on the Python process to clean it up eventually.

### 3.4 Limitations of the current parser

The current parser extracts embedded text. It does not yet perform OCR on scanned PDFs. A scanned page that contains only an image may produce little or no useful text.

Also, PyMuPDF's line ordering and layout extraction can be imperfect for multi-column documents, tables, and diagrams. `sort=True` helps with ordering, but does not reconstruct every document layout perfectly.

These are known extension points, not reasons to discard the parser.

## 4. Chunking: why we don't embed an entire document

Next is `app/ingestion/chunker.py`.

An embedding model transforms text into a vector. If we embed an entire long document as one unit, a query about one small section may retrieve the whole document, and the embedding may blend multiple unrelated topics.

Instead, we split the document into smaller passages called chunks.

Our function is:

```
def chunk_document(    document: dict,    space_id: str,    document_id: str,    max_lines: int = 12,    overlap_lines: int = 2,) -> list[dict]:
```

### 4.1 The chunking algorithm

The current algorithm works page by page:

1. Read the page's non-empty `lines` list.
2. Take up to `max_lines` entries.
3. Build a chunk containing their joined text and source metadata.
4. Advance the starting position by `max_lines - overlap_lines`.
5. Repeat until the page is exhausted.
6. Start a new chunking sequence for the next page.

The important formula is:

\\[ \text{step} = \text{max\\\_lines} - \text{overlap\\\_lines} \\]

With the current defaults:

\\[ 12 - 2 = 10 \\]

So each chunk contains at most 12 non-empty line entries, and the next chunk starts 10 entries later. This produces two overlapping entries when there are enough lines.

Illustrative overlap

Chunk 1

1

2

3

4

5

6

7

8

9

10

11

12

Chunk 2

11

12

13

14

15

16

17

18

19

20

21

22

Green cells illustrate the two shared entries: 11 and 12 in the first chunk, which appear again in the second.

Overlap is useful because a concept can begin at the end of one chunk and continue at the beginning of the next. Without overlap, the two parts might become disconnected during retrieval.

### 4.2 Chunk metadata

Each generated chunk contains fields like:

```
{    "chunk_id": "doc_sample_chunk_1",    "space_id": "space_demo",    "document_id": "doc_sample",    "document_name": "sample.pdf",    "page_number": 1,    "line_start": 1,    "line_end": 29,    "text": "TECHNICAL DESIGN DOCUMENT\n..."}
```

The chunk ID identifies the chunk, while the document and space IDs establish its ownership. The page and line fields are the basis of citations.

The `chunk_number` increments across pages, so chunk IDs remain distinct within one call to `chunk_document()`.

### 4.3 Why chunking resets at page boundaries

The current implementation does not create a chunk that combines the end of page 1 with the beginning of page 2.

That is a deliberate, simple first version. It makes citations straightforward: every chunk belongs to one source page.

The trade-off is that a sentence or section spanning two pages can be split. We can improve this later with section-aware chunking, but we should first make the current behavior reliable and well-tested.

### 4.4 Why the parameter validation matters

The chunker rejects invalid configurations:

- `max_lines` must be positive.
- `overlap_lines` cannot be negative.
- `overlap_lines` must be smaller than `max_lines`.

Without these checks, a zero or negative step could cause incorrect behavior or an infinite loop.

This is an example of defensive programming: reject invalid input at the component boundary rather than allowing a subtle failure deeper in the pipeline.

## 5. Embedding service: how text becomes searchable by meaning

Now we reach `app/retrieval/embedding_service.py`.

The embedding service uses the model:

`sentence-transformers/all-MiniLM-L6-v2`

It runs through the Sentence Transformers library and produces 384-dimensional vectors.

### 5.1 What is an embedding?

An embedding is a numerical representation of text. The model maps a passage to a point in a 384-dimensional vector space.

For example, these two passages use different words:

- “Redis stores frequently accessed URL mappings.”
- “The service caches popular redirects in memory.”

A suitable semantic embedding model may place these passages relatively close together because their meanings are related.

By contrast, a passage about an unrelated subject may be farther away.

This is the capability that makes semantic search different from a keyword search. It does not require every word in the question to appear verbatim in the document.

A simplified representation looks like this:

Text input

“Redis caches popular URL redirects.”

Sentence Transformer

384-dimensional vector (illustrative first values)

0.12

-0.04

0.38

0.07

…

0.21

The numbers above illustrate the format only; they are not actual output from your model.

The model is not storing a dictionary of fixed meanings. It has learned a transformation from text to vectors during training.

### 5.2 What `EmbeddingService` exposes

The service has two main methods.

`embed_texts(texts)`

- Accepts a list of strings.
- Returns a NumPy array of vectors.
- Returns a correctly shaped empty array when the input list is empty.
- Uses `normalize_embeddings=True`.
- Uses `convert_to_numpy=True`.

`embed_query(query)`

- Rejects an empty or whitespace-only query.
- Encodes the query using the same model.
- Returns the first vector from the resulting one-item batch.

Both documents and queries must use the same compatible embedding model. If we index documents with one model and query with a different, incompatible model, their vectors may not be comparable.

### 5.3 Why normalize embeddings?

For vectors \\(a\\) and \\(b\\), cosine similarity is:

\\[ \operatorname{cosine}(a,b)= \frac{a\cdot b}{\\|a\\|\\|b\\|} \\]

The normalization option makes each non-zero embedding approximately unit length:

\\[ \\|a\\|\approx 1 \\]

Then the dot product is approximately the cosine similarity:

\\[ \operatorname{cosine}(a,b)\approx a\cdot b \\]

This is why the retrieval code can use a simple matrix multiplication instead of separately calculating the norm of each vector.

### 5.4 Why the return type is `np.ndarray`

We changed the service's type annotations to use `np.ndarray` because Pylance could not infer a common array type from a function returning `[]` in one branch and a NumPy array in another.

Returning an empty array with shape `(0, 384)` solves two problems:

1. It makes the return type consistent.
2. It preserves the expected number of vector dimensions, even when there are no texts.

The fixed dimension of 384 is appropriate for this specific model. If we later support multiple models with different embedding dimensions, we should derive and validate the dimension rather than hardcoding it throughout the system.

### 5.5 Where the model runs

The model is downloaded from Hugging Face on first use and then loaded from the local cache. Normal embedding inference can run locally.

The Hugging Face authentication warning you saw earlier relates to downloading model files without a token. It does not mean your PDFs are being uploaded to Hugging Face.

However, the application is not yet a completely offline-first installation process: a fresh environment still needs access to the model files or an independently provisioned model cache.

## 6. Semantic retrieval: how a question finds passages

The next component is `app/retrieval/retriever.py`.

This is the core of the query path.

Its public operation is conceptually:

```
retriever.search(    query="How is caching handled in the URL shortener?",    chunks=chunks,    space_id="space_demo",    top_k=3,    min_score=0.30,)
```

The two important parameters are:

- `top_k`: the maximum number of results to return.
- `min_score`: the minimum similarity score required for a result to be retained.

### 6.1 The search algorithm

1. Validate the query and `top_k`.
2. Filter the supplied chunks by `space_id`.
3. Return an empty list immediately if the space has no eligible chunks.
4. Embed the eligible chunk text and embed the query.
5. Calculate the dot product between every chunk vector and the query vector.
6. Sort the chunk indexes by similarity score, highest first.
7. Discard results below `min_score` and stop after collecting `top_k` results.
8. Return the original chunk metadata and text, with a `score` field added.

Let's examine the mathematical part.

Suppose there are \\(N\\) eligible chunks, each with an embedding of dimension \\(d=384\\).

The chunk embedding matrix has shape:

\\[ E\in\mathbb{R}^{N\times384} \\]

The query embedding is a vector:

\\[ q\in\mathbb{R}^{384} \\]

The score calculation is:

```
scores = chunk_embeddings @ query_embedding
```

Mathematically:

\\[ s=Eq \\]

The result is an array of \\(N\\) similarity scores. Each score represents how closely one chunk vector aligns with the query vector.

The code then sorts those scores:

```
ranked_indices = np.argsort(scores)[::-1]
```

This gives the chunk positions in descending score order.

### 6.2 A worked example

Imagine the query is:

> How is caching handled in the URL shortener?

The document contains three candidate passages:

| Passage                                       | Approximate similarity from your earlier run |
| --------------------------------------------- | -------------------------------------------- |
| Page 1 — broad document introduction          | 0.6192                                       |
| Page 4 — cache TTL and Redis failure          | 0.5915                                       |
| Page 2 — Redis lookup and PostgreSQL fallback | 0.4777                                       |

The algorithm sorts these results in exactly that order. It does not understand that page 4 may be the most specific answer; it knows only the similarity scores.

This is a key distinction between semantic relevance and answer quality. A passage can be semantically close to a question without being the best evidence for answering it.

That is why later we may want hybrid retrieval, section-aware chunking, or a reranker. But first, we should validate this baseline using known questions and expected passages.

### 6.3 The minimum score filter

We added a threshold check:

```
if score < min_score:    break
```

Because the scores are already sorted from highest to lowest, once a score falls below the threshold, all subsequent results will also fall below it. We can stop early.

If there are no results, the caller can display:

```
No sufficiently relevant passages found.
```

Your unrelated giraffe-versus-lion query returned an empty list, which demonstrated this behavior.

But the threshold is not a proof that an answer exists. It is a heuristic. A high score does not guarantee factual support, and a low score does not necessarily mean a passage is irrelevant. We need to evaluate thresholds against a representative set of questions.

### 6.4 The space filter and the security boundary

The retriever filters chunks before ranking:

```
permitted_chunks = [    chunk for chunk in chunks    if chunk["space_id"] == space_id]
```

This is good data-isolation design because unrelated spaces are not included in the candidate search.

However, this is not yet complete multi-user authorization.

At present, the method accepts a `space_id` argument. If a future API lets an untrusted client choose any `space_id`, a user could potentially request another space. The eventual backend must authenticate the user and determine their authorized spaces on the server before calling the retrieval layer.

There are two distinct controls:

- Retrieval filtering: search only chunks that belong to the authorized space.
- Authorization: establish that the requesting user is allowed to access that space in the first place.

We have implemented the first control in the prototype. We have not yet implemented the second.

## 7. `LocalIndex`: why we created a second retrieval component

You may have noticed that both `retriever.py` and `local_index.py` perform similarity ranking. Why do we have both?

They serve related but different purposes.

### `SemanticRetriever`

The original retriever accepts a list of chunks for every search. In its current design, it embeds the eligible chunks again each time a query arrives.

That makes it useful for proving the retrieval algorithm, but inefficient for repeated searches.

### `LocalIndex`

`LocalIndex` stores chunks and their embeddings together in memory.

Its two main operations are:

```
index.add_chunks(chunks)
```

and:

```
results = index.search(    query="How is caching handled?",    space_id="space_demo",    top_k=3,)
```

The first operation calculates embeddings and stores them. The second operation reuses those embeddings.

### 7.1 Internal data structures

The index maintains two related structures:

```
self.chunks: list[dict[str, Any]]
```

and:

```
self.embeddings: np.ndarray
```

Think of these as two aligned collections.

Chunk metadata

Index 0

chunk_1 · space_a

Index 1

chunk_2 · space_b

Embedding matrix

Row 0

Vector for chunk_1

Row 1

Vector for chunk_2

Row i in the embedding matrix must correspond to chunk i in the metadata list. This alignment is an important invariant.

The core invariant is:

\\[ |\text{chunks}|=\text{embeddings.shape}[0] \\]

If the chunk list has 100 entries, the embedding matrix must have 100 rows. Otherwise, a similarity score could be attached to the wrong document passage.

### 7.2 How `add_chunks()` works

Conceptually, the method:

1. Returns immediately if the supplied list is empty.
2. Extracts the text from each chunk.
3. Embeds the texts as a batch.
4. If the index is empty, assigns the new embedding matrix.
5. Otherwise, appends the rows using `np.vstack`.
6. Appends copies of the chunk dictionaries to the chunk list.

Batch embedding is preferable to embedding each passage individually because it reduces per-call overhead.

The index reuses vectors during search, which avoids repeatedly running the model against all existing documents.

### 7.3 How `LocalIndex.search()` works

The query path is similar to the original retriever, but it doesn't recompute the stored chunk embeddings.

It embeds the query once, identifies the indexes belonging to the requested space, selects the corresponding rows, calculates the scores, and maps the winning row indexes back to their original chunks.

This mapping is important: NumPy returns positions in the filtered matrix, whereas the chunk metadata remains in the original list. The implementation uses the corresponding original indexes to retrieve the correct metadata.

### 7.4 Current limitations of `LocalIndex`

The index is still a prototype.

- Memory-only: a process restart clears the index.
- Duplicate insertion: calling `add_chunks()` repeatedly with the same document can add duplicate chunks.
- No document replacement: there is not yet a robust operation to remove old chunks and replace them with newly indexed content.
- No concurrency management: simultaneous mutations and searches have not been designed or tested.
- Linear search: the current implementation calculates similarity against every eligible vector. This is fine for a small corpus, but it scales linearly with the number of vectors.

For our initial five-page PDF, this is a sensible trade-off. We should not add a vector database just for the sake of using one. First, we need correct indexing, persistence, and access control.

## 8. `IndexStorage`: persistence is a separate concern

We created `app/retrieval/index_storage.py` to save chunks and embeddings on disk.

This component is different from `LocalIndex`:

- `LocalIndex` handles in-memory data and search.
- `IndexStorage` handles serialization and deserialization.

The planned storage files are:

```
data/index/
├── chunks.json
└── embeddings.npy
```

### 8.1 Why two file formats?

The chunk metadata contains ordinary data: strings, numbers, IDs, and text. JSON is a readable format for that information.

The embeddings are a numerical matrix. NumPy's `.npy` format is designed for storing arrays and can load them directly into a NumPy array.

That means we don't need to convert a large numerical matrix into a verbose JSON representation.

### 8.2 Save operation

The storage component checks that the number of chunks equals the number of embedding rows before saving.

Conceptually:

```
if len(chunks) != embeddings.shape[0]:    raise ValueError(...)
```

It then serializes the chunk list and saves the embedding matrix.

### 8.3 Load operation

The load operation:

1. Checks whether both files exist.
2. Returns empty data if the index has not yet been created.
3. Loads chunk metadata from JSON.
4. Loads the NumPy matrix with `allow_pickle=False`.
5. Validates that the chunk count and embedding row count match.

`allow_pickle=False` is a sensible safety choice because loading pickled NumPy objects can execute unsafe deserialization behavior. We only need numerical arrays here.

### 8.4 What is not solved yet

Saving and loading files is not the same as integrating persistence into the application.

The storage class has been implemented and its basic behavior tested. The next integration step is to make `LocalIndex` load the stored state on initialization or through an explicit load method, and save the state after successful indexing.

We also need to validate the model name, vector dimensions, and index format version. Otherwise, someone could load vectors created by an incompatible model and get meaningless retrieval scores.

For production-quality persistence, we should also consider atomic writes. Writing the metadata and embeddings separately can leave a partially updated index if the process crashes between writes. A manifest or versioned snapshot can help us detect incomplete or mismatched state.

We haven't implemented those guarantees yet.

## 9. `main.py`: the current application entry point

The `main.py` file currently acts as a small orchestration script. It connects the ingestion and retrieval components so we can test the pipeline end to end.

Its general execution flow is:

1\. Start `main.py`

2\. Extract the PDF

Calls `extract_document()`.

3\. Create chunks

Calls `chunk_document()` with space and document IDs.

4\. Initialize the embedding model

Loads the local model cache or downloads the model if needed.

5\. Run semantic search

Embeds the query and ranks eligible passages.

6\. Print results and save extracted JSON

Shows source metadata and the processed document output.

One architectural weakness is that `main.py` currently combines demonstration code with application orchestration and diagnostic printing. That is fine for a learning prototype, but eventually we should separate it into an ingestion service, a retrieval service, and an API layer.

We should also avoid loading the embedding model unnecessarily for operations that don't require it. A future command-line interface could provide separate commands for ingestion, indexing, searching, and inspecting the index.

At present, `main.py` is a development harness, not a web server. It doesn't expose an HTTP endpoint and doesn't have an interactive mobile interface.

## 10. Testing strategy: why we wrote so many small tests

You have been running:

```
python -m pytest -q
```

Your latest confirmed local result was 17 passing tests before the storage tests were added. The subsequent GitHub Actions run reported 19 passed and 1 failed, because `test_pdf_parser.py` attempted to open `data/documents/sample.pdf`, which is deliberately excluded from Git.

We should distinguish the confirmed results from the intended fix: the test was changed in the guidance to generate a temporary PDF, but we haven't yet confirmed that the new CI run passes.

### 10.1 Unit tests versus integration tests

A unit test verifies a component in isolation. An integration test checks that multiple components work together.

Your tests cover several useful categories:

| Test file                   | What it verifies                                                        |
| --------------------------- | ----------------------------------------------------------------------- |
| `test_pdf_parser.py`        | PDF extraction, page count, and text output                             |
| `test_chunker.py`           | Chunk sizes, overlap, metadata, page boundaries, and invalid parameters |
| `test_embedding_service.py` | Embedding output dimensions and normalization                           |
| `test_retriever.py`         | Ranking, score filtering, empty results, and space isolation            |
| `test_local_index.py`       | Adding chunks, searching, and space isolation                           |
| `test_index_storage.py`     | Saving, loading, empty indexes, and count validation                    |

### 10.2 Why fake embeddings are useful

In retrieval and index tests, we used a `FakeEmbeddingService` that returns predefined vectors.

For example:

```
"Redis is used for caching.": [1.0, 0.0]"PostgreSQL stores relational data.": [0.0, 1.0]
```

A caching query returns `[1.0, 0.0]`.

The dot product is deterministic:

\\[ [1,0]\cdot[1,0]=1 \\]

and:

\\[ [0,1]\cdot[1,0]=0 \\]

So we know exactly which chunk should rank first, without relying on model behavior.

This is good testing design because it separates two questions:

1. Does the retrieval algorithm rank vectors correctly?
2. Does the real embedding model produce useful vectors for our domain?

The first can be tested with deterministic vectors. The second requires model evaluation and representative questions.

### 10.3 Why the PDF test should generate a temporary file

Your first CI run failed because the parser test relied on a local PDF that wasn't in the repository.

The correct fix is to generate a tiny PDF inside pytest's `tmp_path` fixture. That gives the test its own disposable input file.

This improves reproducibility: a developer or CI runner can check out the repository and run the tests without needing your private document.

### 10.4 A useful testing improvement

The embedding-service test currently loads the real Sentence Transformers model. That can make CI slower and dependent on a model download.

For a stable CI pipeline, we should inject or mock the model in unit tests. We can then maintain a separate, optional integration test for the real model.

That gives us fast, predictable CI without sacrificing the ability to validate real embedding quality.

## 11. GitHub Actions: what CI actually does

We created the workflow file:

```
.github/workflows/tests.yml
```

The workflow is configured to run on pushes to `main` and pull requests targeting `main`.

Its high-level process is:

1. GitHub receives a push or pull request event.
2. A clean Ubuntu runner is allocated.
3. The repository is checked out.
4. Python 3.12 is installed.
5. Dependencies from `requirements.txt` are installed.
6. `python -m pytest -q` executes the tests.
7. GitHub reports a successful or failed workflow run.

The benefit is that your code is tested in a fresh environment instead of only in your MacBook's virtual environment.

This catches issues such as:

- Missing files that exist only on your machine.
- Missing dependencies in `requirements.txt`.
- Incorrect import paths.
- Tests that depend on local state or environment configuration.

CI is not deployment. It checks that your code can be tested successfully. It doesn't host your application or make it accessible from your phone.

We have set up CI; we have not yet established a deployment pipeline.

## 12. Security and data isolation: the important engineering risks

Because this project is intended to manage private documents, its security model is not an optional future detail.

### 12.1 Why a `space_id` exists

A space represents a logical collection of documents. Each chunk carries a `space_id`, so the retrieval layer can limit candidates to the requested space.

For example:

```
space_a
├── doc_1
│   ├── chunk_1
│   └── chunk_2
└── doc_2
    └── chunk_3

space_b
└── doc_3
    ├── chunk_4
    └── chunk_5
```

A query in `space_a` should never return chunks from `space_b`.

We have unit tests for this retrieval-level behavior. But the system doesn't yet have users, authentication, or a permission database.

### 12.2 The future authorization flow

When we introduce the API, the safe flow should be:

1. The user authenticates.
2. The backend determines which spaces that user may access.
3. The backend validates the requested space against those permissions.
4. Only then does it invoke retrieval for that space.
5. The response includes citations only for authorized source documents.

The backend must not blindly trust a `space_id` supplied by the browser.

### 12.3 Protecting document data

Your `.gitignore` excludes local PDFs, processed JSON, and generated indexes from Git. That's an important first safeguard, but it is not a complete security system.

We still need to consider:

- File upload validation and file-size limits.
- Path traversal and unsafe filenames.
- Authentication and authorization.
- Local storage permissions and backup policies.
- Deletion of document content and associated vectors.
- Safe error messages that don't expose private paths or content.
- Whether logs contain document text.
- Network encryption and authentication for remote access.

For the initial deployment, the safest approach is to keep the document processing and embedding runtime on your MacBook and expose it only through a secure private connection. We should not make an unauthenticated API publicly reachable.

## 13. What happens when we add actual RAG answer generation?

Right now, the system retrieves passages. A complete RAG application needs another component: an answer generator.

The future query flow should be:

User question

“How does Redis failure affect redirects?”

Retriever

Find relevant passages from the selected space.

Evidence selection

Keep the relevant passage text and source metadata.

Local language model

Generate an answer using the supplied evidence.

Grounded response

Answer + source document + page and line references.

For example, the design document contains a passage stating that Redis failure should degrade performance rather than correctness, and that cache misses should fall through to PostgreSQL.

A future local LLM could formulate an answer using that evidence and cite the relevant page and lines.

But there are three requirements we must implement rather than assume:

1. Evidence grounding: the answer must be supported by retrieved passages.
2. Abstention: if the documents don't provide sufficient evidence, the system should say so.
3. Citation integrity: citations must be derived from the retrieved chunk metadata, not invented by the LLM.

The current similarity threshold helps filter candidates, but it doesn't itself guarantee any of those three properties.

We have not yet added a local LLM, a prompt-construction layer, or a citation-validation layer.

## 14. What we have built versus what remains

Here is the honest status of the project based on our work so far.

PDF parsing and chunking

Extract text, retain page/line metadata, create overlapping chunks, and validate parameters.

Implemented

Local embeddings and semantic retrieval

Generate vectors, rank by dot product, filter by space and minimum score.

Implemented

In-memory index

Reuse embeddings across searches in one running process.

Implemented

Basic index storage

JSON and NumPy save/load utilities with basic consistency checks. Not yet connected to LocalIndex.

Component built

Private GitHub repository and CI workflow

Repository is live and GitHub Actions is configured. The first run failed because a test required an ignored PDF; a passing run after the fixture fix has not yet been confirmed.

CI verification pending

Persistent index integration

Load and save index state automatically, handle document updates and deletions, and validate model compatibility.

Not complete

API, UI, and mobile access

FastAPI, a responsive browser interface, authentication, and secure remote access.

Not started

Generated answers and citations

Local LLM, evidence-grounded prompts, abstention, and citation validation.

Not started
