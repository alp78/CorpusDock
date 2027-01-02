![CorpusDock](assets/logo.svg)

# CorpusDock

[![Test](https://github.com/alp78/CorpusDock/actions/workflows/test.yml/badge.svg)](https://github.com/alp78/CorpusDock/actions/workflows/test.yml)
[![Licence](https://img.shields.io/badge/licence-Apache_2.0-0E3A43)](LICENSE)
![Python](https://img.shields.io/python/required-version-toml?tomlFilePath=https%3A%2F%2Fraw.githubusercontent.com%2Falp78%2FCorpusDock%2Fmain%2Fpyproject.toml&logo=python&logoColor=white)
![Windows, macOS and Linux](https://img.shields.io/badge/platforms-Windows_%7C_macOS_%7C_Linux-4B6B73)
![Documents stay on your computer](https://img.shields.io/badge/documents-stay_on_your_computer-10B981)

CorpusDock reads the books, reports and procedures on your computer and finds the exact passage that answers a question, with the document and its place in it, such as the chapter and the page. An AI assistant such as Claude Code can use it as a library and quote it, and you can check every quotation against the original file.

- **Free and open source:** the code is published under the [Apache 2.0 licence](LICENSE).
- **Windows, macOS and Linux:** no account and no subscription are needed.
- **Documents on your computer:** reading, indexing and searching are local ([details](#where-your-data-goes)).

## Features

**Reading**

- Formats: PDF, Word (`.docx`), EPUB, MOBI and text files
- The names of chapters and sections come from the table of contents of a PDF or an EPUB, where it has one.
- Scanned PDF pages without a text layer are reported, never guessed.

**Search**

- CorpusDock finds passages by their words, by their meaning, or both.
- The question "after hours entry rules" finds "Night access requires a written permit".

**Citations**

- Every passage comes with its document and its place, for example `p. 12, 3 Site access > 3.2 Night access`.
- CorpusDock verifies that a quoted passage still matches the original file.

**AI assistants**

- Assistants connect through MCP, the common protocol for giving an assistant new tools.
- Besides searching, an assistant can list the chapters of a book and read a whole section.

```mermaid
flowchart LR
    A[Your documents] --> B[Read and split<br/>into passages]
    B --> C[(Local index)]
    Q[Question] --> D[Search by words<br/>and by meaning]
    C --> D
    D --> E[Exact passage<br/>and its source]
    E --> F[You or your assistant]
    E --> G[Check against<br/>the original file]
```

## Installation

You need about ten minutes and an internet connection. uv, the only tool to install, brings the right Python and every component.

### Windows

1. Open the Start menu, type `PowerShell` and open it. Install Git and uv, then close the window and open a new one:

   ```powershell
   winget install --id Git.Git -e
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```

### macOS

1. Open the **Terminal** application and install uv, then open a new Terminal window:

   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

macOS may offer to install the command line developer tools the first time you use `git`. Accept, wait for the end, then repeat the command.

### Linux

1. Install `git` and `curl` with your package manager, then uv. Open a new terminal afterwards. On Ubuntu and Debian:

   ```bash
   sudo apt install git curl
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

### Common steps

The commands are the same on the three systems.

1. **Download CorpusDock**

   ```bash
   git clone https://github.com/alp78/CorpusDock
   cd CorpusDock
   uv sync --extra local-models
   ```

2. **Create a folder for your documents**, then copy your files into it.

   ```bash
   mkdir documents
   ```

3. **Prepare the library**

   The first run downloads the model that splits text into sentences, about 560 MB. Repeat the second command whenever you add, change or remove a file.

   ```bash
   uv run corpusdock init .
   uv run corpusdock sync ./documents
   ```

4. **Search**

   ```bash
   uv run corpusdock search "written permit"
   ```

   Each result gives the source with its place, a code that starts with `ev-`, and the exact text. To check a passage against the original file, copy its code:

   ```bash
   uv run corpusdock verify ev-<code>
   ```

`uv run corpusdock doctor` shows the state of the library at any time. For a trial without any model download, add `--sentence-processor rule` to the `sync` command.

### Search by meaning

This option finds passages that express your idea in other words. It installs about 800 MB of components and downloads a 1.1 GB model once.

```bash
uv sync --extra local-models --extra semantic
uv run corpusdock embed --allow-model-download
uv run corpusdock search "after hours entry rules" --retrieval hybrid
```

Repeat `embed` after each `sync` that changes the documents. A graphics card speeds this up. For NVIDIA cards and Macs with an Apple chip, see [Persistent local semantic and hybrid search](#persistent-local-semantic-and-hybrid-search).

### Connect your AI assistant

With search by meaning in place, add the connection and register the library in your assistant. This example uses [Claude Code](https://code.claude.com/docs/en/setup). Replace both paths with the full path of your `CorpusDock` folder.

```bash
uv sync --extra local-models --extra semantic --extra mcp
claude mcp add my-library --scope user -- /path/to/CorpusDock/.venv/bin/corpusdock mcp --project /path/to/CorpusDock
```

On Windows, the program is `C:\path\to\CorpusDock\.venv\Scripts\corpusdock.exe`.

Then ask your assistant a question and tell it to use `my-library`. The assistant can search your books, open their chapters and check a quotation. It cannot change your documents. [Serve a corpus to an MCP client](#serve-a-corpus-to-an-mcp-client) lists the tools it receives.

## Model roles

CorpusDock gives each AI model one job and a name for it. Four of them belong to CorpusDock and run on your computer. The fifth, the Brain, is the assistant you connect.

| Role | Kind of model | Job | Needed for |
|---|---|---|---|
| [The Splitter](#the-splitter) | Sentence segmentation model | Finds where each sentence ends | Reading documents |
| [The Seeker](#the-seeker) | Embedding model | Finds passages by their meaning | Search by meaning |
| [The Judge](#the-judge) | Reranker | Puts the best answers first | Better order, with `--rerank` |
| [The Cartographer](#the-cartographer) | Language model for information extraction | Draws the map of concepts | Concept graph, optional |
| [The Brain](#the-brain) | Language model working as an agent | Asks, reads and answers | Answers in full sentences |

```mermaid
flowchart LR
    subgraph P[Preparing the library]
        D[Documents] --> S[The Splitter]
        S --> T[(Passages)]
        T --> K[The Seeker]
        K --> V[(Vectors)]
        T --> C[The Cartographer]
        C --> G[(Concept graph)]
    end
    subgraph A[Answering a question]
        B[The Brain] -->|question, put in several ways| K2[The Seeker]
        K2 -->|best 50 passages| J[The Judge]
        J -->|best passages first| B
    end
    V --> K2
    T -->|chapters and sections| B
    G --> B
```

### The Splitter

The Splitter is a sentence segmentation model: a transformer encoder specialised in token classification, which predicts at every point of a text whether a sentence ends there.

- **In CorpusDock:** `sync` runs it over every document. Whole sentences are then grouped into passages of about 1,200 characters.
- **Why it is needed:** a rule that looks for full stops fails on abbreviations, headings and text with missing punctuation. A passage cut in the middle of a sentence is hard to find and cannot be quoted.
- **With the others:** every other model reads the passages it makes possible, so its mistakes would reach all of them.

### The Seeker

The Seeker is an embedding model, also called a bi-encoder: it turns a text into a vector, here 1,024 numbers, so that texts with the same meaning lie close together.

- **In CorpusDock:** `embed` gives every passage its vector once. At search time only the question is embedded and compared with all the vectors. A search by words runs beside it and counts for less.
- **Why it is needed:** it finds "Night access requires a written permit" for the question "after hours entry rules", where no word is shared.
- **With the others:** it never reads a question and a passage together. That makes it fast over tens of thousands of passages but less precise about the order. It hands its best 50 to the Judge.

### The Judge

The Judge is a reranker, also called a cross-encoder: it reads the question and one passage together and scores how well the passage answers it.

- **In CorpusDock:** with `--rerank`, it reads the first 50 results and decides their order.
- **Why it is needed:** a vector keeps the subject of a passage and loses its details. On 105 test questions, a full answer stood first for 86 % with the Judge and for 65 % without it.
- **With the others:** it can only order what the Seeker found. Reading a library of 40,000 passages would take it almost an hour for each question.

### The Cartographer

The Cartographer is a large language model used for structured information extraction: it reads a passage and fills in a fixed form instead of writing freely.

- **In CorpusDock:** `analyze` has it note the concepts, claims and relations of each passage, each tied to the exact words that support it. `graph build` joins them into one map.
- **Why it is needed:** a search answers one question. The map shows which concepts the documents share and how they relate, before you know what to ask. It is optional, and slow without an NVIDIA card.
- **With the others:** it reads the Splitter's passages, and its map gives the Brain one more tool, `concepts`.

### The Brain

The Brain is a large language model working as an agent: it plans, calls tools and writes. It is not part of CorpusDock. Claude Code or any other assistant that speaks MCP can take the role.

- **In CorpusDock:** it asks the questions, puts each one in several ways and reads the passages it gets back. Where a passage is not enough, it opens the whole section. It answers with the document and the page.
- **Why it is needed:** the other models find and order text. None of them understands a request or writes an answer.
- **With the others:** it sees the passages that the Seeker and the Judge hand to it, and the sections it opens itself. A passage that none of them finds is missing from its answer. If it runs in the cloud, what it reads goes to its provider.

### Recommended models

| Role | Model | Download | Licence | Status |
|---|---|---|---|---|
| The Splitter | [`segment-any-text/sat-12l-sm`](https://huggingface.co/segment-any-text/sat-12l-sm) | 0.6 to 1.7 GB | MIT | Default |
| The Seeker | [`Qwen/Qwen3-Embedding-0.6B`](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) | 1.2 GB | Apache 2.0 | Default |
| The Judge | [`Yuanbao-Search/Yuanbao-Reranker-0.6B`](https://huggingface.co/Yuanbao-Search/Yuanbao-Reranker-0.6B) | 1.2 GB | Apache 2.0 | Default of `--rerank` |
| The Cartographer | [`Qwen/Qwen3.5-4B`](https://huggingface.co/Qwen/Qwen3.5-4B) | 9.3 GB | Apache 2.0 | Default of `analyze` |
| The Brain | Your assistant, such as Claude | | | Your choice |

- **The Splitter** was not compared here. Its makers score it highest of their models, 97.4 for English and 96.0 over many languages, and no newer model was found that claims to beat it ([their table](https://github.com/segment-any-text/wtpsplit)).
- **The Seeker** has stronger rivals when it works alone. Once the Judge has read the results, they gain about one point at most. That does not repay embedding a whole library again.
- **The Judge** was replaced in January 2027. Yuanbao-Reranker puts a full answer first for 86 % of the questions. Qwen3-Reranker, the earlier default, does so for 77 % at the same size and speed. Prism scores higher, with 89 % and a ranking quality of 84.5 against 80.5. It was not chosen because it takes about 7 seconds to read 50 passages, where Yuanbao-Reranker takes 4, and because it would need loading code of its own.
- **The Cartographer** was chosen in an [earlier test](benchmarks/analysis-v1/README.md). NuExtract3, built on the same model for this kind of work, has not been tried here.

### Comparison of the models tested

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/models-dark.svg">
  <img alt="Bars comparing six rerankers and four embedding models on 105 questions. The values are in the tables below." src="assets/models-light.svg">
</picture>

**The Judge: rerankers**

105 questions over two private book collections, the same 50 candidates for each model.

| Model | Full answer first (share of questions) | Source passage in first six (share of questions) | Ranking quality (nDCG of the first six, 0 to 100) | Speed (passages a second, M2 Pro) |
|---|---:|---:|---:|---:|
| [Prism-Qwen3.5-Reranker-0.8B](https://huggingface.co/infgrad/Prism-Qwen3.5-Reranker-0.8B) | 89 % | 74 % | 84.5 | 7.5 |
| [zoowork-instinct-reranker-0.8b](https://huggingface.co/srpone/zoowork-instinct-reranker-0.8b) | 85 % | 78 % | 81.5 | 10.2 |
| **[Yuanbao-Reranker-0.6B](https://huggingface.co/Yuanbao-Search/Yuanbao-Reranker-0.6B)** | **86 %** | **78 %** | **80.5** | **12.5** |
| [ettin-reranker-400m-v1](https://huggingface.co/cross-encoder/ettin-reranker-400m-v1) | 87 % | 70 % | 77.9 | 11.4 |
| [Qwen3-Reranker-0.6B](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) | 77 % | 73 % | 74.8 | 12.3 |
| [hs-rerank-1 (0.1B)](https://huggingface.co/hindsight-ai/hs-rerank-1) | 74 % | 67 % | 71.7 | 102.8 |
| No reranker | 65 % | 60 % | 66.7 | – |

**The Seeker: embedding models**

The same questions over 15,371 passages of those collections.

| Model | Ranking quality alone (question as asked, by meaning only) | Ranking quality with the Judge (question put in five ways) | Speed (passages a second, M2 Pro) |
|---|---:|---:|---:|
| [Nemotron-3-Embed-1B](https://huggingface.co/nvidia/Nemotron-3-Embed-1B-BF16) | 71.5 | 82.0 | 10.2 |
| [Octen-Embedding-0.6B](https://huggingface.co/Octen/Octen-Embedding-0.6B) | 66.1 | 82.1 | 17.9 |
| [opensearch-neural-embed-v1](https://huggingface.co/opensearch-project/opensearch-neural-embed-v1) | 65.6 | 80.7 | not measured |
| **[Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)** | **61.4** | **81.0** | **19.0** |

- **Ranking quality (nDCG):** 100 means that the first six passages are the best six that any of the searches found, in the best order.
- **Starting points:** the rerankers sort candidates found with each question put in five ways, by meaning and by words, in the whole collections. The embedding models were compared on a smaller part of them, and "alone" means the question as asked, by meaning only.
- **Two forms of reranking:** for Qwen3-Reranker and hs-rerank-1, the figures are for their order combined with the order of the search, which suited them better. For the others, they are for the reranker's own order.
- **Marks:** Claude Haiku graded how far each passage answers its question, without seeing which model had chosen it.
- **Limits:** the collections are private books, so the test cannot be repeated from this repository. Differences of less than about two points of ranking quality may be chance.

## Where your data goes

**Your files, the index and the models**

- They stay on your computer.
- Your original files are never modified.

**Model downloads**

- They are the only connections CorpusDock makes.
- They fetch public files and send no text from your documents.

**A connected assistant**

- It receives the passages and sections it asks for.
- If it runs in the cloud, they go to its provider.

## Licence and author

CorpusDock is published under the [Apache 2.0 licence](LICENSE). You may use, change and redistribute it, companies included, as long as you keep the copyright notice and the [NOTICE](NOTICE) file. The software comes without warranty. It is a pre-1.0 version, so commands may still change.

Designed and developed by [PERINGER](https://peringer.ch), IT services in French-speaking Switzerland: data platforms, AI and custom software.

---

# Technical reference

The rest of this page documents every command, guarantee and measurement. The examples use Bash and an activated environment (`source .venv/bin/activate`). Without activating it, put `uv run` before each command.

## Project status

CorpusDock registers, extracts, splits into sentences and indexes `.txt`, `.pdf`, `.epub`, `.mobi` and `.docx` files as versioned local artifacts.

Every search hit returns:

- the exact chunk text
- stable evidence and chunk IDs
- durable source locators
- the extraction coverage

**PDF files**

- Ingestion reads the text layer, and the bookmarks for the names of chapters and sections.
- Scanned pages are reported as unresolved and are never inferred from images.

**Search**

- Exact lexical search uses the words of the query.
- Semantic search uses a persistent local vector index.
- Hybrid search combines both with deterministic reciprocal-rank fusion, without changing the evidence.
- An optional local reranker reads the first fifty results against the question and reorders them.
- A versioned evaluator compares exact and semantic retrieval under the same evidence and citation contract.

**Derived analysis, optional**

- A local extraction stage derives reviewable concept mentions, claims, stance and relations from the exact evidence chunks.
- A concept graph resolves safe equivalents across the evidence and returns citation-ready support for the concepts you query.
- Derived analysis and graph projections never replace the source evidence.

Format extraction does not invoke Calibre, LibreOffice, Pandoc, or another system converter. TXT, EPUB, DOCX, and unencrypted MOBI parsing is implemented in the CorpusDock package using Python's standard library; MOBI includes uncompressed, PalmDOC, and HUFF/CDIC decoding. PDF text-layer extraction uses the pinned `pypdf` package. DRM-protected MOBI files and unknown compression types fail explicitly.

## Install and ingest

CorpusDock requires Python 3.11 or newer. The commands below use `uv` and activate the project environment so every subsequent `corpusdock` command resolves to this checkout:

```bash
uv sync --extra local-models
source .venv/bin/activate
corpusdock init .
corpusdock sync ./documents
corpusdock doctor
corpusdock search "citation anchors" --json
corpusdock eval ./judgments.json --json
```

The default quality profile uses the local ONNX `sat-12l-sm` Segment Any Text model. The model and tokenizer are downloaded and cached on first use; document text is not sent with those downloads, and sentence inference runs locally. Once cached, force a network-isolated run with:

```bash
HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 corpusdock ingest ./documents
```

Use `--sentence-processor rule` for the dependency-free local fallback. It preserves offsets but is less capable on multilingual or irregular text.

On NVIDIA systems, switch the mutually exclusive sentence runtime extra and request CUDA explicitly. CorpusDock fails instead of silently falling back when the CUDA execution provider is unavailable:

```bash
uv sync --extra local-models-cuda
corpusdock sync ./documents --sentence-device cuda
```

On a Mac with Apple silicon, install the PyTorch sentence runtime and request the GPU as `mps`. ONNX Runtime reaches Apple GPUs only through CoreML, which does not support this model's input sizes, so CorpusDock loads the same model's PyTorch weights in half precision. As with CUDA, a missing GPU is an error and never a silent fallback:

```bash
uv sync --extra local-models-mps --extra semantic
corpusdock sync ./documents --sentence-device mps
```

The device is recorded with each chunk artifact but is not part of its identity, so chunks made on one device are reused on another.

## Chapters and sections

A passage is cited by its chapter and section where the book carries a table of contents. For a PDF these are its bookmarks, and for an EPUB its navigation, EPUB 3 or NCX:

- A PDF passage is cited as `p. 12, 3 Site access > 3.2 Night access`. CorpusDock looks for each title in the text of the page its bookmark points to, so a section that starts halfway down a page gets only the passages below its title.
- An EPUB has no pages. Its passages are cited by chapter and by the heading they stand under, such as `3 Site access > Summary`. Many converted books mark their headings by style alone. Their titles then come from the table of contents, and passages end at them as at marked headings. A passage that no title covers is cited as `section 12, paragraph 40`, which is a position in the file and not a page.

A passage that reaches over two sections is named after the one that holds most of it. Some files list only their cover and copyright page. An entry that would cover more than half of a book therefore names nothing, and those pages are cited by number alone.

Not every file carries a table: of the 40 PDF books in the test library, 35 do. A Word or MOBI file is cited by its marked headings.

A corpus built by an earlier version gains the names with these two commands. Its passages keep their text and their IDs, so the sentence model is not needed and `embed` reuses every vector:

```bash
corpusdock sync ./documents
corpusdock embed
```

## Ingestion contract

```bash
corpusdock ingest ./documents
corpusdock ingest ./documents --extract-only
corpusdock ingest ./documents --register-only
```

`ingest` is additive: it never removes an earlier source merely because a path is absent from a later command. For a long-running corpus, use an authoritative input mirror instead:

```bash
corpusdock sync ./documents
corpusdock sync ./documents --configure-only
```

`sync` recursively hashes the directory, makes the manifest match its current contents, processes only missing or stale extraction/chunk artifacts, and atomically refreshes the exact index. Identical bytes have one content-derived source ID, so a rename updates path provenance without extracting or chunking the book again. New or changed bytes enter the queue; removing the last copy of a source from the directory prunes its extraction, chunks, semantic vector cache, and derived analysis records. An empty configured directory intentionally produces an empty corpus. Application upgrades alone do not invalidate extraction or chunks: rebuilds are tied to their schema and algorithm revisions, source bytes, parser or sentence-processor dependencies, sentence model, and chunking settings. When a book is extracted again and its text and anchors come out the same, its chunks are kept.

The configuration is stored in ignored `.corpusdock/pipeline.json`. After either `sync` form configures an input, every `corpusdock analyze` resume scans that input before loading the local AI model:

```bash
corpusdock sync ./documents --configure-only
corpusdock analyze --analysis-runtime vllm --device cuda --dtype bfloat16
```

The manifest, each per-source extraction, each per-source chunk artifact, the exact index, and each analysis batch are durable atomic checkpoints. A hard interruption may retry only the currently uncommitted unit; it cannot create duplicate committed sources, chunks, evidence IDs, vectors, or analysis rows.

Full ingestion calculates a SHA-256 digest, assigns a content-derived `src-...` ID, extracts source-anchored text, and creates structure-bounded sentence chunks. Derived content lives in `.corpusdock/extracted/` and `.corpusdock/chunks/`; both are local and ignored by Git. The original file remains the source of truth. Re-registering identical bytes preserves one source ID and records each observed local path.

All parser and decoder code ships with CorpusDock. No external conversion executable is discovered or called at runtime, and ingestion never sends document content to a network service.

PDF extraction reads an existing text layer only. A PDF with pages that contain no embedded text remains `partial`; those pages are recorded as unresolved and cannot produce fabricated evidence or chunks. Use a separately prepared text-accessible PDF when scanned-page content is required.

Use `corpusdock source <source-id>` to inspect a registered source as JSON. From a subdirectory, `ingest`, `sync`, `index`, `embed`, `analyze`, `graph`, `search`, `eval`, `verify`, `source`, and `doctor` discover the nearest initialized project; use `--project /path/to/project` to select one explicitly.

The search database lives at `.corpusdock/index.sqlite3` and is ignored by Git. It is an atomic, rebuildable SQLite FTS5 index over persisted chunks, not the canonical corpus. Re-run `corpusdock index` after ingestion. Search refuses stale indexes.

```bash
corpusdock search "data retention policy" --limit 10
corpusdock search '"quality assurance"' --json
corpusdock verify ev-<sha256> --json
```

Search is literal lexical retrieval: `--match all` is the default, with `any` and `phrase` alternatives. Joined letters that PDF fonts store as one character, such as ﬁ and ﬀ, are indexed as their plain letters, so `specific` also finds "speciﬁc". Excerpts keep the characters of the source. An index built by an earlier version gains this when `corpusdock index` is run again. `verify` revalidates the artifact chain and hashes an available original file before returning `source-anchor-confirmed`.

### Persistent local semantic and hybrid search

Install the optional semantic runtime, build vectors from the exact index, and query them locally:

```bash
uv pip install --torch-backend cpu -e '.[semantic]'
corpusdock embed --allow-model-download --device cpu
corpusdock search "how teams preserve operational knowledge" \
  --retrieval semantic --device cpu --json
corpusdock search "how teams preserve operational knowledge" \
  --retrieval hybrid --device cpu --json
```

`--allow-model-download` is needed only for the explicit first fetch of public model files. It never permits uploading document text. The resolved immutable revision is recorded in `.corpusdock/semantic.sqlite3`; later `embed` and semantic `search` runs are local-only by default and reuse `.corpusdock/models/`. Pass a compatible local model directory with `--embedding-model /path/to/model` to avoid a registry fetch entirely.

The semantic database contains normalized float32 vectors and stable source, chunk, and evidence IDs, but no excerpts or source paths. Results are resolved from the exact index and therefore return the same exact excerpts, locators, citations, coverage, and evidence IDs as lexical search. Run `corpusdock verify <evidence-id>` for live source-byte verification. Re-run `corpusdock embed` after rebuilding an exact index whose content changed. The builder reuses vectors by stable evidence ID and embeds only new or changed chunks; removed evidence is omitted. Semantic search rejects a stale or checksum-invalid index until that atomic rebuild completes.

Hybrid search requests up to 60 candidates from both SQLite FTS5 and the persistent semantic index, then applies reciprocal-rank fusion with `k=60`, where the ranking by words weighs 0.3 and the ranking by meaning 1. At equal weight, words pulled a strong dense ranking down: on 105 questions over two private corpora, the passage a question was written from stood in the first six for 47 %, against 55 % at this weight and 54 % by meaning alone. Agreement between the independent rankings is rewarded without trying to normalize incompatible BM25 and cosine scores. Ties use lexical rank, semantic rank, and stable evidence ID in that order, so the same indexes produce the same result order across platforms. The returned score is the fusion score; excerpts and citations still come unchanged from the exact index. Use `--match any` when a long natural-language query should contribute broad lexical candidates.

On supported NVIDIA hardware, install the CUDA runtime and use the GPU for both the one-time corpus build and query inference:

```bash
uv pip install --torch-backend auto -e '.[semantic]'
corpusdock embed --allow-model-download --device cuda
corpusdock search "how teams preserve operational knowledge" \
  --retrieval hybrid --device cuda
```

On Apple silicon, the same commands take `--device mps`. With the extra `mlx`, `embed` runs Qwen3 models through MLX, which embedded 19 to 25 passages a second on an M2 Pro instead of 8, with a cosine of at least 0.9997 to the vectors of the reference runtime. Existing vectors stay valid. `--embedding-batch-size` has no effect there, because a batch is then a number of tokens:

```bash
uv sync --extra local-models-mps --extra semantic --extra mlx
```

### Local reranking

`--rerank` lets a second local model, `Yuanbao-Search/Yuanbao-Reranker-0.6B`, read the first 50 results together with the question and decide their order. The model takes 1.2 GB and is fetched only with `--allow-model-download`. `--reranker-model` chooses another one:

```bash
corpusdock search "how teams preserve operational knowledge" \
  --retrieval hybrid --match any --rerank --allow-model-download --device mps
```

On 105 questions over two private corpora, each put in five ways, a full answer stood first for 86 % with the reranker and for 65 % without it. It was among the first six for 99 % and 94 %. Reading 50 passages takes about four seconds on an M2 Pro with the extra `mlx`. The [comparison of six rerankers](#comparison-of-the-models-tested) shows why this one is the default. Use a reranker to order a short list, not to filter a long one: over 300 candidates for a broad question, Qwen3-Reranker could not tell useful passages from the rest. The others have not been tried there.

### Evidence-grounded local analysis

CorpusDock can turn exact retrieval chunks into reviewable concept mentions, claims, stance, and relations without sending passages to a hosted model. The portable Transformers runtime works on CPU, CUDA, or Apple `mps`; the optional vLLM runtime provides the selected high-throughput NVIDIA path.

Install vLLM and first run the public regression gate:

```bash
uv sync --extra analysis-vllm
corpusdock analysis-eval benchmarks/analysis-v1/cases.json \
  --analysis-runtime vllm --allow-model-download \
  --device cuda --dtype bfloat16 --json
```

The measured default is `Qwen/Qwen3.5-4B` in BF16. CorpusDock resolves an immutable model revision, requires safetensors-only weights, rejects repositories containing Python or `auto_map` hooks, loads with `trust_remote_code=False`, disables thinking and stochastic sampling, and validates every candidate against exact local evidence. The first explicit download fetches public model files only. When downloads are not explicitly allowed, CorpusDock forces the registry offline and disables vLLM usage telemetry.

After the public gate passes, run a bounded pilot and then start full-corpus analysis:

```bash
corpusdock analyze --analysis-runtime vllm --device cuda \
  --dtype bfloat16 --limit 12 --json
corpusdock analyze --analysis-runtime vllm --device cuda \
  --dtype bfloat16 --json
corpusdock doctor --json
```

The pilot and full-corpus scopes are distinct runs. Repeating either command resumes when its selection, prompt, and stable extractor configuration match. Stable evidence that remains in the corpus is reused even when books were added, removed, changed, or moved between resumes; only newly selected evidence is sent through the local model. Each completed batch is committed atomically. Change `--no-resume` to start a distinct run. `corpusdock doctor --json` reports the latest run's exact scope, status, and committed progress without exposing document content. vLLM defaults to a cache-safe maximum batch of 16. Larger GPUs can opt into 32, while smaller GPUs can reduce `--analysis-batch-size` or `--vllm-gpu-memory-utilization`. The selected RTX 5080 public profile processed its nine requests in one 17.23-second batch while preserving a `1.0` valid and fully grounded response rate.

Analysis lives in ignored `.corpusdock/analysis.sqlite3`. It stores candidate labels, standalone propositions, typed relations, review state, evidence IDs, chunk-relative support offsets, and support hashes. The model cites local SaT evidence-unit IDs; deterministic code converts them to continuous exact spans. The database intentionally stores no source paths, excerpts, raw model output, or prompts. Claims preserve polarity, certainty, conditionality, attribution, and normative force so disagreement is retained rather than silently reconciled. Candidates are not accepted facts until reviewed.

For the portable fallback, install `.[analysis]` and omit `--analysis-runtime vllm`. On Apple silicon, pass `--device mps --dtype bfloat16`; it is far slower than vLLM on CUDA, so time a small `--limit` pilot before a whole corpus. Transformers also supports the optional `.[analysis,analysis-cuda]` bitsandbytes bakeoff path. Neither dynamic vLLM FP8 nor a larger 9B NF4 model beat the selected BF16 profile on the versioned quality gate, so faster or larger configurations are not selected at the expense of fidelity. See the [analysis benchmark and model decision](benchmarks/analysis-v1/README.md) for exact revisions, gates, measurements, limitations, and reproduction commands.

### Evidence-linked concept graph

Build the local graph after a completed analysis run, then search resolved concepts:

```bash
corpusdock graph build --json
corpusdock graph status
corpusdock graph query "failure prevention" --limit 5 --json
```

By default, `graph build` selects the completed run with the widest evidence coverage, then the newest completion time. Use `--run run-<sha256>` to project a specific completed run. The build is deterministic, checksummed, fully validated in a temporary SQLite database, and atomically replaces the previous graph only after both the exact index and selected analysis projection are confirmed unchanged.

The first resolution policy is deliberately conservative. It groups concept mentions only when both their labels and model-assigned types match after Unicode, case, whitespace, dash, quote, and edge-punctuation normalization. Thus capitalization variants can share a stable `gcon-...` node, while homonyms and incompatible types stay separate. Broader semantic synonyms are not silently merged; they require a later scored alias proposal and review step. Rejected candidates are excluded, while unreviewed, accepted, and needs-review candidates retain their state.

Graph queries search canonical labels and observed surface forms. Each result reports source and mention counts, linked claims, stance-preserving relation neighbors, and source-diverse support spans resolved at query time through the authoritative exact index. The JSON response includes the original citation locator and exact supporting text, so an agent can verify the evidence instead of treating a graph edge as fact.

The projection lives in ignored `.corpusdock/graph.sqlite3`. It does not copy original source paths or the exact index's excerpt records; those are resolved from the current exact index only when queried. A corpus change, selected-run change, candidate review, or checksum mismatch makes the graph stale or invalid and requires a rebuild.

## Serve a corpus to an MCP client

`corpusdock mcp` offers one corpus over standard input and output. A command-line search by meaning loads the embedding model on every call; the server loads it once, on the first query that needs it, and a session that never searches never loads it.

```bash
uv sync --extra local-models-mps --extra semantic --extra mcp   # on a Mac
claude mcp add my-library --scope user -- \
  /path/to/CorpusDock/.venv/bin/corpusdock mcp \
  --project /path/to/corpus-project --model-cache /path/to/models --device mps
```

**`search`**

- Returns ranked passages, each with its exact text and its place in the book
- Is semantic by default, hybrid or lexical on request
- Takes up to eight other phrasings of a question and returns one merged list
- Reranks its results when the server was started with `--rerank`

**`read`**

- Returns one passage with up to three neighbours on each side, in document order

**`sources`**

- Lists the documents in the corpus and the number of passages in each

**`contents`**

- Lists the chapters and sections of one book, each with its number of passages
- Shows the upper levels of a long table first, and opens one branch of it on request
- Uses the marked headings of a document that has no table of contents, and says so when there are none

**`section`**

- Returns the whole section that a passage stands in, in parts of twelve passages

**`verify`**

- Checks whether a passage still matches the original file on disk

**`concepts`**

- Returns concepts and their supporting passages
- Is offered only when a graph was built

Every tool is read-only: `sync`, `embed`, and `graph build` stay with the CLI, and a running server takes up a rebuilt index at its next query. After an update of CorpusDock, restart the assistant to give it the new tools. When the semantic index is missing or stale, a search falls back to words alone and says so in its answer. Passages are sent to the connected client, so a client backed by a hosted model sends what it reads to that provider.

## Retrieval evaluation

`corpusdock eval` measures a local index against a versioned JSON relevance dataset. It reports micro-averaged source Recall@k, query-averaged MRR@k, locator accuracy, live source-verification rate, search-only latency, SQLite index size, and process peak RSS where the operating system exposes it. Reports contain queries and stable source/evidence IDs, but never retrieved excerpts, citations, or source paths.

The project-authored generic v1 benchmark deliberately includes a paraphrase that exact lexical search cannot retrieve. Run the reproducible baseline with:

```bash
benchmark_project="$(mktemp -d)"
corpusdock init "$benchmark_project"
corpusdock ingest benchmarks/retrieval-v1/corpus \
  --project "$benchmark_project" --sentence-processor rule
corpusdock index --project "$benchmark_project"
corpusdock eval benchmarks/retrieval-v1/judgments.json \
  --project "$benchmark_project" --json
```

The evaluator rejects datasets whose judged source IDs are absent from the selected index. Live evidence verification is enabled by default; `--no-verify` measures only retrieval and locator judgments. See the [benchmark contract](benchmarks/retrieval-v1/README.md) for the schema and expected lexical baseline.

### Local semantic evaluation

The v2 benchmark adds generic English paraphrases, same-language multilingual queries, cross-lingual queries, and overlapping distractors. CorpusDock's measured quality-first default is `Qwen/Qwen3-Embedding-0.6B` at its full 1024 dimensions. The semantic adapter is optional, refuses repository Python, resolves an immutable model revision, and is local-only unless a model download is explicitly permitted.

Install a CPU-only semantic runtime and run the first evaluation:

```bash
uv pip install --torch-backend cpu -e '.[semantic]'
semantic_project="$(mktemp -d)"
corpusdock init "$semantic_project"
corpusdock ingest benchmarks/retrieval-v2/corpus \
  --project "$semantic_project" --sentence-processor rule
corpusdock index --project "$semantic_project"
corpusdock eval benchmarks/retrieval-v2/judgments.json \
  --project "$semantic_project" --limit 3 --retrieval semantic \
  --allow-model-download --device cpu --no-verify --json
```

Only public model files are fetched. CorpusDock does not upload document text; after the model is cached, omit `--allow-model-download` for a network-free run. A local model directory can be passed with `--embedding-model /path/to/model`.

On supported NVIDIA hardware, install an automatically selected PyTorch CUDA wheel and switch inference to the GPU:

```bash
uv pip install --torch-backend auto -e '.[semantic]'
corpusdock eval benchmarks/retrieval-v2/judgments.json \
  --project "$semantic_project" --limit 3 --retrieval semantic \
  --device cuda --no-verify --json
```

Semantic evaluation deliberately builds an ephemeral in-memory matrix so candidate models and dimensions can be compared without replacing the persistent index. Production semantic search uses `corpusdock embed` followed by a search with `--retrieval semantic` or `--retrieval hybrid`. After building the persistent index, evaluate the deployed fused path with:

```bash
corpusdock eval benchmarks/retrieval-v2/judgments.json \
  --project "$semantic_project" --limit 3 --retrieval hybrid \
  --device cuda --no-verify --json
```

See the [multilingual benchmark and model decision](benchmarks/retrieval-v2/README.md) for exact revisions, CPU/RAM/VRAM measurements, hybrid quality gates, rejected reranker experiment, limitations, and the reproducible lexical control.

## Principles

- Local-first: no source content leaves the machine by default.
- Citation-first: every retrieval result carries a durable source locator.
- Vendor-neutral: the core does not require an OpenAI, Anthropic, or other API key.
- Auditable: preserve originals, hashes, extraction records, and evidence anchors.
