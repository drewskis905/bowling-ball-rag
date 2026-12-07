
# Bowling Ball RAG Assistant

**CECS 456 – Machine Learning Final Project**

A Retrieval-Augmented Generation (RAG) system that answers questions about bowling ball specifications using information extracted from the 2025 Storm Products Inc. (SPI) catalog.

The project implements and compares two retrieval designs:

1. **Semantic RAG:** Sentence Transformers + ChromaDB
2. **Hybrid RAG:** Sentence Transformers + BM25 + Reciprocal Rank Fusion (RRF)

Both designs use the same pretrained Qwen2.5 language model to generate answers from retrieved catalog information.

## 1. Project Overview

The goal is to develop a domain-specific question-answering system that retrieves bowling ball specifications and generates answers supported by the original catalog.

The assistant can answer questions about:

- Coverstocks and core types
- Radius of gyration (RG)
- Differential and PSA differential
- Factory finishes
- Available weights and color variants
- Comparisons between bowling ball models

The system is designed to acknowledge insufficient information when the retrieved catalog does not support an answer.

### RAG Pipeline

```text
User Question
      |
      v
Retrieval Method
      |
      +---- Semantic Search (ChromaDB)
      |
      +---- Hybrid Search (ChromaDB + BM25 + RRF)
      |
      v
Top 3 Retrieved Documents
      |
      v
Qwen2.5 3B (Ollama)
      |
      v
Generated Answer + Source Citations
```

## 2. Dataset

**Source:** 2025 Storm Products Inc. Catalog (`2025_SPI-Reprint-small.pdf`)

The dataset contains bowling ball information from three SPI brands:

- Storm
- Roto Grip
- 900 Global

Information was extracted from the PDF and stored in structured JSON files.

### Dataset Statistics

| Category | Count |
|---|---:|
| Main bowling ball model records | 33 |
| Variant records | 19 |
| Total retrieval documents | 52 |
| Embedding dimensions | 384 |

Each model record includes its brand, model name, description, specifications by weight, available variants, and original catalog page.

### Document Preparation

The structured records are converted into readable text for retrieval.

To preserve variant information, the system creates:

- One document for each main bowling ball model.
- One additional document for each variant, including its parent model specifications.

This results in 52 searchable documents.

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Application development |
| pdfplumber | Catalog PDF extraction |
| Sentence Transformers | Text embedding generation |
| all-MiniLM-L6-v2 | Pretrained embedding model |
| ChromaDB | Local vector database |
| rank-bm25 | BM25 keyword retrieval |
| Reciprocal Rank Fusion | Hybrid ranking |
| Ollama | Local LLM runtime |
| Qwen2.5 3B | Answer generation |

The system uses pretrained embedding and language models. No additional model training or fine-tuning is performed.

## 4. Project Files

```text
bowling-ball-rag/
|
|-- 2025_SPI-Reprint-small.pdf
|-- prepare_corpus.ipynb
|
|-- storm_bowling_balls.json
|-- roto_bowling_balls.json
|-- global_bowling_balls.json
|-- master_bowling_balls.json
|-- bowling_balls.json
|
|-- document_preparation.py
|-- generate_embeddings.py
|-- semantic_search.py
|-- hybrid_search.py
|-- rag_answer.py
|
|-- README.md
|-- .gitignore
|
|-- chroma_db/                 # Generated locally
```

### Important Python Files

**`document_preparation.py`**

Converts JSON bowling ball records into readable text documents containing descriptions and numerical specifications.

**`generate_embeddings.py`**

Demonstrates embedding generation for the 33 main model records using the pretrained `all-MiniLM-L6-v2` model.

**`semantic_search.py`**

Prepares the 52 retrieval documents, generates embeddings, creates the local ChromaDB collection, and performs a sample semantic search.

**`hybrid_search.py`**

Performs semantic and BM25 retrieval, combines the rankings using RRF, and returns the top three matching documents.

**`rag_answer.py`**

The main RAG application. It accepts a question, retrieves the top three documents using the selected design, generates an answer with Qwen2.5, prints the sources, and measures total response time.

## 5. Installation

The project was developed and tested using Python 3.13 on Windows.

### Step 1: Clone the Repository

```powershell
git clone https://github.com/drewskis905/bowling-ball-rag.git
cd bowling-ball-rag
```

Repository access is required if the repository is private.

### Step 2: Create a Python Virtual Environment

```powershell
python -m venv .venv
```

Activate it in PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 3: Install Python Dependencies

```powershell
python -m pip install chromadb sentence-transformers rank-bm25 ollama pdfplumber
```

The first execution of Sentence Transformers may download the pretrained embedding model from Hugging Face.

### Step 4: Install Ollama

Download and install Ollama:

https://ollama.com/download

Verify the installation:

```powershell
ollama --version
```

Download the language model:

```powershell
ollama pull qwen2.5:3b
```

Ensure the Ollama service is running before executing the RAG application.

## 6. Running the Application

All commands should be executed from the repository's root directory.

### Step 1: Build the ChromaDB Collection

```powershell
python semantic_search.py
```

This script:

1. Loads `master_bowling_balls.json`.
2. Prepares 52 retrieval documents.
3. Checks document token lengths.
4. Generates document embeddings.
5. Stores documents, metadata, and embeddings in ChromaDB.
6. Runs a sample semantic search.

Expected verification output includes:

```text
Prepared 52 retrieval documents!
All documents fit within the model's token limit!
Embedding shape: (52, 384)
Documents stored in ChromaDB: 52
```

The database is saved in the generated `chroma_db/` directory.

**Important:** This step must be completed before running `hybrid_search.py` or `rag_answer.py` on a fresh installation.

### Step 2: Test Hybrid Retrieval (Optional)

```powershell
python hybrid_search.py
```

This runs a sample hybrid retrieval query and displays the top three results along with their semantic ranks, BM25 ranks, and RRF scores.

The test question is defined inside `hybrid_search.py` and can be modified.

### Step 3: Run the Complete RAG Application

```powershell
python rag_answer.py
```

Enter a question when prompted.

Example:

```text
Enter your Question: What are the RG and PSA values for the 14-pound Origin EX?
```

Example answer:

```text
Retrieved documents:
[1] 900 Global Origin EX
[2] Storm Ion Max
[3] 900 Global Origin

Generated answer:
The 14-pound Origin EX has an RG value of
2.49 and a PSA differential of 0.02. [1]

Total response time: ...
```

The retrieved document order and response time can vary.

### Switching Between Retrieval Designs

Open `rag_answer.py` and locate:

```python
retrieval_method = "semantic"
```

Use `"semantic"` for Design 1 or `"hybrid"` for Design 2.

Save the file and rerun:

```powershell
python rag_answer.py
```

No database rebuilding is required when switching retrieval methods.

## 7. Retrieval Design

### Design 1: Semantic Retrieval

Semantic retrieval converts the user's question into a 384-dimensional embedding using `all-MiniLM-L6-v2`.

ChromaDB compares this query embedding with the stored document embeddings and returns the three closest documents.

This approach focuses on semantic similarity rather than exact keyword matching.

### Design 2: Hybrid Retrieval

Hybrid retrieval combines:

1. **Semantic search:** Ranking by vector similarity.
2. **BM25:** Ranking based on keyword relevance.
3. **Reciprocal Rank Fusion:** Combining both rankings.

The RRF score is calculated as:

```text
RRF(d) = 1 / (60 + semantic_rank)
       + 1 / (60 + BM25_rank)
```

The final three highest-ranked documents are selected.

Both designs use the same underlying 52-document corpus.

## 8. Answer Generation

Both retrieval designs use the locally hosted `qwen2.5:3b` model through Ollama.

The LLM receives:

- The user's question
- Three retrieved catalog documents
- Instructions to answer using the provided evidence
- Source references for citations

The model is configured with:

```python
options = {"temperature": 0}
```

The system prompt instructs the model not to invent unsupported specifications and to acknowledge insufficient evidence when necessary.

Generated answers are checked for correctness and whether the cited documents support the claims.

## 9. Evaluation Methodology

Both RAG designs were evaluated using the same 10 bowling ball questions.

The evaluation includes:

- Hit@1 and Hit@3 for single-target retrieval questions
- Multi-document retrieval checks
- Answer correctness
- Supporting citations and evidence
- Response time
- Handling of unanswerable questions

### Retrieval Results

Hit@1 and Hit@3 were evaluated on questions Q1–Q8.

| Metric | Semantic | Hybrid |
|---|---:|---:|
| Hit@1 | 50% | 75% |
| Hit@3 | 75% | 87.5% |

Questions Q9 and Q10 required multiple relevant documents and were evaluated separately.

### End-to-End Answer Results

| Metric | Semantic | Hybrid |
|---|---:|---:|
| Correct answers | 6/10 | 7/10 |
| Correct answers with citations | 5/10 | 6/10 |

Hybrid RAG achieved higher retrieval and answer-correctness scores on the recorded test set.

However, both systems made mistakes even when relevant information was retrieved. This demonstrates that successful retrieval does not guarantee correct answer generation.

### Response-Time Results

Response time was measured with Python's `time.perf_counter()`.

Timing begins immediately after the user submits a question and ends when the language model completes answer generation.

Measurements include collection access, embedding-model initialization, retrieval, and LLM generation.

| Metric | Semantic | Hybrid |
|---|---:|---:|
| Mean response time | 1.45 s | 0.93 s |
| Median response time | 0.99 s | 0.92 s |

These results use the original 10 evaluation questions.

The recorded timings represent individual executions rather than repeated-trial benchmarks. Startup and local runtime conditions may affect results.

### Unanswerable Questions

Three additional questions tested whether the systems acknowledged missing catalog information:

1. What is the retail price of the Storm Ion Max?
2. What is the warranty period for the Roto Grip RST Hyperdrive?
3. How many units of the 900 Global Origin EX were sold in 2025?

Both systems appropriately acknowledged insufficient information on all three questions.

| Metric | Semantic | Hybrid |
|---|---:|---:|
| Appropriate abstentions | 3/3 | 3/3 |
| Mean response time | 2.07 s | 1.53 s |
| Median response time | 1.51 s | 1.49 s |

These three questions were evaluated separately from the original 10-question answer-correctness test.

## 10. Limitations

The project has several limitations:

- The dataset covers only the selected bowling ball models in the 2025 SPI catalog.
- The RAG system does not retrieve current prices, inventory, or external product information.
- Restricting retrieval to three documents limits coverage for questions requiring a complete list of matching models.
- Correct retrieval does not always result in a correct generated answer.
- The LLM can occasionally produce unsupported claims or omit citations.
- Results are based on a relatively small evaluation set.
- Response times depend on the hardware and local model runtime.

## 11. Reproducing the Experiments

To reproduce the evaluation:

1. Install the dependencies and Qwen2.5 model.
2. Run `semantic_search.py` to build the ChromaDB collection.
3. Set `retrieval_method = "semantic"` in `rag_answer.py`.
4. Run each of the 10 evaluation questions and record the generated answers and response times.
5. Change `retrieval_method = "hybrid"`.
6. Repeat the same questions using the hybrid design.
7. Compare retrieval success, answer correctness, evidence support, and response times.
8. Repeat the three unanswerable questions using both designs.

For controlled comparisons, use the same dataset, embedding model, LLM, prompt, and final retrieval limit for both designs.

The recorded evaluation questions and results are maintained separately from the application code.

## 12. Conclusion

This project demonstrates how retrieval-augmented generation can be used to answer domain-specific bowling ball questions using structured product specifications.

The comparison showed that hybrid retrieval improved Hit@1, Hit@3, and answer correctness on the selected evaluation questions.

The experiments also highlighted important limitations in retrieval coverage, evidence selection, citation reliability, and LLM-generated responses.

Overall, the project demonstrates the value of combining semantic and keyword retrieval while emphasizing the importance of evaluating retrieval quality and answer correctness separately.

## References

- Storm Products Inc. — 2025 SPI Catalog
- Sentence Transformers: https://www.sbert.net/
- all-MiniLM-L6-v2: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
- ChromaDB: https://www.trychroma.com/
- rank-bm25: https://pypi.org/project/rank-bm25/
- Ollama: https://ollama.com/
- Qwen2.5: https://ollama.com/library/qwen2.5

