import re
import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

# Load existing ChromaDB collection
client = chromadb.PersistentClient(path = "./chroma_db")

collection = client.get_collection(name = "bowling_ball_semantic")

data = collection.get(include = ["documents", "metadatas"])

ids = data["ids"]
documents = data["documents"]
metadatas = data["metadatas"]

print(f"Loaded {len(documents)} documents from ChromaDB!")

# Prepare BM25
def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower()) # converts text into lowercase word tokens

tokenized_documents = [tokenize(doc) for doc in documents]
bm25 = BM25Okapi(tokenized_documents)

# Load the same pretrained embedding model
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# Test question
question = "What coverstock does the Storm Ion Max use?"

# Semantic retrieval
query_embedding = model.encode([question])

semantic_results = collection.query(query_embeddings = query_embedding.tolist(), n_results = len(ids))

semantic_ids = semantic_results["ids"][0]

# BM25 retrieval
bm25_scores = bm25.get_scores(tokenize(question)) # calculates a BM25 relevance score for every document

bm25_order = sorted(range(len(ids)), key = lambda i: bm25_scores[i], reverse = True) # sort documents from highest to lowest score

bm25_ids = [ids[i] for i in bm25_order]

# Combine rankings for RRF
rrf_scores = {doc_id: 0.0 for doc_id in ids}

for ranked_ids in [semantic_ids, bm25_ids]:
    for rank, doc_id in enumerate(ranked_ids, start = 1):
        rrf_scores[doc_id] += 1 / (60 + rank) # use Reciprocal Rank Fusion which considers where each document ranks in each search

# Select the top 3 hyprid results
top_3 = sorted(rrf_scores, key = rrf_scores.get, reverse = True)[:3]

# Display results
metadata_by_id = dict(zip(ids, metadatas))
document_by_id = dict(zip(ids, documents))

semantic_ranks = {
    doc_id: rank
    for rank, doc_id in enumerate(semantic_ids, start = 1)
}

bm25_ranks = {
    doc_id: rank
   for rank, doc_id in enumerate(bm25_ids, start=1)
}

for rank, doc_id in enumerate(top_3, start = 1):
    metadata = metadata_by_id[doc_id]

    print(f"\nResult {rank}")
    print("Brand:", metadata["brand"])
    print("Model:", metadata["model"])
    print("Variant:", metadata["variant"])
    print("Source page:", metadata["source_page"])
    print("Semantic rank:", semantic_ranks[doc_id])
    print("BM25 rank:", bm25_ranks[doc_id])
    print("RRF score:", rrf_scores[doc_id])

    print("\nRetrieved document:")
    print(document_by_id[doc_id])