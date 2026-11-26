import json
import chromadb
from sentence_transformers import SentenceTransformer
from document_preparation import bowling_ball_to_text

# Load the master data
with open("master_bowling_balls.json", "r", encoding = "utf-8") as file:
    bowling_balls = json.load(file)

# Prepare documents and metadata
documents = []
ids = []
metadatas = []
for i, ball in enumerate(bowling_balls):
    # Main bowling ball document (without its variants)
    main_ball = {**ball, "variants": []}

    documents.append(bowling_ball_to_text(main_ball))
    ids.append(f"ball_{i}")

    metadatas.append({
        "brand": ball["brand"],
        "model": ball["name"],
        "variant": "",
        "source_page": ball["source_page"]
    })

    # Separate document for each variant
    for j, variant in enumerate(ball["variants"]):
        variant_ball = {**ball, "variants": [variant]}

        documents.append(bowling_ball_to_text(variant_ball))
        ids.append(f"ball_{i}_variant_{j}")

        metadatas.append({
                "brand": ball["brand"],
                "model": ball["name"],
                "variant": variant["name"],
                "source_page": ball["source_page"]
            })

print(f"Prepared {len(documents)} retreival documents!")

# Load the embedding model
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# Check that none of the documents will be truncated
max_tokens = model.max_seq_length

for i, document in enumerate(documents):
    token_count = len(model.tokenizer.encode(document, add_special_tokens = True, truncation = False))

    if token_count > max_tokens:
        raise ValueError(f"Document {ids[i]} had {token_count} tokens, which exceeds the {max_tokens}-token limit.")

print("All documents fit within the model's token limit!")

# Generate embeddings
embeddings = model.encode(documents, show_progress_bar = True)

print("Embedding shape: ", embeddings.shape)

# Create the ChromaDB databasee
client = chromadb.PersistentClient(path = "./chroma_db")

collection = client.get_or_create_collection(name = "bowling_ball_semantic")

# Store the embeddings and documents
collection.upsert(ids = ids,
                  embeddings = embeddings.tolist(),
                  documents = documents,
                  metadatas = metadatas
)

print(f"Documents stored in ChromaDB: {collection.count()}")

# Test semantic search
question = "Which bowling balls use a polyester coverstock?"

# Convert the question into an embedding
query_embedding = model.encode([question])

# Retrieve the 3 closest documents
results = collection.query(query_embeddings = query_embedding.tolist(), n_results = 3)

# Display the results
for i in range(len(results["ids"][0])):
    metadata = results["metadatas"][0][i]
    print(f"\nResult {i + 1}")
    print(f"Brand:", metadata["brand"])
    print(f"Model:", metadata["model"])
    print(f"Variant:", metadata["variant"])
    print(f"Source page:", metadata["source_page"])
    print(f"Distance:", results["distances"][0][i]) # Results include a distance value (smaller distance means a closer match)
    print("\nRetrieved document:")
    print(results["documents"][0][i])