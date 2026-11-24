'''
The model returns a numpy array. Each row represents one bowling ball document, and each column represents a learned numerical feature.
The numbers aren't things like RG or differential. They're learned features representing the meaning of the document. This enables semantic
retrieval.
'''

import json
from sentence_transformers import SentenceTransformer
from document_preparation import bowling_ball_to_text

# Load the master dataset
with open("master_bowling_balls.json", "r", encoding = "utf-8") as file:
    bowling_balls = json.load(file)

# Convert all bowling balls into text documents
documents = []
for ball in bowling_balls:
    document = bowling_ball_to_text(ball)
    documents.append(document)

# Load the pretrained embedding model
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# Generate embeddings for all documents
embeddings = model.encode(documents, show_progress_bar = True)

# Verify the results
print(f"Number of documents: {len(documents)}")
print(f"Embedding matrix shape: {embeddings.shape}")
print(f"First 5 embedding values: {embeddings[0][:5]}")

assert embeddings.shape == (33, 384) # 33: the number of bowling ball documents in the dataset, 384: the number of numerical features in each document's embedding
print("Embedding generation successful!")