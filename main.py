import sys
import os
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import pdfplumber
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_and_chunk_pdf(file_path):
    """Load PDF and split into chunks with page tracking."""
    chunks = []
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, 
        chunk_overlap=200,
        separators=["\n\n", "\n", ".", " "]
    )
    
    with pdfplumber.open(file_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            
            # Skip empty pages
            if not text or text.strip() == "":
                continue
            
            # Split this page's text into chunks
            page_chunks = splitter.split_text(text)
            
            # Add each chunk with metadata
            for chunk_text in page_chunks:
                chunks.append({
                    "text": chunk_text,
                    "page_number": page.page_number,
                    "source": os.path.basename(file_path)
                })
    
    print(f"Loaded {len(chunks)} chunks from {file_path}")
    return chunks


def embed_chunks(chunks):
    """Embed all chunks using bge-small-en model."""
    print("Loading embedding model...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    
    # Extract just the text from chunks
    texts = [chunk["text"] for chunk in chunks]
    
    # Encode all texts at once (batch processing is faster)
    print(f"Embedding {len(texts)} chunks...")
    embeddings = model.encode(texts, batch_size=32, show_progress_bar=True)
    
    print(f"Embeddings shape: {embeddings.shape}")
    return embeddings


def create_faiss_index(embeddings):
    """Create FAISS index from embeddings."""
    print("Creating FAISS index...")
    
    # Get dimensions from embeddings
    dimension = embeddings.shape[1]
    
    # Create index (IndexFlatL2 = exact search with L2 distance)
    index = faiss.IndexFlatL2(dimension)
    
    # Add embeddings to index
    index.add(embeddings.astype('float32'))
    
    print(f"FAISS index created with {index.ntotal} vectors")
    return index


def query_index(query_text, index, chunks):
    """Query the index and return relevant chunks."""
    print(f"Querying: {query_text}")
    
    # Load model and embed query
    model = SentenceTransformer('all-MiniLM-L6-v2')
    query_embedding = model.encode(query_text)
    
    # Search FAISS for top-5 most similar vectors
    k = 5
    distances, indices = index.search(
        np.array([query_embedding]).astype('float32'), 
        k
    )
    
    # Return the actual chunk data, not just indices
    results = []
    for rank, idx in enumerate(indices[0]):
        if 0 <= idx < len(chunks):
            results.append({
                "rank": rank + 1,
                "chunk": chunks[idx],
                "distance": distances[0][rank]
            })
    
    return results


def main():
    """Main execution: load PDF, embed, index, and query."""
    pdf_path = "data/sample-contract.pdf"  # Updated filename
    
    # Check if PDF exists
    if not os.path.exists(pdf_path):
        print(f"Error: PDF not found at {pdf_path}")
        print("Please make sure sample-contract.pdf is in the data/ folder")
        return 1
    
    # Phase 1: Load and chunk
    print("\n=== Phase 1: Loading and chunking PDF ===")
    chunks = load_and_chunk_pdf(pdf_path)
    
    if len(chunks) == 0:
        print("Error: No chunks extracted from PDF. Check the file.")
        return 1
    
    # Phase 2: Embed all chunks
    print("\n=== Phase 2: Embedding chunks ===")
    embeddings = embed_chunks(chunks)
    
    # Phase 3: Create index
    print("\n=== Phase 3: Creating FAISS index ===")
    index = create_faiss_index(embeddings)
    
    # Phase 4: Interactive query loop
    print("\n=== Phase 4: Query mode ===")
    print("Type your questions. Type 'quit' or 'exit' to stop.\n")
    
    while True:
        user_query = input("Enter question ('quit' to exit): ").strip()
        
        if user_query.lower() in {"quit", "exit"}:
            print("Exiting.")
            break
        
        if not user_query:
            print("Please enter a valid question.\n")
            continue
        
        # Query and get results
        results = query_index(user_query, index, chunks)
        
        # Display results
        print(f"\n{'='*80}")
        print(f"Found {len(results)} relevant sections:")
        print(f"{'='*80}\n")
        
        for result in results:
            chunk = result["chunk"]
            relevance_score = round((1 - result['distance']) * 100, 1)  # Converts distance to similarity 
            
            print(f"Result #{result['rank']}")
            print(f"  Page: {chunk['page_number']}")
            print(f"  Relevance: {relevance_score:.1f}%")
            print(f"  Source: {chunk['source']}")
            print(f"  Text:")
            print(f"  {'-'*76}")
            
            # Print text in a more readable way (wrapped)
            text = chunk['text']
            if len(text) > 300:
                text = text[:300] + "..."
            
            for line in text.split('\n'):
                print(f"  {line}")
            
            print(f"  {'-'*76}\n")
        print()
    
    return 0


if __name__ == "__main__":
    sys.exit(main())