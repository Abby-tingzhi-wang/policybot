"""
PolicyBot - PDF Ingestion Pipeline
Loads PDF documents, splits into chunks, embeds and stores in ChromaDB.
"""

import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

# Load environment variables
load_dotenv()

# --- Step 1: Load PDF ---
def load_pdf(file_path: str):
    """Load a PDF file and return a list of pages."""
    loader = PyPDFLoader(file_path)
    pages = loader.load()
    print(f"Loaded {len(pages)} pages from {file_path}")
    return pages


# --- Step 2: Split into chunks ---
def split_documents(pages, chunk_size=1000, chunk_overlap=200):
    """Split pages into smaller chunks for better retrieval."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    chunks = splitter.split_documents(pages)
    print(f"Split into {len(chunks)} chunks")
    return chunks


# --- Step 3: Create vector store ---
def create_vectorstore(chunks, persist_directory="./chroma_db"):
    """Embed chunks and store in ChromaDB."""
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_directory
    )
    print(f"Stored {len(chunks)} chunks in ChromaDB at {persist_directory}")
    return vectorstore


# --- Step 4: Load existing vector store ---
def load_vectorstore(persist_directory="./chroma_db"):
    """Load an existing ChromaDB vector store."""
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = Chroma(
        persist_directory=persist_directory,
        embedding_function=embeddings
    )
    return vectorstore


# --- Run the full pipeline ---
def ingest_pdfs(pdf_folder: str = "./docs"):
    """Ingest all PDFs from a folder into ChromaDB."""
    all_chunks = []

    for filename in os.listdir(pdf_folder):
        if filename.endswith(".pdf"):
            file_path = os.path.join(pdf_folder, filename)
            pages = load_pdf(file_path)
            chunks = split_documents(pages)
            all_chunks.extend(chunks)

    if not all_chunks:
        print("No PDF files found in the docs folder.")
        return None

    vectorstore = create_vectorstore(all_chunks)
    return vectorstore


if __name__ == "__main__":
    print("Starting PDF ingestion pipeline...")
    vs = ingest_pdfs()
    if vs:
        # Quick test: search for something
        results = vs.similarity_search("What is land tax in Victoria?", k=3)
        print("\n--- Test Query: 'What is land tax in Victoria?' ---")
        for i, doc in enumerate(results):
            print(f"\nResult {i+1} (from {doc.metadata.get('source', 'unknown')}):")
            print(doc.page_content[:300])
            print("...")
