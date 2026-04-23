import os
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter

def extract_text_from_pdf(pdf_path):
    reader = PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        text += page.extract_text()
    return text

def chunk_text(text, chunk_size=500, chunk_overlap=50):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        is_separator_regex=False,
    )
    chunks = text_splitter.split_text(text)
    return chunks

def process_documents(directory):
    all_chunks = {}
    for filename in os.listdir(directory):
        if filename.endswith(".pdf"):
            file_path = os.path.join(directory, filename)
            print(f"Processing {filename}...")
            text = extract_text_from_pdf(file_path)
            chunks = chunk_text(text)
            all_chunks[filename] = chunks
            print(f"Created {len(chunks)} chunks for {filename}")
    return all_chunks

if __name__ == "__main__":
    docs_dir = "document"
    chunks_data = process_documents(docs_dir)
    
    # Print first chunk of each document as a sample
    for doc_name, chunks in chunks_data.items():
        if chunks:
            print(f"\nSample chunk from {doc_name}:")
            print(chunks[0])
            print("-" * 50)
