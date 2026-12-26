import os
import pdfplumber
import chromadb
from dotenv import load_dotenv
from google import genai

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

DATA_DIR = "../data"
CHROMA_DIR = "../chroma_db"
COLLECTION_NAME = "finbase_docs"

def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end].strip())
        start += chunk_size - overlap
    return [c for c in chunks if len(c) > 30]

def get_embedding(text: str) -> list[float]:
    res = client.models.embed_content(
        model="gemini-embedding-001",
        contents=text,
    )
    return res.embeddings[0].values

def ingest_pdfs():
    chroma = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = chroma.get_or_create_collection(name=COLLECTION_NAME)

    existing_ids = set(collection.get()["ids"])
    pdf_files = [f for f in os.listdir(DATA_DIR) if f.endswith(".pdf")]

    if not pdf_files:
        print(f"No PDFs found in {DATA_DIR}. Add your 6 PDFs and re-run.")
        return

    added_count = 0
    for filename in pdf_files:
        path = os.path.join(DATA_DIR, filename)
        with pdfplumber.open(path) as pdf:
            for page_num, page in enumerate(pdf.pages, start=1):
                text = page.extract_text() or ""
                tables = page.extract_tables() or []
                for table in tables:
                    table_str = "\n".join(
                        [" | ".join(str(cell or "").strip() for cell in row) for row in table]
                    )
                    text += f"\n[TABLE]\n{table_str}\n[/TABLE]\n"

                for idx, chunk in enumerate(chunk_text(text)):
                    chunk_id = f"{filename}_p{page_num}_c{idx}"
                    if chunk_id in existing_ids:
                        continue

                    embedding = get_embedding(chunk)
                    collection.add(
                        ids=[chunk_id],
                        embeddings=[embedding],
                        documents=[chunk],
                        metadatas=[{"source": filename, "page": page_num}],
                    )
                    added_count += 1

    print(f"Ingestion complete. Added {added_count} new chunks.")

if __name__ == "__main__":
    ingest_pdfs()