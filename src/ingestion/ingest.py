from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings

DATA_RAW = Path("data/raw")
VECTORSTORE_PATH = Path("data/vectorstore")

def load_documents():
    docs = []
    for pdf in DATA_RAW.glob("*.pdf"):
        loader = PyPDFLoader(str(pdf))
        docs.extend(loader.load())
    return docs

def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )
    return splitter.split_documents(documents)

def build_vectorstore(chunks):
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )
    vectorstore = FAISS.from_documents(chunks, embeddings)
    VECTORSTORE_PATH.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(VECTORSTORE_PATH))

def main():
    print("📄 Cargando documentos...")
    docs = load_documents()

    print(f"📄 Páginas cargadas: {len(docs)}")
    chunks = split_documents(docs)

    print(f"🧩 Chunks generados: {len(chunks)}")
    build_vectorstore(chunks)

    print("✅ Vectorstore creado correctamente (LOCAL)")

if __name__ == "__main__":
    main()
