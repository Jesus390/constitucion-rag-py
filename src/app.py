import os
from pathlib import Path
from typing import List

from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM

# =========================
# CONFIGURACIÓN GENERAL
# =========================

DATA_RAW = Path("data/raw/constitucion_paraguay_1992.pdf")
VECTORSTORE_DIR = Path("data/vectorstore")

MODEL_NAME = "mistral-legal"

RECHAZO_CANONICO = (
    "La Constitución Nacional no contiene información suficiente "
    "en el contexto proporcionado."
)

# =========================
# INGESTA Y VECTORSTORE
# =========================

def cargar_documentos() -> List[str]:
    loader = PyPDFLoader(str(DATA_RAW))
    docs = loader.load()
    return docs


def construir_vectorstore(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
        separators=["\n\n", "\n", ".", " "],
    )

    chunks = splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

    vectorstore = FAISS.from_documents(chunks, embeddings)
    VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(VECTORSTORE_DIR))

    return vectorstore


def cargar_vectorstore():
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )
    return FAISS.load_local(
        str(VECTORSTORE_DIR),
        embeddings,
        allow_dangerous_deserialization=True,
    )

# =========================
# NORMALIZACIÓN DE RESPUESTAS
# =========================

def normalizar_respuesta(respuesta: str) -> str:
    texto = respuesta.lower()

    patrones_rechazo = [
        "no se encuentra en el contexto",
        "no está en el contexto",
        "no contiene información suficiente",
        "no se refiere al contexto proporcionado",
        "no hay información suficiente",
    ]

    if any(p in texto for p in patrones_rechazo):
        return RECHAZO_CANONICO

    return respuesta.strip()

# =========================
# RAG + MODELO
# =========================

def responder_pregunta(pregunta: str, vectorstore: FAISS) -> str:
    docs = vectorstore.similarity_search(pregunta, k=3)

    if not docs:
        return RECHAZO_CANONICO

    contexto = "\n\n".join(doc.page_content for doc in docs).strip()

    if not contexto:
        return RECHAZO_CANONICO

    llm = OllamaLLM(model=MODEL_NAME)

    prompt = f"""
{contexto}

PREGUNTA:
{pregunta}
"""

    respuesta = llm.invoke(prompt)

    return normalizar_respuesta(respuesta)

# =========================
# MAIN
# =========================

def main():
    if not VECTORSTORE_DIR.exists():
        print("🔧 Construyendo vectorstore por primera vez...")
        docs = cargar_documentos()
        vectorstore = construir_vectorstore(docs)
    else:
        vectorstore = cargar_vectorstore()

    print("📚 Asistente Jurídico – Constitución Nacional del Paraguay")
    print("Escribí 'salir' para terminar.\n")

    while True:
        pregunta = input(">>> ")

        if pregunta.lower() in {"salir", "exit", "quit"}:
            break

        respuesta = responder_pregunta(pregunta, vectorstore)
        print(respuesta)
        print()

if __name__ == "__main__":
    main()
