import argparse
import os
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

from src.common.llm_basic_call import call_llm
from src.rag_eval.rag_demo import (
    Chunk,
    build_chunks,
    build_rag_prompt,
    load_documents,
    print_retrieved_contexts,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DB_DIR = PROJECT_ROOT / "outputs" / "rag" / "chroma_boardgames_db"
COLLECTION_NAME = "boardgames_bge"
DEFAULT_LOCAL_MODEL_PATH = PROJECT_ROOT / "models" / "bge-large-zh-v1.5"
REMOTE_EMBEDDING_MODEL_NAME = "BAAI/bge-small-zh-v1.5"
_embedding_model: SentenceTransformer | None = None


def get_embedding_model_name() -> str:
    env_model_path = os.getenv("EMBEDDING_MODEL_PATH")
    if env_model_path:
        return env_model_path
    if DEFAULT_LOCAL_MODEL_PATH.exists():
        return str(DEFAULT_LOCAL_MODEL_PATH)
    return REMOTE_EMBEDDING_MODEL_NAME


def get_embedding_model() -> SentenceTransformer:
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = SentenceTransformer(get_embedding_model_name())
    return _embedding_model


def embed_texts(texts: list[str]) -> list[list[float]]:
    model = get_embedding_model()
    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return embeddings.tolist()


def build_corpus() -> list[Chunk]:
    documents = load_documents()
    chunks = build_chunks(documents)
    return chunks


def get_chroma_client():
    DB_DIR.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(DB_DIR))


def recreate_collection(client):
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def get_or_build_collection(rebuild: bool = False):
    chunks = build_corpus()
    client = get_chroma_client()

    if rebuild:
        collection = recreate_collection(client)
    else:
        collection = client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        if collection.count() != len(chunks):
            collection = recreate_collection(client)

    if collection.count() == 0:
        collection.add(
            ids=[chunk.chunk_id for chunk in chunks],
            documents=[chunk.text for chunk in chunks],
            metadatas=[
                {
                    "source": chunk.source,
                    "title": chunk.metadata.get("title", ""),
                }
                for chunk in chunks
            ],
            embeddings=embed_texts([chunk.text for chunk in chunks]),
        )

    return collection


def retrieve_from_chroma(
    question: str,
    top_k: int,
    rebuild: bool = False,
) -> list[tuple[Chunk, float]]:
    collection = get_or_build_collection(rebuild=rebuild)
    query_embedding = embed_texts([question])[0]

    result = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    contexts = []
    ids = result.get("ids", [[]])[0]
    documents = result.get("documents", [[]])[0]
    metadatas = result.get("metadatas", [[]])[0]
    distances = result.get("distances", [[]])[0]

    for chunk_id, document, metadata, distance in zip(ids, documents, metadatas, distances):
        similarity = 1 - float(distance)
        contexts.append(
            (
                Chunk(
                    chunk_id=chunk_id,
                    source=metadata.get("source", ""),
                    text=document,
                    metadata={"title": metadata.get("title", "")},
                ),
                similarity,
            )
        )

    return contexts


def answer_question(
    question: str,
    top_k: int = 3,
    rebuild: bool = False,
    show_prompt: bool = False,
) -> str:
    contexts = retrieve_from_chroma(question, top_k=top_k, rebuild=rebuild)
    prompt = build_rag_prompt(question, contexts)

    print_retrieved_contexts(contexts)
    print(f"\nChroma DB: {DB_DIR}")
    print(f"Embedding model: {get_embedding_model_name()}")

    if show_prompt:
        print("\n" + "=" * 80)
        print("RAG Prompt")
        print("=" * 80)
        print(prompt)

    return call_llm(prompt)


def main() -> None:
    parser = argparse.ArgumentParser(description="Board game RAG demo with Chroma")
    parser.add_argument("question", nargs="?", default=None, help="Question to ask")
    parser.add_argument("--top-k", type=int, default=3, help="Number of chunks to retrieve")
    parser.add_argument("--rebuild", action="store_true", help="Rebuild the Chroma collection")
    parser.add_argument("--show-prompt", action="store_true", help="Print the final RAG prompt")
    args = parser.parse_args()

    question = args.question or input("请输入桌游问题: ").strip()
    if not question:
        raise SystemExit("问题不能为空")

    answer = answer_question(
        question=question,
        top_k=args.top_k,
        rebuild=args.rebuild,
        show_prompt=args.show_prompt,
    )

    print("\n" + "=" * 80)
    print("Answer")
    print("=" * 80)
    print(answer)


if __name__ == "__main__":
    main()
