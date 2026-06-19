import argparse
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from src.common.llm_basic_call import call_llm


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DOC_DIR = PROJECT_ROOT / "data" / "rag" / "boardgames"
DEFAULT_CHUNK_SIZE = 600
DEFAULT_CHUNK_OVERLAP = 120


@dataclass
class Document:
    source: str
    text: str


@dataclass
class Chunk:
    chunk_id: str
    source: str
    text: str
    metadata: dict = field(default_factory=dict)
    vector: dict[str, float] = field(default_factory=dict)


class SimpleVectorStore:
    """
    A tiny in-memory vector store for learning RAG.

    It uses TF-IDF vectors and cosine similarity so the demo can run without
    installing FAISS, Chroma, or an embedding model.
    """

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.idf = build_idf([chunk.text for chunk in chunks])
        for chunk in self.chunks:
            chunk.vector = embed_text(chunk.text, self.idf)

    def search(self, query: str, top_k: int = 3) -> list[tuple[Chunk, float]]:
        query_vector = embed_text(query, self.idf)
        scored = []
        for chunk in self.chunks:
            score = cosine_similarity(query_vector, chunk.vector)
            scored.append((chunk, score))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]


def load_documents(doc_dir: Path = DOC_DIR) -> list[Document]:
    documents = []
    for path in sorted(doc_dir.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        documents.append(Document(source=path.name, text=text))
    return documents


def split_markdown_sections(text: str) -> list[str]:
    sections = []
    current = []

    for line in text.splitlines():
        if line.startswith("## ") and current:
            sections.append("\n".join(current).strip())
            current = [line]
        else:
            current.append(line)

    if current:
        sections.append("\n".join(current).strip())

    return [section for section in sections if section]


def split_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """
    Split markdown by sections first, then fall back to character windows.
    Section-aware splitting keeps board game facts more coherent.
    """
    chunks = []
    for section in split_markdown_sections(text):
        if len(section) <= chunk_size:
            chunks.append(section)
            continue

        start = 0
        while start < len(section):
            end = start + chunk_size
            chunks.append(section[start:end].strip())
            if end >= len(section):
                break
            start = max(0, end - chunk_overlap)

    return [chunk for chunk in chunks if chunk]


def build_chunks(
    documents: list[Document],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Chunk]:
    chunks = []
    for doc in documents:
        title = extract_title(doc.text)
        for index, text in enumerate(split_text(doc.text, chunk_size, chunk_overlap)):
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.source}#{index}",
                    source=doc.source,
                    text=text,
                    metadata={"title": title},
                )
            )
    return chunks


def extract_title(text: str) -> str:
    for line in text.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return "unknown"


def tokenize(text: str) -> list[str]:
    """
    Tokenize mixed Chinese/English text.

    For Chinese, character bigrams work surprisingly well for a tiny demo.
    For English and numbers, keep normal word tokens.
    """
    lowered = text.lower()
    english_words = re.findall(r"[a-z0-9][a-z0-9+-]*", lowered)
    chinese_chars = re.findall(r"[\u4e00-\u9fff]", lowered)
    chinese_bigrams = [
        "".join(chinese_chars[index : index + 2])
        for index in range(len(chinese_chars) - 1)
    ]
    return english_words + chinese_chars + chinese_bigrams


def build_idf(texts: list[str]) -> dict[str, float]:
    document_count = len(texts)
    doc_frequency: Counter[str] = Counter()

    for text in texts:
        doc_frequency.update(set(tokenize(text)))

    return {
        token: math.log((1 + document_count) / (1 + freq)) + 1
        for token, freq in doc_frequency.items()
    }


def embed_text(text: str, idf: dict[str, float]) -> dict[str, float]:
    tokens = tokenize(text)
    counts = Counter(tokens)
    total = sum(counts.values()) or 1

    vector = {}
    for token, count in counts.items():
        tf = count / total
        vector[token] = tf * idf.get(token, 1.0)
    return vector


def cosine_similarity(left: dict[str, float], right: dict[str, float]) -> float:
    if not left or not right:
        return 0.0

    common_tokens = set(left).intersection(right)
    dot = sum(left[token] * right[token] for token in common_tokens)
    left_norm = math.sqrt(sum(value * value for value in left.values()))
    right_norm = math.sqrt(sum(value * value for value in right.values()))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)


def build_vector_store(chunks: list[Chunk]) -> SimpleVectorStore:
    return SimpleVectorStore(chunks)


def retrieve(
    vector_store: SimpleVectorStore,
    question: str,
    top_k: int,
) -> list[tuple[Chunk, float]]:
    return vector_store.search(question, top_k=top_k)


def build_rag_prompt(question: str, contexts: list[tuple[Chunk, float]]) -> str:
    context_blocks = []
    for index, (chunk, score) in enumerate(contexts, 1):
        title = chunk.metadata.get("title", chunk.source)
        context_blocks.append(
            f"[{index}] 来源: {chunk.source} | 标题: {title} | 相似度: {score:.4f}\n"
            f"{chunk.text}"
        )

    context_text = "\n\n".join(context_blocks)
    return f"""你是一个桌游知识库助手。请只根据下面的资料回答用户问题。

要求:
- 如果资料中没有足够信息，请回答“资料中没有找到”。
- 不要编造资料中没有出现的事实。
- 回答要简洁。
- 回答最后给出引用来源，例如：[1]、[2]。

资料:
{context_text}

用户问题:
{question}

请给出答案:"""


def answer_question(question: str, top_k: int = 3, show_prompt: bool = False) -> str:
    documents = load_documents()
    chunks = build_chunks(documents)
    vector_store = build_vector_store(chunks)
    contexts = retrieve(vector_store, question, top_k=top_k)
    prompt = build_rag_prompt(question, contexts)

    print_retrieved_contexts(contexts)
    if show_prompt:
        print("\n" + "=" * 80)
        print("RAG Prompt")
        print("=" * 80)
        print(prompt)

    return call_llm(prompt)


def print_retrieved_contexts(contexts: list[tuple[Chunk, float]]) -> None:
    print("Retrieved contexts")
    print("=" * 80)
    for index, (chunk, score) in enumerate(contexts, 1):
        title = chunk.metadata.get("title", chunk.source)
        preview = chunk.text.replace("\n", " ")[:120]
        print(f"[{index}] score={score:.4f} source={chunk.source} title={title}")
        print(f"    {preview}...")


def main() -> None:
    parser = argparse.ArgumentParser(description="Minimal board game RAG demo")
    parser.add_argument("question", nargs="?", default=None, help="Question to ask")
    parser.add_argument("--top-k", type=int, default=3, help="Number of chunks to retrieve")
    parser.add_argument("--show-prompt", action="store_true", help="Print the final RAG prompt")
    args = parser.parse_args()

    question = args.question or input("请输入桌游问题: ").strip()
    if not question:
        raise SystemExit("问题不能为空")

    answer = answer_question(question, top_k=args.top_k, show_prompt=args.show_prompt)

    print("\n" + "=" * 80)
    print("Answer")
    print("=" * 80)
    print(answer)


if __name__ == "__main__":
    main()
