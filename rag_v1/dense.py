import json
from functools import cached_property

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from .corpus import DATA, ROOT, atomic_write, read_jsonl, sha256, write_jsonl
from .query import embedding_query
from .source_scope import heading_pattern, named_anchors, named_documents, page_anchors

MODEL_ID = "intfloat/multilingual-e5-small"
MODEL_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
MODEL_DIR = ROOT / "models" / "multilingual-e5-small"
CHUNK_TOKENS = 110
OVERLAP_TOKENS = 25


class Embedder:
    def __init__(self, model_dir=MODEL_DIR):
        self.model_dir = model_dir
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))

    @cached_property
    def session(self):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        return ort.InferenceSession(
            str(self.model_dir / "model.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )

    def encode(self, texts, prefix):
        encodings = self.tokenizer.encode_batch([f"{prefix}: {text}" for text in texts])
        length = max(min(len(row.ids), 512) for row in encodings)
        ids = np.full((len(texts), length), self.tokenizer.token_to_id("<pad>"), dtype=np.int64)
        mask = np.zeros_like(ids)
        for i, row in enumerate(encodings):
            kept = row.ids[:length]
            ids[i, :len(kept)] = kept
            mask[i, :len(kept)] = 1

        inputs = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
        feed = {spec.name: inputs[spec.name] for spec in self.session.get_inputs()}
        states = self.session.run(None, feed)[0]
        weights = mask[:, :, None].astype(np.float32)
        pooled = (states * weights).sum(axis=1) / weights.sum(axis=1)
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        if not np.all(np.isfinite(norms) & (norms > 0)):
            raise ValueError("Модель вернула некорректный эмбеддинг")
        return (pooled / norms).astype(np.float32)

    def offsets(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).offsets


def make_chunks(pages, embedder):
    for page in pages:
        text = " ".join(page["text"].split())
        offsets = embedder.offsets(text)
        for begin in range(0, len(offsets), CHUNK_TOKENS - OVERLAP_TOKENS):
            end = min(begin + CHUNK_TOKENS, len(offsets))
            yield {
                "chunk_id": f"{page['doc_id']}:{page['pdf_page']}:{begin}",
                "doc_id": page["doc_id"],
                "pdf_page": page["pdf_page"],
                "pdf_url": page["pdf_url"],
                "local_pdf": page["local_pdf"],
                "text": text[offsets[begin][0]:offsets[end - 1][1]].strip(),
            }
            if end == len(offsets):
                break


def build(data=DATA):
    embedder = Embedder()
    pages_path = data / "pages.jsonl"
    pages_hash = sha256(pages_path)
    documents_path = ROOT / "documents.json"
    documents_hash = sha256(documents_path)
    documents = json.loads(documents_path.read_text(encoding="utf-8"))
    chunks = [chunk for chunk in make_chunks(read_jsonl(pages_path), embedder) if chunk["text"]]
    if not chunks:
        raise ValueError("В корпусе нет извлечённого текста")
    vectors = []
    for start in range(0, len(chunks), 16):
        batch = [
            f"{documents[chunk['doc_id']]['embedding_title']}\n{chunk['text']}"
            for chunk in chunks[start:start + 16]
        ]
        vectors.append(embedder.encode(batch, "passage"))
    if sha256(pages_path) != pages_hash or sha256(documents_path) != documents_hash:
        raise RuntimeError("Корпус изменился во время индексации. Повторите build.")
    chunks_path = data / "chunks.jsonl"
    write_jsonl(chunks_path, chunks)
    metadata = {
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "chunk_tokens": CHUNK_TOKENS,
        "overlap_tokens": OVERLAP_TOKENS,
        "chunks_sha256": sha256(chunks_path),
        "pages_sha256": pages_hash,
        "documents_sha256": documents_hash,
    }
    matrix = np.concatenate(vectors)
    atomic_write(
        data / "dense_index.npz",
        lambda stream: np.savez_compressed(stream, vectors=matrix, metadata=json.dumps(metadata)),
        mode="wb",
    )
    return matrix.shape


class DenseIndex:
    def __init__(self, data=DATA):
        self.embedder = Embedder()
        chunks_path = data / "chunks.jsonl"
        with np.load(data / "dense_index.npz", allow_pickle=False) as index:
            self.vectors = index["vectors"]
            metadata = json.loads(index["metadata"].item())
        if (
            metadata["model_id"] != MODEL_ID
            or metadata["model_revision"] != MODEL_REVISION
            or metadata["chunk_tokens"] != CHUNK_TOKENS
            or metadata["overlap_tokens"] != OVERLAP_TOKENS
            or metadata.get("documents_sha256") != sha256(ROOT / "documents.json")
            or metadata["chunks_sha256"] != sha256(chunks_path)
            or metadata["pages_sha256"] != sha256(data / "pages.jsonl")
        ):
            raise ValueError("Индекс устарел относительно модели или корпуса. Запустите build.")
        self.chunks = read_jsonl(chunks_path)
        if len(self.chunks) != len(self.vectors):
            raise ValueError("Число фрагментов и векторов различается. Запустите build.")
        self.document_ids = np.array([chunk["doc_id"] for chunk in self.chunks])
        self.page_keys = [(chunk["doc_id"], chunk["pdf_page"]) for chunk in self.chunks]
        self.anchor_pages = {}
        for page in read_jsonl(data / "pages.jsonl"):
            for anchor in page_anchors(page["text"]):
                self.anchor_pages.setdefault(anchor, set()).add((page["doc_id"], page["pdf_page"]))

    def search(self, question, top_k=5, *, unique_pages=True, use_metadata=True, translate_query=True):
        question = question.strip()
        if not question or top_k < 1:
            raise ValueError("Нужны непустой вопрос и положительный top_k")
        query_text = embedding_query(question) if translate_query else question
        query = self.embedder.encode([query_text], "query")[0]
        scores = np.einsum("ij,j->i", self.vectors, query)
        candidate_rows = np.arange(len(self.chunks))
        anchors = set()
        if use_metadata:
            scope = named_documents(question)
            if scope:
                scoped_rows = candidate_rows[np.isin(self.document_ids, list(scope))]
                if scoped_rows.size:
                    candidate_rows = scoped_rows
            anchors = named_anchors(question)
        seen, hits = set(), []
        order = np.argsort(-scores[candidate_rows], kind="stable")
        ranked_rows = candidate_rows[order]
        preferred = {page for anchor in anchors for page in self.anchor_pages.get(anchor, ())}
        if preferred:
            pattern = heading_pattern(anchors)
            on_page = np.array([self.page_keys[row] in preferred for row in ranked_rows])
            matching_rows = ranked_rows[on_page]
            has_heading = np.array(
                [bool(pattern.search(self.chunks[row]["text"])) for row in matching_rows], dtype=bool
            )
            ranked_rows = np.concatenate(
                (matching_rows[has_heading], matching_rows[~has_heading], ranked_rows[~on_page])
            )
        for row in ranked_rows:
            chunk = self.chunks[row]
            page = self.page_keys[row]
            if unique_pages and page in seen:
                continue
            seen.add(page)
            hits.append({**chunk, "score": float(scores[row])})
            if len(hits) == top_k:
                break
        return hits
