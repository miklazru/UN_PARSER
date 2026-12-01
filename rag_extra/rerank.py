"""V4: переранжирование кандидатов hybrid-поиска мультиязычным cross-encoder (ONNX int8)."""

from functools import lru_cache

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from rag_v1.corpus import ROOT
from .retrieval import hybrid_candidates, unique_pages

MODEL_DIR = ROOT / "models" / "jina-reranker-v2-base-multilingual"
MAX_TOKENS = 512
BATCH = 8


class Reranker:
    def __init__(self, model_dir=MODEL_DIR):
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        self.session = ort.InferenceSession(
            str(model_dir / "model.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )

    def scores(self, query, texts):
        pad = self.tokenizer.token_to_id("<pad>")
        pad = 0 if pad is None else pad
        result = []
        for start in range(0, len(texts), BATCH):
            batch = texts[start:start + BATCH]
            encodings = self.tokenizer.encode_batch([(query, text) for text in batch])
            length = max(min(len(row.ids), MAX_TOKENS) for row in encodings)
            ids = np.full((len(batch), length), pad, dtype=np.int64)
            mask = np.zeros_like(ids)
            for i, row in enumerate(encodings):
                kept = row.ids[:length]
                ids[i, :len(kept)] = kept
                mask[i, :len(kept)] = 1
            inputs = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
            feed = {spec.name: inputs[spec.name] for spec in self.session.get_inputs()}
            logits = np.asarray(self.session.run(None, feed)[0]).reshape(len(batch), -1)
            result.extend(float(row[0]) for row in logits)
        return result


@lru_cache(maxsize=1)
def get_reranker():
    return Reranker()


def reranked_search(question, top_k=5, candidates=50):
    hits = hybrid_candidates(question, count=candidates)
    if not hits:
        return []
    scores = get_reranker().scores(question, [hit["text"] for hit in hits])
    ranked = [hit for _, hit in sorted(zip(scores, hits), key=lambda pair: pair[0], reverse=True)]
    for hit, score in zip(ranked, sorted(scores, reverse=True)):
        hit["score"] = score
    return unique_pages(ranked, top_k)