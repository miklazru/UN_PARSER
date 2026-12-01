import argparse
import json
import sys
from pathlib import Path
from statistics import mean

from rag_v1.answer import page_reference
from rag_v1.corpus import DATA, read_jsonl
from . import answer
from .decompose import decomposed_search
from .rerank import reranked_search
from .retrieval import hybrid_search, parent_child_search

SEARCH = {
    "v2": hybrid_search,
    "v3": parent_child_search,
    "v4": reranked_search,
    "v5": decomposed_search,
}


def evaluate(system, path, top_k=5):
    rows = read_jsonl(path)
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    sizes = {doc["doc_id"]: doc["pdf_pages"] for doc in manifest["documents"]}
    results = []
    for row in rows:
        gold = {(p["doc_id"], p["pdf_page"]) for p in row["gold_pages"]}
        if not gold or any(not 1 <= page <= (sizes.get(doc) or 0) for doc, page in gold):
            raise ValueError(f"{row['id']}: проверьте gold_pages и полноту корпуса")
        hits = SEARCH[system](row["question"], top_k=top_k)
        keys = [(hit["doc_id"], hit["pdf_page"]) for hit in hits]
        ranks = [rank for rank, key in enumerate(keys, start=1) if key in gold]
        results.append({
            "id": row["id"],
            "ranked_pages": [page_reference(hit) for hit in hits],
            f"recall_at_{top_k}": len(ranks) / len(gold),
            "mrr_at_5": 1 / ranks[0] if ranks else 0.0,
        })
    if not results:
        raise ValueError("Пустой набор вопросов")
    return {
        "system": system,
        "dataset": str(path),
        "top_k": top_k,
        "questions": len(results),
        f"recall_at_{top_k}": mean(r[f"recall_at_{top_k}"] for r in results),
        "mrr_at_5": mean(r["mrr_at_5"] for r in results),
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description="RAG V2–V5 на общем корпусе")
    commands = parser.add_subparsers(dest="command", required=True)
    search_command = commands.add_parser("search")
    search_command.add_argument("question")
    search_command.add_argument("--system", default="v2", choices=sorted(SEARCH))
    search_command.add_argument("--top-k", type=int, default=5)
    answer_command = commands.add_parser("answer")
    answer_command.add_argument("question")
    answer_command.add_argument("--system", default="v2", choices=sorted(SEARCH))
    answer_command.add_argument("--context-pages", type=int, default=5)
    eval_command = commands.add_parser("evaluate")
    eval_command.add_argument("dataset", type=Path)
    eval_command.add_argument("--system", default="v2", choices=sorted(SEARCH))
    eval_command.add_argument("--top-k", type=int, default=5)
    dev_command = commands.add_parser("dev")
    dev_command.add_argument("dataset", type=Path)
    dev_command.add_argument("--systems", default="v2,v3")
    dev_command.add_argument("--top-k", default="3,5")
    args = parser.parse_args()

    try:
        if args.command == "search":
            result = SEARCH[args.system](args.question, top_k=args.top_k)
        elif args.command == "answer":
            result = answer(args.question, args.system, context_pages=args.context_pages)
        elif args.command == "evaluate":
            result = evaluate(args.system, args.dataset, top_k=args.top_k)
        else:
            result = [
                evaluate(system, args.dataset, top_k=top_k)
                for system in args.systems.split(",")
                for top_k in (int(k) for k in args.top_k.split(","))
            ]
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")
    json.dump(result, sys.stdout, ensure_ascii=False, indent=2)
    print()


if __name__ == "__main__":
    main()