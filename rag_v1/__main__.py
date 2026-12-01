import argparse
import json
import sys
from pathlib import Path
from statistics import mean

from .answer import answer, get_index, page_reference
from .corpus import DATA, extract, read_jsonl
from .dense import build


def evaluate(path):
    rows = read_jsonl(path)
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    document_sizes = {doc["doc_id"]: doc["pdf_pages"] for doc in manifest["documents"]}
    results = []
    for row in rows:
        gold = {(p["doc_id"], p["pdf_page"]) for p in row["gold_pages"]}
        if not gold or any(not 1 <= page <= (document_sizes.get(doc) or 0) for doc, page in gold):
            raise ValueError(f"{row['id']}: проверьте gold_pages и полноту корпуса")
        hits = get_index().search(row["question"], top_k=5)
        keys = [(hit["doc_id"], hit["pdf_page"]) for hit in hits]
        ranks = [rank for rank, key in enumerate(keys, start=1) if key in gold]
        results.append({
            "id": row["id"],
            "ranked_pages": [page_reference(hit) for hit in hits],
            "recall_at_3": sum(rank <= 3 for rank in ranks) / len(gold),
            "recall_at_5": len(ranks) / len(gold),
            "mrr_at_5": 1 / ranks[0] if ranks else 0.0,
        })
    if not results:
        raise ValueError("Пустой набор вопросов")
    return {
        "questions": len(results),
        **{
            metric: mean(result[metric] for result in results)
            for metric in ("recall_at_3", "recall_at_5", "mrr_at_5")
        },
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description="Корпус закупок ООН и локальный Dense RAG V1")
    commands = parser.add_subparsers(dest="command", required=True)
    extract_command = commands.add_parser("extract")
    extract_command.add_argument("--allow-partial", action="store_true")
    commands.add_parser("build")
    search_command = commands.add_parser("search")
    search_command.add_argument("question")
    search_command.add_argument("--top-k", type=int, default=5)
    answer_command = commands.add_parser("answer")
    answer_command.add_argument("question")
    answer_command.add_argument("--context-pages", type=int, default=5)
    eval_command = commands.add_parser("evaluate")
    eval_command.add_argument("dataset", type=Path)
    args = parser.parse_args()

    try:
        if args.command == "extract":
            result = extract(allow_partial=args.allow_partial)
        elif args.command == "build":
            count, dimensions = build()
            result = {"chunks": count, "dimensions": dimensions}
        elif args.command == "search":
            result = get_index().search(args.question, top_k=args.top_k)
        elif args.command == "answer":
            result = answer(args.question, context_pages=args.context_pages)
        else:
            result = evaluate(args.dataset)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")
    json.dump(result, sys.stdout, ensure_ascii=False, indent=2)
    print()


if __name__ == "__main__":
    main()
