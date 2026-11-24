import argparse
import csv
import json
import os
from pathlib import Path
from statistics import mean
from time import perf_counter

from dotenv import load_dotenv

from app.schemas import Decision
from examples.backend_client import request_inspection

DECISIONS = [decision.value for decision in Decision]


def summarize(rows):
    matrix = {actual: dict.fromkeys(DECISIONS, 0) for actual in DECISIONS}
    valid = [row for row in rows if row["decision"] in DECISIONS]
    for row in valid:
        matrix[row["ground_truth"]][row["decision"]] += 1
    correct = sum(row["correct"] for row in valid)
    reject_tp = matrix["REJECT"]["REJECT"]
    predicted_reject = sum(counts["REJECT"] for counts in matrix.values())
    actual_reject = sum(row["ground_truth"] == "REJECT" for row in rows)
    return {
        "samples": len(rows),
        "request_errors": len(rows) - len(valid),
        "accuracy": correct / len(rows) if rows else None,
        "reject_precision": reject_tp / predicted_reject if predicted_reject else None,
        "reject_recall": reject_tp / actual_reject if actual_reject else None,
        "false_allows": matrix["REJECT"]["ALLOW"] + matrix["UNCERTAIN"]["ALLOW"],
        "confusion_matrix": matrix,
        "mean_request_ms": mean(row["request_ms"] for row in rows) if rows else None,
        **{
            f"mean_{metric}": mean(row[metric] for row in valid) if valid else None
            for metric in ("preprocessing_ms", "yolo_ms", "gemini_ms", "total_ms")
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate v1 inspections on labelled images")
    parser.add_argument("labels", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:8001")
    args = parser.parse_args()
    load_dotenv()
    key = os.getenv("AI_SERVICE_API_KEY")
    if not key:
        parser.error("Set AI_SERVICE_API_KEY")
    with args.labels.open(newline="") as labels:
        reader = csv.DictReader(labels)
        required = {"image_id", "path", "category", "ground_truth"}
        if not required <= set(reader.fieldnames or []):
            parser.error(f"Labels must include {', '.join(sorted(required))}")
        examples = list(reader)
    if not examples or any(row["ground_truth"] not in DECISIONS for row in examples):
        parser.error("Provide at least one image and valid ground-truth decisions")

    rows = []
    for index, example in enumerate(examples, start=1):
        image = args.labels.parent / example["path"]
        started = perf_counter()
        result = request_inspection(args.url, key, image, f"eval-{index}")
        request_ms = (perf_counter() - started) * 1000
        prediction = result.decision.value if result else "ERROR"
        rows.append({
            **example,
            "decision": prediction,
            "correct": prediction == example["ground_truth"],
            "request_ms": request_ms,
            **(result.metrics.model_dump() if result else {}),
            "result_reason": result.reason if result else "Request failed or response invalid",
        })
    fields = list(dict.fromkeys(field for row in rows for field in row))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summarize(rows), indent=2))


if __name__ == "__main__":
    main()
