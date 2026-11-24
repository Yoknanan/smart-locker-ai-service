from evaluation.evaluate import summarize


def test_summary_counts_failures_and_false_allows():
    rows = [
        dict(ground_truth="REJECT", decision="REJECT", correct=True),
        dict(ground_truth="REJECT", decision="ERROR", correct=False),
        dict(ground_truth="UNCERTAIN", decision="ALLOW", correct=False),
    ]
    for row in rows:
        row.update(request_ms=5, preprocessing_ms=1, total_ms=4, gemini_ms=2, yolo_ms=1)
    summary = summarize(rows)
    assert summary["accuracy"] == 1 / 3
    assert summary["reject_precision"] == 1
    assert summary["reject_recall"] == 0.5
    assert summary["false_allows"] == 1
    assert summary["request_errors"] == 1
    assert summary["confusion_matrix"]["UNCERTAIN"]["ALLOW"] == 1
