import json

from scripts.eval_retrieval import answer_evaluation


def test_report_preserves_evaluation_caveats_and_actual_results(tmp_path):
    answers = tmp_path / "answers.jsonl"
    answers.write_text("\n".join(json.dumps(row) for row in [
        {"matches_expected": True}, {"matches_expected": False}, {"error": "failed"}
    ]))
    report = "\n".join(answer_evaluation(answers))
    assert "1 of 3" in report
    assert "not an independent holdout" in report
    assert "not real authentication" in report
