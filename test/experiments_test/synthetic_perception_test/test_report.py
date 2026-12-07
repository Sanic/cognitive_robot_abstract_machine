"""
Check the annotations embedded in the real benchmark gallery.
"""

from __future__ import annotations

# %% Imports
import json
from pathlib import Path

from experiments.synthetic_perception.report import DatasetReport

# %% Gallery content


def test_real_review_embeds_ground_truth_and_predictions(tmp_path: Path) -> None:
    """
    Keep the reference box and detector hypothesis independently selectable.
    """
    image = "images/000052_000001.png"
    box = {"category": 0, "left": 20, "top": 30, "right": 70, "bottom": 100}
    prediction = {**box, "confidence": 0.8}
    review = tmp_path / "review.json"
    review.write_text(
        json.dumps(
            {
                "classes": ["cracker box"],
                "resolution": 640,
                "height": 480,
                "records": [
                    {
                        "image": image,
                        "split": "test",
                        "boxes": [box],
                        "predictions": [prediction],
                    }
                ],
            }
        )
    )

    page = DatasetReport(dataset=tmp_path).write_real_review(
        review=review, scores={"images": 1, "map50_95": 0.6}, model="YOLO"
    )
    data = page.read_text().split('id="data" type="application/json">', 1)[1]
    payload = json.loads(data.split("</script>", 1)[0])

    assert payload["manifest"]["records"][0]["boxes"] == [box]
    assert payload["predictions"] == {image: [prediction]}
