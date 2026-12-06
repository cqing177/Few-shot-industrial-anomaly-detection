"""Compare actual demo uploads with recorded predictions. No experiment writes."""
import csv
import io
import json
from pathlib import Path
import numpy as np
import app as demo


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    demo.setup()
    client = demo.app.test_client()
    assert client.get("/").status_code == 200
    assert client.post("/predict", data={"category": "invalid"}).status_code == 400
    for category in demo.CATEGORIES:
        for method in demo.METHODS:
            refs, threshold = demo.metadata(category, method)
            cal = rows(demo.folder(category, method) / "calibration.csv")
            assert len(cal) == 20 and (demo.DATA / refs[0]).is_file()
            assert abs(np.percentile([float(r["score"]) for r in cal], 95) - threshold) < 1e-9
    report = []
    for file in demo.PRESETS:
        category = file.split("/")[0]
        methods = list(demo.METHODS) if file == demo.PRESETS[1] else ["S", "part2", "part1"]
        if file == "candle/test/bad/051.JPG":
            methods.append("J")
        for method in methods:
            old = next(r for r in rows(demo.folder(category, method) / "predictions.csv") if r["file"] == file)
            raw = (demo.DATA / file).read_bytes()
            response = client.post("/predict", data=dict(category=category, method=method,
                                  image=(io.BytesIO(raw), "unlabelled.jpg")))
            assert response.status_code == 200, response.get_json().get("error")
            result = response.get_json()["results"][0]
            delta = result["score"] - float(old["score"])
            item = dict(file=file, method=method, score=result["score"], recorded=float(old["score"]),
                        difference=delta, decision=result["decision"], recorded_decision=old["decision"])
            print(item, flush=True)
            report.append(item)
    assert client.post("/predict", data=dict(category="capsules", preset=demo.PRESETS[0],
                                            method="compare")).status_code == 200
    assert all(abs(r["difference"]) <= 1e-6 and r["decision"] == r["recorded_decision"] for r in report)
    Path(__file__).with_name("validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("PASS", len(report), "uploads and 42 thresholds")


if __name__ == "__main__":
    main()
