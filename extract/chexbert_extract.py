"""Turn CheXbert's output on the generated reports into report statuses.

Run CheXbert on outputs/{model}/openi/chexbert_input.csv first (see
data/prepare_openi.py for the command). Writes, in long format:
    outputs/{model}/openi/report_statuses.csv   image_id, kind, finding, report_status

  python extract/chexbert_extract.py --model medgemma-4b --labels outputs/medgemma-4b/openi/chexbert/labeled_reports.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.statuses import chexbert_status  # noqa: E402
from lanes.common import findings_config, output_dir  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="medgemma-4b")
    ap.add_argument("--labels", type=Path, required=True, help="CheXbert labeled_reports.csv")
    args = ap.parse_args()

    out = output_dir(args.model)
    reports = pd.read_csv(out / "reports_clean.csv", keep_default_na=False)
    labels = pd.read_csv(args.labels)
    if len(labels) != len(reports):
        sys.exit(f"CheXbert output has {len(labels)} rows but reports_clean.csv has {len(reports)}.")
    if "Report Impression" in labels.columns:
        n_diff = int((labels["Report Impression"].fillna("").astype(str).str.strip()
                      != reports["report_clean"].astype(str).str.strip()).sum())
        if n_diff:
            print(f"WARNING: {n_diff} rows differ in text from reports_clean.csv; check the row order.")

    rows = []
    for key, f in findings_config()["findings"].items():
        if f["label"] not in labels.columns:
            sys.exit(f"CheXbert output has no column '{f['label']}'")
        for image_id, kind, code in zip(reports["image_id"], reports["kind"], labels[f["label"]]):
            rows.append({"image_id": image_id, "kind": kind, "finding": key,
                         "report_status": chexbert_status(code)})
    df = pd.DataFrame(rows)
    df.to_csv(out / "report_statuses.csv", index=False)
    print(df[df["kind"] == "real"]["report_status"].value_counts().to_string())
    print(f"\nWrote {out / 'report_statuses.csv'}")


if __name__ == "__main__":
    main()
