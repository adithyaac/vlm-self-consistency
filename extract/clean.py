"""Clean generated reports before assertion extraction, and write the CheXbert input.

Removes markdown, bullets, section labels, preambles ("Here is the report:") and
AI disclaimers, and ends each line with a full stop so bullet points become
sentences. Writes, in the same row order:
    outputs/{model}/openi/reports_clean.csv       image_id, kind, report_clean
    outputs/{model}/openi/chexbert_input.csv      "Report Impression" (for CheXbert)

  python extract/clean.py --model medgemma-4b
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SECTION = r"(findings|impression|impressions|conclusion|conclusions|summary|report|chest x-?ray report)"
_PREAMBLE = re.compile(r"^(here is|here's|here are|okay|ok|sure|certainly|below is|the following)\b.*:$", re.I)
_SECTION_ONLY = re.compile(rf"^{SECTION}\s*:?$", re.I)
_SECTION_LABEL = re.compile(rf"^{SECTION}\s*:\s*", re.I)
_DISCLAIMER = re.compile(r"^(disclaimer|note|please note|important)\b", re.I)
_BULLET = re.compile(r"^([-*•]|\d+[.)])\s+")


def clean_report(text: str) -> str:
    lines = []
    for raw in str(text).splitlines():
        line = re.sub(r"^#+\s*", "", raw.strip())          # markdown headings
        line = _BULLET.sub("", line)
        line = line.replace("**", "").replace("__", "").replace("`", "").strip()
        if not line or _PREAMBLE.match(line) or _SECTION_ONLY.match(line) or _DISCLAIMER.match(line):
            continue
        line = _SECTION_LABEL.sub("", line).strip()
        if not line:
            continue
        if not re.search(r"[.!?]$", line):
            line += "."
        lines.append(line)
    return re.sub(r"\s+", " ", " ".join(lines)).strip()


def main() -> None:
    from lanes.common import output_dir, read_jsonl

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="medgemma-4b")
    args = ap.parse_args()

    out = output_dir(args.model)
    rows = read_jsonl(out / "reports.jsonl")
    df = pd.DataFrame({"image_id": [r["image_id"] for r in rows],
                       "kind": [r["kind"] for r in rows],
                       "report_clean": [clean_report(r["report_raw"]) for r in rows]})
    empty = int((df["report_clean"] == "").sum())
    df.to_csv(out / "reports_clean.csv", index=False)
    pd.DataFrame({"Report Impression": df["report_clean"]}).to_csv(out / "chexbert_input.csv", index=False)
    print(f"Cleaned {len(df)} reports ({empty} empty after cleaning)")
    print(f"Wrote {out / 'reports_clean.csv'}")
    print(f"Wrote {out / 'chexbert_input.csv'}  <- run CheXbert on this next")


if __name__ == "__main__":
    main()
