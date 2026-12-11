"""Prepare OpenI (Indiana University chest X-rays) for the pilot.

Input: the Kaggle copy of the dataset ("Chest X-rays (Indiana University)"), which
adds the frontal/lateral label per image that the original NLM release lacks:
    <kaggle-dir>/indiana_reports.csv       uid, findings, impression, ...
    <kaggle-dir>/indiana_projections.csv   uid, filename, projection (Frontal/Lateral)
    <kaggle-dir>/images/images_normalized/ PNG images

Three steps, because the silver labels come from CheXbert, which runs in its own
environment:

  1. reports - one row per study with one frontal image and its report text,
     plus the CSV CheXbert expects (one column, "Report Impression").
       python data/prepare_openi.py reports --kaggle-dir path/to/indiana

  2. Run CheXbert (https://github.com/stanfordmlgroup/CheXbert) on that CSV:
       python src/label.py -d=data/openi/chexbert_input.csv -o=data/openi/chexbert -c=path/to/chexbert.pth

  3. sample - attach the silver labels and draw the stratified samples:
       python data/prepare_openi.py sample --labels data/openi/chexbert/labeled_reports.csv

Sampling is deterministic for a given seed. Each stratum (at least one positive
silver label / none) is shuffled once; the gate set takes the first rows and the
pilot the next ones. So --n 400 gives a superset of --n 200, and the gate set never
overlaps the pilot.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "data" / "openi"

SILVER_CODES = {1.0: "present", 0.0: "absent", -1.0: "uncertain"}  # blank = not_mentioned


def require_columns(df: pd.DataFrame, cols: list[str], name: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        sys.exit(f"{name} is missing columns {missing}; found {list(df.columns)}")


def clean_section(s: pd.Series) -> pd.Series:
    return s.fillna("").astype(str).map(lambda t: re.sub(r"\s+", " ", t).strip())


def build_text(findings: str, impression: str, sections: str) -> str:
    parts = {"findings": [findings], "impression": [impression],
             "both": [findings, impression]}[sections]
    return " ".join(p for p in parts if p)


# ---------------------------------------------------------------- step 1: reports

def cmd_reports(args) -> None:
    kdir: Path = args.kaggle_dir
    images_dir: Path = args.images_dir or kdir / "images" / "images_normalized"
    reports = pd.read_csv(kdir / "indiana_reports.csv")
    projections = pd.read_csv(kdir / "indiana_projections.csv")
    require_columns(reports, ["uid", "findings", "impression"], "indiana_reports.csv")
    require_columns(projections, ["uid", "filename", "projection"], "indiana_projections.csv")

    frontal = projections[projections["projection"].astype(str).str.strip().str.lower() == "frontal"].copy()
    frontal["image_path"] = frontal["filename"].map(lambda f: str((images_dir / f).resolve()))
    exists = frontal["image_path"].map(lambda p: Path(p).is_file())
    n_missing = int((~exists).sum())
    frontal = frontal[exists]
    # One frontal image per study: the first by filename, so the choice is deterministic.
    frontal = frontal.sort_values(["uid", "filename"]).drop_duplicates("uid", keep="first")

    df = reports.merge(frontal[["uid", "filename", "image_path"]], on="uid", how="inner")
    df["findings"] = clean_section(df["findings"])
    df["impression"] = clean_section(df["impression"])
    df["report_text"] = [build_text(f, i, args.sections) for f, i in zip(df["findings"], df["impression"])]
    n_empty = int((df["report_text"] == "").sum())
    df = df[df["report_text"] != ""].sort_values("uid").reset_index(drop=True)
    df.insert(0, "study_id", "openi-" + df["uid"].astype(str))

    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    cols = ["study_id", "uid", "filename", "image_path", "findings", "impression", "report_text"]
    df[cols].to_csv(out / "reports.csv", index=False)
    pd.DataFrame({"Report Impression": df["report_text"]}).to_csv(out / "chexbert_input.csv", index=False)

    print(f"Studies in indiana_reports.csv:      {reports['uid'].nunique()}")
    print(f"Frontal images listed:               {int((projections['projection'].astype(str).str.lower() == 'frontal').sum())}")
    print(f"Frontal images missing on disk:      {n_missing}")
    print(f"Studies dropped for empty report:    {n_empty}")
    print(f"Studies written (one frontal each):  {len(df)}")
    print(f"Report text used: {args.sections}")
    print(f"\nWrote {out / 'reports.csv'}")
    print(f"Wrote {out / 'chexbert_input.csv'}  <- run CheXbert on this next")


# ---------------------------------------------------------------- step 2: sample

def attach_silver(reports: pd.DataFrame, labels: pd.DataFrame, findings_cfg: dict) -> pd.DataFrame:
    if len(labels) != len(reports):
        sys.exit(f"CheXbert output has {len(labels)} rows but reports.csv has {len(reports)}; "
                 "run CheXbert on the chexbert_input.csv written by the reports step.")
    if "Report Impression" in labels.columns:
        a = clean_section(labels["Report Impression"])
        b = clean_section(reports["report_text"])
        n_diff = int((a != b).sum())
        if n_diff:
            print(f"WARNING: {n_diff} rows differ in text between CheXbert output and reports.csv; "
                  "check the row order before trusting the labels.")

    df = reports.copy()
    for key, f in findings_cfg["findings"].items():
        label = f["label"]
        if label not in labels.columns:
            sys.exit(f"CheXbert output has no column '{label}'; found {list(labels.columns)}")
        codes = pd.to_numeric(labels[label], errors="coerce")
        df[f"silver_{key}"] = codes.map(SILVER_CODES).fillna("not_mentioned").values
    return df


def cmd_sample(args) -> None:
    out: Path = args.out
    reports = pd.read_csv(out / "reports.csv", keep_default_na=False)
    labels = pd.read_csv(args.labels)
    findings_cfg = yaml.safe_load((ROOT / "configs" / "findings.yaml").read_text(encoding="utf-8"))
    df = attach_silver(reports, labels, findings_cfg)

    pathology_keys = [k for k in findings_cfg["findings"] if k != "no_finding"]
    df["stratum"] = (df[[f"silver_{k}" for k in pathology_keys]] == "present").any(axis=1) \
        .map({True: "positive", False: "negative"})
    df.to_csv(out / "openi_labeled.csv", index=False)

    g_pos, n_pos = args.n_gate // 2, args.n // 2
    need = {"positive": (g_pos, n_pos), "negative": (args.n_gate - g_pos, args.n - n_pos)}
    parts = []
    for stratum, (n_gate, n_pilot) in need.items():
        pool = df[df["stratum"] == stratum].sample(frac=1.0, random_state=args.seed)
        if len(pool) < n_gate + n_pilot:
            sys.exit(f"Only {len(pool)} {stratum} studies; need {n_gate + n_pilot}.")
        parts.append(pool.iloc[:n_gate].assign(split="gate"))
        parts.append(pool.iloc[n_gate:n_gate + n_pilot].assign(split="pilot"))
    sample = pd.concat(parts).sort_values(["split", "study_id"]).reset_index(drop=True)
    sample.insert(1, "split", sample.pop("split"))
    sample.insert(2, "seed", args.seed)
    name = f"sample_n{args.n}_gate{args.n_gate}_seed{args.seed}.csv"
    sample.to_csv(out / name, index=False)

    print(f"Labelled studies: {len(df)}  "
          f"(positive {int((df['stratum'] == 'positive').sum())}, "
          f"negative {int((df['stratum'] == 'negative').sum())})")
    print(sample.groupby(["split", "stratum"]).size().to_string())
    pilot = sample[sample["split"] == "pilot"]
    print("\nSilver status counts in the pilot sample:")
    counts = pd.DataFrame({k: pilot[f"silver_{k}"].value_counts() for k in findings_cfg["findings"]}) \
        .T.fillna(0).astype(int)
    print(counts.reindex(columns=["present", "absent", "uncertain", "not_mentioned"], fill_value=0).to_string())
    print(f"\nWrote {out / 'openi_labeled.csv'}")
    print(f"Wrote {out / name}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("reports", help="build reports.csv and the CheXbert input")
    r.add_argument("--kaggle-dir", type=Path, required=True)
    r.add_argument("--images-dir", type=Path, default=None,
                   help="default: <kaggle-dir>/images/images_normalized")
    r.add_argument("--sections", choices=["both", "findings", "impression"], default="both",
                   help="report sections given to CheXbert (default: findings + impression)")
    r.add_argument("--out", type=Path, default=DEFAULT_OUT)
    r.set_defaults(func=cmd_reports)

    s = sub.add_parser("sample", help="attach CheXbert labels and draw the stratified samples")
    s.add_argument("--labels", type=Path, required=True, help="CheXbert labeled_reports.csv")
    s.add_argument("--n", type=int, default=200, help="pilot size (half positive, half negative)")
    s.add_argument("--n-gate", type=int, default=20, help="model-entry gate images, kept out of the pilot")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", type=Path, default=DEFAULT_OUT)
    s.set_defaults(func=cmd_sample)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
