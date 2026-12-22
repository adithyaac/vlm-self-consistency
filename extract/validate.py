"""Hand-label generated reports and measure how well the extractor reads them.

Three steps:

  1. make-sheets - one CSV per annotator with the same reports and empty columns
     for the 14 findings. Each annotator fills in P (present), A (absent),
     U (uncertain) or N (not mentioned), without looking at the extractor output.
       python extract/validate.py make-sheets --annotators adithya amisha --n 50

  2. agreement - annotator agreement (Cohen's kappa) and a disagreements.csv to
     resolve together: fill its `resolved` column with P, A, U or N.
       python extract/validate.py agreement --annotators adithya amisha

  3. score - extractor accuracy per status against the resolved labels; writes
     extractor_validation.json, which analysis/pilot_report.py reads.
       python extract/validate.py score --annotators adithya amisha

Files live in outputs/{model}/openi/hand_labels/.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.metrics import cohen_kappa  # noqa: E402
from analysis.statuses import HAND_CODES, STATUSES  # noqa: E402
from lanes.common import findings_config, output_dir  # noqa: E402

INSTRUCTIONS = """How to label (read the report text only; do not look at the image or the extractor output)

For each report and each finding column, enter one letter:
  P  present        the report says the finding is there ("small left effusion")
  A  absent         the report says it is not there ("no pneumothorax")
  U  uncertain      the report hedges ("cannot exclude", "may represent", "possible")
  N  not mentioned  the report does not talk about it

Rules:
- Label what the report asserts, even if you think it is clinically wrong.
- A negation covering several findings counts for each ("no effusion or pneumothorax" -> A, A).
- Synonyms count: "enlarged heart" -> Cardiomegaly; "tube", "line", "pacemaker" -> Support Devices.
- No Finding: P if the report calls the study normal or lists no abnormality
  (support devices allowed); otherwise N.
- Work alone; disagreements are resolved together afterwards.
"""


def hand_dir(model: str) -> Path:
    d = output_dir(model) / "hand_labels"
    d.mkdir(parents=True, exist_ok=True)
    return d


def read_sheet(path: Path, labels: dict[str, str]) -> pd.DataFrame:
    """Sheet in long format: image_id, finding, status. Exits on blank or bad codes."""
    df = pd.read_csv(path, keep_default_na=False)
    long = df.melt(id_vars=["image_id"], value_vars=list(labels.values()),
                   var_name="label", value_name="code")
    long["code"] = long["code"].astype(str).str.strip().str.upper()
    bad = long[~long["code"].isin(HAND_CODES)]
    if len(bad):
        sys.exit(f"{path.name}: {len(bad)} cells are blank or not P/A/U/N, e.g.\n"
                 f"{bad.head(5).to_string(index=False)}")
    by_label = {v: k for k, v in labels.items()}
    long["finding"] = long["label"].map(by_label)
    long["status"] = long["code"].map(HAND_CODES)
    return long[["image_id", "finding", "status"]]


def cmd_make_sheets(args, labels) -> None:
    clean = pd.read_csv(output_dir(args.model) / "reports_clean.csv", keep_default_na=False)
    real = clean[clean["kind"] == "real"]
    if len(real) < args.n:
        sys.exit(f"Only {len(real)} real-image reports; asked for {args.n}.")
    chosen = real.sample(n=args.n, random_state=args.seed).sort_values("image_id")
    d = hand_dir(args.model)
    for name in args.annotators:
        sheet = chosen[["image_id"]].assign(report=chosen["report_clean"])
        for label in labels.values():
            sheet[label] = ""
        path = d / f"sheet_{name}.csv"
        if path.exists() and not args.overwrite:
            sys.exit(f"{path} exists; pass --overwrite to replace it (labels in it would be lost).")
        sheet.to_csv(path, index=False)
        print(f"Wrote {path}")
    (d / "INSTRUCTIONS.txt").write_text(INSTRUCTIONS, encoding="utf-8")
    print(f"Wrote {d / 'INSTRUCTIONS.txt'}")


def load_pair(args, labels):
    d = hand_dir(args.model)
    a_name, b_name = args.annotators
    a = read_sheet(d / f"sheet_{a_name}.csv", labels)
    b = read_sheet(d / f"sheet_{b_name}.csv", labels)
    m = a.merge(b, on=["image_id", "finding"], suffixes=(f"_{a_name}", f"_{b_name}"))
    if len(m) != len(a) or len(m) != len(b):
        sys.exit("The two sheets do not cover the same reports and findings.")
    return m, f"status_{a_name}", f"status_{b_name}"


def cmd_agreement(args, labels) -> None:
    m, ca, cb = load_pair(args, labels)
    print(f"Annotator agreement over {m['image_id'].nunique()} reports:")
    print(f"  raw agreement {float((m[ca] == m[cb]).mean()):.3f}, kappa {cohen_kappa(m[ca], m[cb]):.3f}")
    for f, g in m.groupby("finding", sort=False):
        print(f"  {f:<28} agree {float((g[ca] == g[cb]).mean()):.2f}  kappa {cohen_kappa(g[ca], g[cb]):.2f}")
    dis = m[m[ca] != m[cb]].assign(resolved="")
    path = hand_dir(args.model) / "disagreements.csv"
    if path.exists() and not args.overwrite:
        sys.exit(f"{path} exists; pass --overwrite to replace it (resolutions in it would be lost).")
    dis.to_csv(path, index=False)
    print(f"\n{len(dis)} disagreements written to {path}; fill `resolved` with P, A, U or N.")


def cmd_score(args, labels) -> None:
    m, ca, cb = load_pair(args, labels)
    gold = m.assign(gold=m[ca].where(m[ca] == m[cb]))
    dis_path = hand_dir(args.model) / "disagreements.csv"
    if gold["gold"].isna().any():
        if not dis_path.is_file():
            sys.exit("Annotators disagree; run `agreement` and resolve disagreements.csv first.")
        dis = pd.read_csv(dis_path, keep_default_na=False)
        dis["resolved"] = dis["resolved"].astype(str).str.strip().str.upper()
        if not dis["resolved"].isin(HAND_CODES).all():
            sys.exit("disagreements.csv has unresolved rows; fill `resolved` with P, A, U or N.")
        res = dis.assign(res=dis["resolved"].map(HAND_CODES))[["image_id", "finding", "res"]]
        gold = gold.merge(res, on=["image_id", "finding"], how="left")
        gold["gold"] = gold["gold"].fillna(gold["res"])

    ext = pd.read_csv(output_dir(args.model) / "report_statuses.csv", keep_default_na=False)
    gold = gold.merge(ext[["image_id", "finding", "report_status"]], on=["image_id", "finding"], how="left")
    if gold["report_status"].isna().any():
        sys.exit("Some hand-labelled reports have no extractor statuses; run extract/chexbert_extract.py.")

    pooled = gold[gold["finding"] != "no_finding"]
    per_status = {}
    print(f"Extractor vs resolved hand labels ({gold['image_id'].nunique()} reports, No Finding excluded):")
    for s in STATUSES:
        g = pooled[pooled["gold"] == s]
        acc = float((g["report_status"] == s).mean()) if len(g) else float("nan")
        per_status[s] = {"n": int(len(g)), "accuracy": acc}
        print(f"  {s:<14} n={len(g):<5} accuracy {acc:.3f}")
    result = {
        "n_reports": int(gold["image_id"].nunique()),
        "annotator_kappa": cohen_kappa(m[ca], m[cb]),
        "extractor_accuracy": float((pooled["report_status"] == pooled["gold"]).mean()),
        "extractor_kappa": cohen_kappa(pooled["gold"], pooled["report_status"]),
        "per_status": per_status,
    }
    print(f"  overall accuracy {result['extractor_accuracy']:.3f}, kappa {result['extractor_kappa']:.3f}; "
          f"annotator kappa {result['annotator_kappa']:.3f}")
    path = output_dir(args.model) / "extractor_validation.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Wrote {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["make-sheets", "agreement", "score"])
    ap.add_argument("--model", default="medgemma-4b")
    ap.add_argument("--annotators", nargs=2, required=True, metavar=("A", "B"))
    ap.add_argument("--n", type=int, default=50, help="reports to label (make-sheets)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true", help="replace existing sheets or disagreements")
    args = ap.parse_args()
    labels = {k: f["label"] for k, f in findings_config()["findings"].items()}
    {"make-sheets": cmd_make_sheets, "agreement": cmd_agreement, "score": cmd_score}[args.cmd](args, labels)


if __name__ == "__main__":
    main()
