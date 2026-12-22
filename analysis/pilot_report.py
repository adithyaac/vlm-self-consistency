"""Pilot analysis: status tables, image-free baseline, caught omissions, and the go check.

Inputs in outputs/{model}/openi/:
    answers.jsonl              question lane (real images and blank variants)
    report_statuses.csv        CheXbert on the generated reports (real and blank)
    readings.jsonl             report-reading lane (optional)
    extractor_validation.json  hand-label check of the extractor (optional)
and the sample CSV with the OpenI silver labels.

Writes pilot_report.md and pilot_metrics.json next to them.

  python analysis/pilot_report.py --model medgemma-4b
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.metrics import auroc, bootstrap_ci, cohen_kappa, safe_div  # noqa: E402
from analysis.statuses import STATUSES, answer_score, answer_status  # noqa: E402
from lanes.common import DEFAULT_SAMPLE, POLAR, load_sample, output_dir, read_jsonl  # noqa: E402

MIN_MASS = 0.8
GO = {"extractor_accuracy": 0.90, "annotator_kappa": 0.80, "parseable": 0.95,
      "instability": 0.25, "min_pairs": 100}


# ---------------------------------------------------------------- loading

def polar_statuses(rows: list[dict]) -> pd.DataFrame:
    """One row per (image_id, finding): score S, status, smallest yes/no mass."""
    df = pd.DataFrame(rows)
    wide = df.pivot_table(index=["image_id", "kind", "finding"], columns="form",
                          values="p_yes_norm", aggfunc="first").reset_index()
    wide = wide.dropna(subset=list(POLAR))
    mass = df.groupby(["image_id", "finding"])["yesno_mass"].min().rename("min_mass")
    wide = wide.merge(mass, on=["image_id", "finding"])
    wide["score"] = [answer_score(a, b, c) for a, b, c in zip(*(wide[f] for f in POLAR))]
    wide["status"] = [answer_status(a, b, c) for a, b, c in zip(*(wide[f] for f in POLAR))]
    return wide


def build_pairs(out: Path, sample: pd.DataFrame):
    answers_raw = read_jsonl(out / "answers.jsonl")
    answers = polar_statuses(answers_raw)
    reports = pd.read_csv(out / "report_statuses.csv", keep_default_na=False)

    silver = sample.melt(id_vars=["study_id"], value_vars=[c for c in sample if c.startswith("silver_")],
                         var_name="finding", value_name="silver")
    silver["finding"] = silver["finding"].str.removeprefix("silver_")
    silver = silver.rename(columns={"study_id": "image_id"})

    real_ans = answers[answers["kind"] == "real"][["image_id", "finding", "score", "status", "min_mass"]]
    pairs = (reports[reports["kind"] == "real"][["image_id", "finding", "report_status"]]
             .merge(real_ans.rename(columns={"status": "answer"}), on=["image_id", "finding"])
             .merge(silver, on=["image_id", "finding"]))
    pairs["r_eff"] = pairs["report_status"].replace({"not_mentioned": "absent"})

    # Image-free baseline: share of blank variants whose answer / report matches.
    blank_ans = answers[answers["kind"] == "blank"]
    blank_rep = reports[reports["kind"] == "blank"]
    n_var_a = blank_ans["image_id"].nunique()
    n_var_r = blank_rep["image_id"].nunique()
    if n_var_a:
        frac = blank_ans.groupby("finding")["status"].value_counts(normalize=True).unstack(fill_value=0)
        pairs["image_free"] = [frac.at[f, r] if r in frac.columns else 0.0
                               for f, r in zip(pairs["finding"], pairs["r_eff"])]
        pairs.loc[pairs["r_eff"] == "uncertain", "image_free"] = np.nan
    else:
        pairs["image_free"] = np.nan
    if n_var_r:
        frac = blank_rep.groupby("finding")["report_status"].value_counts(normalize=True).unstack(fill_value=0)
        pairs["survival"] = [frac.at[f, s] if s in frac.columns else 0.0
                             for f, s in zip(pairs["finding"], pairs["report_status"])]
    else:
        pairs["survival"] = np.nan

    pairs["agree"] = np.where(pairs["r_eff"] == "uncertain", np.nan,
                              (pairs["answer"] == pairs["r_eff"]).astype(float))

    readings_path = out / "readings.jsonl"
    if readings_path.is_file():
        rd = polar_statuses(read_jsonl(readings_path))[["image_id", "finding", "status"]]
        pairs = pairs.merge(rd.rename(columns={"status": "reading"}), on=["image_id", "finding"], how="left")
    else:
        pairs["reading"] = np.nan
    pairs["reading_agree"] = np.where(pairs["r_eff"].eq("uncertain") | pairs["reading"].isna(), np.nan,
                                      (pairs["reading"] == pairs["r_eff"]).astype(float))

    masses = pd.Series([r["yesno_mass"] for r in answers_raw], dtype=float)
    return pairs, masses, n_var_a, n_var_r


# ---------------------------------------------------------------- analysis

def row_table(pooled: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for s in STATUSES:
        g = pooled[pooled["report_status"] == s]
        rows.append({
            "report status": s, "n": len(g),
            "A present": g["answer"].eq("present").mean(), "A absent": g["answer"].eq("absent").mean(),
            "A unstable": g["answer"].eq("unstable").mean(),
            "agreement": g["agree"].mean(), "image-free agreement": g["image_free"].mean(),
            "image gain": g["agree"].mean() - g["image_free"].mean(),
            "blank survival": g["survival"].mean(), "reading agreement": g["reading_agree"].mean(),
        })
    return pd.DataFrame(rows)


def caught_omissions(pooled: pd.DataFrame, n_boot: int):
    neg = pooled[pooled["r_eff"] == "absent"]
    pos_mask = neg["silver"].eq("present")
    neg_mask = neg["silver"].isin(["absent", "not_mentioned"])
    hit = neg["answer"].eq("present")
    per_image = pd.DataFrame({
        "pos_hit": (pos_mask & hit).astype(int), "pos_n": pos_mask.astype(int),
        "neg_hit": (neg_mask & hit).astype(int), "neg_n": neg_mask.astype(int),
        "image_id": neg["image_id"]}).groupby("image_id").sum()
    est, lo, hi = bootstrap_ci(per_image, lambda s: safe_div(s["pos_hit"], s["pos_n"])
                               - safe_div(s["neg_hit"], s["neg_n"]), n_boot=n_boot)
    return {"rate_silver_present": safe_div(per_image["pos_hit"].sum(), per_image["pos_n"].sum()),
            "rate_silver_absent": safe_div(per_image["neg_hit"].sum(), per_image["neg_n"].sum()),
            "difference": est, "ci_low": lo, "ci_high": hi, "n_pairs_silver_present": int(pos_mask.sum())}


def agreement_gap(pooled: pd.DataFrame, n_boot: int):
    """Agreement on absent + not-mentioned rows minus agreement on present rows (secondary)."""
    g = pooled[pooled["r_eff"].isin(["present", "absent"])]
    is_abs, is_pre = g["r_eff"].eq("absent"), g["r_eff"].eq("present")
    per_image = pd.DataFrame({
        "abs_agree": (is_abs * g["agree"]), "abs_n": is_abs.astype(int),
        "pre_agree": (is_pre * g["agree"]), "pre_n": is_pre.astype(int),
        "image_id": g["image_id"]}).groupby("image_id").sum()
    est, lo, hi = bootstrap_ci(per_image, lambda s: safe_div(s["abs_agree"], s["abs_n"])
                               - safe_div(s["pre_agree"], s["pre_n"]), n_boot=n_boot)
    return {"difference": est, "ci_low": lo, "ci_high": hi}


def finding_table(pairs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for f, g in pairs.groupby("finding", sort=False):
        known = g[g["r_eff"].isin(["present", "absent"])]
        rows.append({"finding": f, "R present": int(g["report_status"].eq("present").sum()),
                     "agreement": known["agree"].mean(), "kappa": cohen_kappa(known["r_eff"], known["answer"]),
                     "AUROC of S": auroc(known["score"], known["r_eff"].eq("present")),
                     "unstable": g["answer"].eq("unstable").mean()})
    return pd.DataFrame(rows)


def go_check(validation: dict | None, parseable: float, instability: float, co: dict) -> list[tuple]:
    checks = []
    if validation:
        accs = {s: validation["per_status"][s]["accuracy"] for s in ("present", "absent", "not_mentioned")}
        ok = all(a >= GO["extractor_accuracy"] for a in accs.values()) \
            and validation["annotator_kappa"] >= GO["annotator_kappa"]
        detail = ", ".join(f"{s} {a:.2f}" for s, a in accs.items()) + \
            f"; annotator kappa {validation['annotator_kappa']:.2f}"
        checks.append(("1. Extractor", "PASS" if ok else "FAIL", detail))
    else:
        checks.append(("1. Extractor", "MISSING", "run extract/validate.py score"))
    ok = parseable >= GO["parseable"] and instability <= GO["instability"]
    checks.append(("2. Question lane", "PASS" if ok else "FAIL",
                   f"parseable {parseable:.3f} (need >= {GO['parseable']}), "
                   f"unstable {instability:.3f} (need <= {GO['instability']})"))
    ok = co["ci_low"] > 0
    checks.append(("3. Signal", "PASS" if ok else "FAIL",
                   f"caught omissions {co['difference']:.3f} [{co['ci_low']:.3f}, {co['ci_high']:.3f}]"))
    ok = co["n_pairs_silver_present"] >= GO["min_pairs"]
    checks.append(("4. Sample size", "PASS" if ok else "EXTEND",
                   f"{co['n_pairs_silver_present']} pairs (need >= {GO['min_pairs']}; otherwise extend to 400 images)"))
    return checks


# ---------------------------------------------------------------- output

def md_table(df: pd.DataFrame) -> str:
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else f"{v:.3f}"
        return str(v)
    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    return head + "\n".join("| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="medgemma-4b")
    ap.add_argument("--sample", type=Path, default=DEFAULT_SAMPLE)
    ap.add_argument("--split", default="pilot", choices=["pilot", "gate", "all"])
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()

    out = output_dir(args.model)
    sample = load_sample(args.sample, args.split)
    pairs, masses, n_var_a, n_var_r = build_pairs(out, sample)
    pooled = pairs[pairs["finding"] != "no_finding"]
    if pooled.empty:
        sys.exit("No (image, finding) pairs found; check that the lanes and extraction have run.")

    rows = row_table(pooled)
    table = pd.crosstab(pooled["report_status"], pooled["answer"]).reindex(
        index=list(STATUSES), columns=["present", "absent", "unstable"], fill_value=0)
    known = pooled[pooled["r_eff"].isin(["present", "absent"])]
    kappa = cohen_kappa(known["r_eff"], known["answer"])
    disagree = known[(known["answer"] != known["r_eff"]) & (known["answer"] != "unstable")]
    direction = {"absent_to_present": int((disagree["r_eff"] == "absent").sum()),
                 "present_to_absent": int((disagree["r_eff"] == "present").sum())}
    parseable = float((masses > MIN_MASS).mean())
    instability = float(pooled["answer"].eq("unstable").mean())
    co = caught_omissions(pooled, args.n_boot)
    gap = agreement_gap(pooled, args.n_boot)
    per_finding = finding_table(pairs)
    vpath = out / "extractor_validation.json"
    validation = json.loads(vpath.read_text(encoding="utf-8")) if vpath.is_file() else None
    checks = go_check(validation, parseable, instability, co)

    n_img = pairs["image_id"].nunique()
    lines = [
        f"# Pilot report: {args.model}",
        "",
        f"{n_img} of {len(sample)} {args.split} images analysed; {n_var_a} blank variants in the question lane, "
        f"{n_var_r} in the report lane. Pooled numbers exclude No Finding.",
        "",
        "## Go check",
        "",
        md_table(pd.DataFrame(checks, columns=["criterion", "result", "detail"])),
        "",
        "## Report status x answer status (counts)",
        "",
        md_table(table.reset_index().rename(columns={"report_status": "report status"})),
        "",
        "## By report status",
        "",
        "Agreement treats not mentioned as absent and unstable answers as disagreement. Image-free "
        "agreement uses the blank-image answers; blank survival is the share of blank-image reports "
        "with the same status.",
        "",
        md_table(rows),
        "",
        "## Pooled statistics",
        "",
        f"- Cohen's kappa (report vs answer, present/absent rows): {kappa:.3f}",
        f"- Parseable answers (yes/no mass > {MIN_MASS}): {parseable:.3f}",
        f"- Unstable answers: {instability:.3f}",
        f"- Disagreement direction: absent to present {direction['absent_to_present']}, "
        f"present to absent {direction['present_to_absent']}",
        f"- Caught omissions: A = present on {co['rate_silver_present']:.3f} of negated/unmentioned pairs when "
        f"the silver label is present vs {co['rate_silver_absent']:.3f} when absent; difference "
        f"{co['difference']:.3f}, 95% CI [{co['ci_low']:.3f}, {co['ci_high']:.3f}] "
        f"({co['n_pairs_silver_present']} silver-present pairs)",
        f"- Agreement gap (absent + not mentioned minus present, secondary): {gap['difference']:.3f}, "
        f"95% CI [{gap['ci_low']:.3f}, {gap['ci_high']:.3f}]",
        "",
        "## By finding",
        "",
        md_table(per_finding),
        "",
    ]
    report = "\n".join(lines)
    (out / "pilot_report.md").write_text(report, encoding="utf-8")
    metrics = {"model": args.model, "split": args.split, "n_images": n_img, "kappa": kappa,
               "parseable": parseable, "instability": instability, "direction": direction,
               "caught_omissions": co, "agreement_gap": gap,
               "go_check": [{"criterion": c, "result": r, "detail": d} for c, r, d in checks]}
    (out / "pilot_metrics.json").write_text(json.dumps(metrics, indent=2, default=float), encoding="utf-8")
    print(report)
    print(f"Wrote {out / 'pilot_report.md'} and {out / 'pilot_metrics.json'}")


if __name__ == "__main__":
    main()
