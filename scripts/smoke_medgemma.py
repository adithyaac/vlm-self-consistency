"""Smoke test: run MedGemma on one chest X-ray through all three lanes.

For the image (and optionally a blank grey image of the same size):
  1. report lane    - greedy report with the fixed prompt from configs/models.yaml
  2. question lane  - positive / paraphrase / negative yes-no questions per finding
  3. reading lane   - the same questions asked about the model's own report, no image

Prints a summary table and saves every raw output to JSON.

Usage (from the repo root):
  python scripts/smoke_medgemma.py --image path/to/cxr.png
  python scripts/smoke_medgemma.py --image path/to/cxr.png --all-findings --blank
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import transformers  # noqa: E402
import yaml  # noqa: E402

from analysis.statuses import answer_score, answer_status  # noqa: E402
from lanes.medgemma import MedGemma, blank_like, load_image  # noqa: E402

POLAR = ("positive", "paraphrase", "negative")
DEFAULT_FINDINGS = ("pleural_effusion", "cardiomegaly", "support_devices", "no_finding")
MIN_MASS = 0.8  # parseability threshold from the plan


def question_lane_questions(fcfg: dict, key: str) -> dict:
    f = fcfg["findings"][key]
    if "questions" in f:
        return {form: f["questions"][form] for form in POLAR}
    return {form: fcfg["forms"][form].format(phrase=f["phrase"]) for form in POLAR}


def reading_lane_questions(fcfg: dict, key: str, report: str) -> dict | None:
    f = fcfg["findings"][key]
    if "phrase" not in f:  # No Finding has no phrase; left out of the reading lane for now
        return None
    return {form: fcfg["reading_forms"][form].format(report=report, phrase=f["phrase"])
            for form in POLAR}


def ask_all(model: MedGemma, questions: dict, image, greedy_tokens: int) -> dict:
    answers = {form: model.yes_no(q, image, greedy_tokens=greedy_tokens)
               for form, q in questions.items()}
    p = [answers[form]["p_yes_norm"] for form in POLAR]
    return {
        "questions": questions,
        "answers": answers,
        "score": answer_score(*p),
        "status": answer_status(*p),
        "min_mass": min(a["yesno_mass"] for a in answers.values()),
    }


def run_image(model, mcfg, fcfg, image, findings, greedy_tokens):
    t0 = time.perf_counter()
    report = model.generate(mcfg["report_prompt"], image, max_new_tokens=mcfg["max_new_tokens"])
    t_report = time.perf_counter() - t0

    per_finding, t0 = {}, time.perf_counter()
    for key in findings:
        row = {"question_lane": ask_all(model, question_lane_questions(fcfg, key), image, greedy_tokens)}
        rq = reading_lane_questions(fcfg, key, report)
        row["reading_lane"] = ask_all(model, rq, None, greedy_tokens) if rq else None
        per_finding[key] = row
    t_questions = time.perf_counter() - t0
    return {"report": report, "findings": per_finding,
            "seconds": {"report": round(t_report, 2), "questions": round(t_questions, 2)}}


def print_summary(name: str, result: dict) -> None:
    print(f"\n=== {name} ===")
    print("Report:\n" + result["report"] + "\n")
    print(f"{'finding':<28}{'pos':>6}{'para':>6}{'neg':>6}{'S':>6}  {'status':<10}{'mass':>6}  reading")
    low_mass = []
    for key, row in result["findings"].items():
        q = row["question_lane"]
        p = [q["answers"][f]["p_yes_norm"] for f in POLAR]
        rd = row["reading_lane"]["status"] if row["reading_lane"] else "-"
        print(f"{key:<28}{p[0]:>6.2f}{p[1]:>6.2f}{p[2]:>6.2f}{q['score']:>6.2f}  "
              f"{q['status']:<10}{q['min_mass']:>6.2f}  {rd}")
        for lane in ("question_lane", "reading_lane"):
            if row[lane] and row[lane]["min_mass"] < MIN_MASS:
                low_mass.append(f"{key} ({lane})")
    print(f"\nTime: report {result['seconds']['report']}s, questions {result['seconds']['questions']}s")
    if low_mass:
        print(f"WARNING: yes/no probability mass below {MIN_MASS} for: {', '.join(low_mass)}")
        print("         Check greedy_text in the JSON to see how the model starts its answers.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True, type=Path, help="path to a chest X-ray (PNG/JPG)")
    ap.add_argument("--model", default="medgemma-4b", help="key in configs/models.yaml")
    ap.add_argument("--findings", nargs="+", default=list(DEFAULT_FINDINGS),
                    help="finding keys from configs/findings.yaml")
    ap.add_argument("--all-findings", action="store_true", help="ask about all 14 findings")
    ap.add_argument("--blank", action="store_true", help="also run a blank grey image of the same size")
    ap.add_argument("--greedy-tokens", type=int, default=8,
                    help="also decode this many greedy tokens per question as a check (0 = off)")
    ap.add_argument("--dtype", default=None, choices=["bfloat16", "float16", "float32"],
                    help="override the config dtype (float32 is usually fastest on CPU)")
    ap.add_argument("--out", type=Path, default=None, help="output JSON (default: outputs/smoke/...)")
    args = ap.parse_args()

    mcfg = yaml.safe_load((ROOT / "configs/models.yaml").read_text(encoding="utf-8"))[args.model]
    fcfg = yaml.safe_load((ROOT / "configs/findings.yaml").read_text(encoding="utf-8"))
    findings = list(fcfg["findings"]) if args.all_findings else args.findings
    unknown = [f for f in findings if f not in fcfg["findings"]]
    if unknown:
        ap.error(f"unknown finding keys: {unknown}; see configs/findings.yaml")

    print(f"Loading {mcfg['hf_id']} ...")
    model = MedGemma(mcfg["hf_id"], revision=mcfg.get("revision"),
                     dtype=getattr(torch, args.dtype or mcfg.get("dtype", "bfloat16")),
                     system_prompt=mcfg.get("system_prompt"))
    print(f"Loaded revision {model.revision} on {model.model.device}; "
          f"yes ids {model.yes_ids}, no ids {model.no_ids}, skipped variants {model.skipped_variants}")

    image = load_image(args.image)
    runs = {"image": run_image(model, mcfg, fcfg, image, findings, args.greedy_tokens)}
    print_summary(f"image: {args.image.name}", runs["image"])
    if args.blank:
        runs["blank"] = run_image(model, mcfg, fcfg, blank_like(image), findings, args.greedy_tokens)
        print_summary("blank grey image", runs["blank"])

    out = args.out or ROOT / "outputs" / "smoke" / f"{args.model}_{args.image.stem}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "model_key": args.model, "hf_id": model.hf_id, "revision": model.revision,
        "report_prompt_id": mcfg["report_prompt_id"], "image": str(args.image),
        "image_size": list(image.size), "findings": findings,
        "yes_ids": model.yes_ids, "no_ids": model.no_ids,
        "skipped_variants": model.skipped_variants,
        "torch": torch.__version__, "transformers": transformers.__version__,
        "device": str(model.model.device),
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    out.write_text(json.dumps({"meta": meta, "runs": runs}, indent=2), encoding="utf-8")
    print(f"\nSaved raw outputs to {out}")


if __name__ == "__main__":
    main()
