# vlm-self-consistency

Do medical VLMs agree with their own reports? Each model reads the same chest X-ray
three ways (report lane, question lane, report-reading lane), plus a blank-image baseline.

## Layout

```
configs/models.yaml          model ids, pinned revisions, report prompt, decoding settings
configs/findings.yaml        14 CheXpert findings, question phrases, question forms
data/prepare_openi.py        OpenI: one frontal image per study, CheXbert silver labels, stratified samples
lanes/medgemma.py            MedGemma wrapper: greedy generation, first-token yes/no probabilities,
                             prompt-prefix reuse across questions
lanes/fake_model.py          deterministic fake model for testing the pipeline (--model fake)
lanes/generate_reports.py    report lane (resumable)
lanes/ask_questions.py       question lane (resumable)
lanes/read_reports.py        report-reading lane (resumable)
extract/clean.py             clean generated reports; write the CheXbert input
extract/chexbert_extract.py  CheXbert output -> report statuses
extract/validate.py          hand-label sheets, annotator agreement, extractor accuracy
analysis/statuses.py         answer score and status; CheXbert and hand-label codes
analysis/metrics.py          kappa, AUROC, bootstrap over images
analysis/pilot_report.py     pilot tables and the go check
scripts/smoke_medgemma.py    one-image smoke test through all three lanes
envs/medgemma.txt            Python requirements for the MedGemma environment
envs/data.txt                Python requirements for data preparation
```

Outputs go to `outputs/{model}/openi/` (gitignored). Every row stores the model revision,
image id and finding, so each table cell traces back to raw responses.

## Preparing OpenI

Download the Kaggle copy of the Indiana University chest X-rays ("Chest X-rays (Indiana
University)"); it has `indiana_reports.csv`, `indiana_projections.csv` and
`images/images_normalized/`. Then:

```
python data/prepare_openi.py reports --kaggle-dir path/to/indiana
# run CheXbert on data/openi/chexbert_input.csv (see the script's docstring)
python data/prepare_openi.py sample --labels data/openi/chexbert/labeled_reports.csv
```

This writes `data/openi/sample_n200_gate20_seed0.csv`: 20 gate images (model-entry check)
and 200 pilot images, half with at least one positive silver label. `--n 400` extends the
pilot without changing the first 200 or the gate set.

## Running the MedGemma smoke test

1. Accept the licence on the `google/medgemma-4b-it` model page, then `huggingface-cli login`.
2. Create an environment (with a CUDA build of torch on a GPU machine), then
   `pip install -r envs/medgemma.txt`.
3. Run on one chest X-ray:

```
python scripts/smoke_medgemma.py --image path/to/cxr.png --blank
python scripts/smoke_medgemma.py --image path/to/cxr.png --all-findings
python scripts/smoke_medgemma.py --image path/to/cxr.png --dtype float32   # on a CPU
```

What to check:
- **Yes/no mass** should be above 0.8 for nearly every question. If not, look at
  `greedy_text` in the JSON to see how the model starts its answers.
- **Status** should rarely be `unstable` on clear findings.
- **Blank image** report: does it still write template negatives?
- After the first run, pin `revision` in `configs/models.yaml` to the printed commit hash.

## Running the pilot

On a CPU add `--dtype float32 --threads 16` to the three lane commands. Each lane can be
stopped and restarted; finished items are skipped. Run the gate set first (`--split gate`)
to check parseability and measure speed.

```
# 1. Report lane: 200 pilot images + 5 blank variants
python lanes/generate_reports.py --model medgemma-4b --split pilot --blanks

# 2. Question lane: 42 questions per image, image prefix reused
python lanes/ask_questions.py --model medgemma-4b --split pilot --blanks

# 3. Clean the reports, run CheXbert on outputs/medgemma-4b/openi/chexbert_input.csv, then
python extract/clean.py --model medgemma-4b
python extract/chexbert_extract.py --model medgemma-4b --labels <CheXbert labeled_reports.csv>

# 4. Report-reading lane (needs step 1)
python lanes/read_reports.py --model medgemma-4b

# 5. Hand labels: make sheets, both annotators fill them in, then agree and score
python extract/validate.py make-sheets --annotators adithya amisha --n 50
python extract/validate.py agreement --annotators adithya amisha
python extract/validate.py score --annotators adithya amisha

# 6. Pilot tables and go check -> outputs/medgemma-4b/openi/pilot_report.md
python analysis/pilot_report.py --model medgemma-4b
```

The question and reading lanes check on their first item that reusing the prompt prefix
gives the same answers as running each question in full; if not, they warn and fall back
to the slower full runs.

To test the whole pipeline without a model, use `--model fake` in every command.
