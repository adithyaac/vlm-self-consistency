# vlm-self-consistency

Do medical VLMs agree with their own reports? Each model reads the same chest X-ray
three ways (report lane, question lane, report-reading lane), plus a blank-image baseline.

## Layout so far

```
configs/models.yaml        model ids, pinned revisions, report prompt, decoding settings
configs/findings.yaml      14 CheXpert findings, question phrases, question forms
lanes/medgemma.py          MedGemma wrapper: greedy generation, first-token yes/no probabilities
analysis/statuses.py       answer_score() and answer_status() from the three polar forms
scripts/smoke_medgemma.py  one-image smoke test through all three lanes
data/prepare_openi.py      OpenI: one frontal image per study, CheXbert silver labels, stratified samples
envs/medgemma.txt          Python requirements for the MedGemma environment
envs/data.txt              Python requirements for data preparation
```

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

## Running the MedGemma smoke test (GPU machine)

1. Accept the licence on the `google/medgemma-4b-it` model page, then `huggingface-cli login`.
2. Create an environment and install a CUDA build of torch, then `pip install -r envs/medgemma.txt`.
3. Run on one chest X-ray:

```
python scripts/smoke_medgemma.py --image path/to/cxr.png --blank
python scripts/smoke_medgemma.py --image path/to/cxr.png --all-findings
python scripts/smoke_medgemma.py --image path/to/cxr.png --dtype float32   # on a CPU
```

It prints the report, a per-finding table (normalised P(yes) per question form, answer
score S, status, yes/no probability mass, reading-lane status), and saves every raw output
to `outputs/smoke/medgemma-4b_<image>.json`.

What to check:
- **Yes/no mass** should be above 0.8 for nearly every question. If not, look at
  `greedy_text` in the JSON to see how the model starts its answers.
- **Status** should rarely be `unstable` on clear findings.
- **Blank image** report: does it still write template negatives?
- After the first run, pin `revision` in `configs/models.yaml` to the printed commit hash.
