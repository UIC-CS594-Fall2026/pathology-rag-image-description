# Evaluation

All numbers come from the records in [results/](../results); each file names the run and the md5 of its source record.
**Judge hit is not human-validated**: the judge was not checked against human labels for these results.

## Method

1. **Descriptions.** For each image, LLaVA-Med v1.5 Mistral 7B (G1) writes a description from the image plus a note, using
   the short conservative description prompt (C1). Three sources: the retrieved library note (this system), no note (image
   only), a random library note (seeded).
2. **Reader.** A fixed text-only reader, Qwen3-8B (bf16, thinking off, temperature 0, 24 new tokens), answers each
   PathVQA question for that image from the description alone, never seeing the image. Abstain mode allows "unknown";
   forced mode (yes/no only) must answer.
3. **Scores.** v2 exact match and token F1 (negation words kept; legacy scores shown beside them), and the
   LLM judge (Claude Sonnet 5, fixed prompt; it sees only the reference and the candidate answer) for
   open-ended answers: correct, partial or incorrect. Judge hit = exact v2 match, or correct or partial; abstentions
   count 0. Correct-only counts partial as 0.
4. **Intervals.** Question-weighted image-cluster bootstrap, 2,000 draws, seed 0.
5. **Protocol.** The configuration was frozen on 831 validation images (2,602 open questions). The 858 test images
   (2,751 open questions; 757 images after removing near-duplicates flagged by the audit) were run once, each step with
   its own approval. Judge spend for the test: $2.95.

## Validation (831 images)

| Configuration | Judge hit | Correct only | v2 F1 |
| --- | --- | --- | --- |
| LLaVA-Med + PathVQA-only library (Library A, frozen-rule winner) | 0.2798 [0.2561, 0.3030] | 0.1018 | 0.0982 |
| LLaVA-Med + PathVQA + ARCH library (Library B, selected for the demo) | 0.2729 [0.2496, 0.2958] | 0.0988 | 0.0961 |
| Quilt-LLaVA (G2) + PathVQA-only / + PathVQA + ARCH library | 0.2606 / 0.2525 | 0.0980 / 0.0934 | 0.0851 / 0.0825 |
| LLaVA-Med, image only | 0.0876 | 0.0234 | 0.0238 |
| LLaVA-Med + random library note | 0.0384 | 0.0100 | 0.0114 |

Retrieved minus random note (LLaVA-Med, PathVQA + ARCH library) on validation: +0.2344 [+0.2104, +0.2587].

## Test (858 images): full cohort and audit-unflagged cohort

| Source | Judge hit, full | Judge hit, unflagged | Correct only, full | v2 F1, full |
| --- | --- | --- | --- | --- |
| LLaVA-Med + retrieved note | 0.2806 [0.2583, 0.3030] | 0.2541 [0.2316, 0.2788] | 0.1047 | 0.0951 |
| LLaVA-Med, image only | 0.1101 [0.0966, 0.1244] | 0.1037 | 0.0214 | 0.0257 |
| LLaVA-Med + random library note | 0.0345 [0.0272, 0.0426] | 0.0339 | 0.0065 | 0.0067 |

Paired differences, retrieved note minus each source (full cohort):

| Versus | Judge hit | Correct only | v2 F1 |
| --- | --- | --- | --- |
| Image only | +0.1705 [+0.1478, +0.1943] | +0.0832 | +0.0694 |
| Random library note | +0.2461 [+0.2235, +0.2695] | +0.0981 | +0.0883 |

Yes/no accuracy (abstain mode): retrieved note 0.4458, image only 0.3342, random 0.3077.

## Match strength (app label)

| Band (mean cosine to the pick) | Validation hit (cuts set) | Test hit (post hoc) |
| --- | --- | --- |
| Low (< 0.811) | 7% | 12.2% [8.9, 15.6] |
| Medium (0.811 to 0.909) | about 27% | 27.9% [25.0, 31.2] |
| High (>= 0.909) | 46% | 41.8% [37.3, 46.8] |

AUC of the mean cosine for a judge hit: 0.70 validation, 0.65 test. The test check reads existing test outputs only; the
cuts were not changed after it.

## What worked, what did not

- **Retrieval helps.** LLaVA-Med with the retrieved note is far above both controls on every metric, cohort and question type.
  The random-note control shows the gain comes from the matched note, not from any note being present.
- **Stable.** Test values are close to validation (0.2729 to 0.2806).
- **Absolute scores are low.** Only 0.1047 of open answers are fully correct (v2 F1 0.0951), and 63% of the judge hits
  are partial.
- **Library choice.** The PathVQA-only library won validation under the frozen rule; the PathVQA + ARCH library was
  chosen for the demo; no claim is made that it retrieves more relevant references.

## Limitations

- The judge is not human-validated, and 225 test rows reuse cached verdicts for identical answer pairs from an earlier judge run
  (50 hits, 0 correct); see the test judge record.
- The metric scores a reader's answers from the description, a proxy; description quality was not measured directly
  (claim checker deferred).
- Captions can carry clinical history that the image cannot show, and LLaVA-Med copies it; weak captions lead to invented
  findings; LLaVA-Med is confident when wrong.
- Images from outside PathVQA and ARCH mostly score Low. The low-match rule refuses clearly non-pathology images (8 of
  9 synthetic test images) but not H&E-coloured blotches with no tissue.
- The design was made after an earlier pipeline's results on the same test images were known;
  the reference library contains ARCH, so ARCH is not unseen.

## Re-running

- `python -m pipeline.scoring --selftest` checks the scorer.
- `python -m pipeline.judge --pairs FILE.csv` counts pairs (dry run); `--paid --max-calls N` judges them with your own
  API key. Re-judging is optional and off by default.
- Generating new descriptions needs the GPU notebook; the app records each one under `data/app/runs/`.
