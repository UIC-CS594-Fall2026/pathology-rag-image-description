# Datasets

Confirmed against the official pages on 2026-11-25. Sizes are exact byte counts of the pinned files.

## PathVQA

- **Source:** Hugging Face dataset `flaviagiammarino/path-vqa`, revision `1685832883334b5bb5beaf4e4b333fdeecaa4ad9`
  (a de-duplicated mirror of the authors' release, UCSD-AI4H).
- **Licence:** MIT, as stated on the dataset card. The images come from pathology textbooks and the PEIR digital library.
- **Cite:** He et al., *PathVQA: 30000+ Questions for Medical Visual Question Answering*, arXiv:2003.10286 (2020).
- **Downloaded here:** the 7 train parquet files only (477,292,055 bytes in total), each sha256-pinned in
  [pipeline/sources.py](../pipeline/sources.py).
- **Image IDs:** md5 of the image bytes in the parquet (the file names are row indices, not image IDs). QA pairs are
  lower-cased, whitespace-collapsed and de-duplicated per image in file order.
- **Captions:** PathVQA has none. One per image is built from its open-ended answers ("open_only": yes/no answers
  dropped, leading prepositions and articles stripped, facts nested in longer facts dropped, joined by "; "), then cut
  to PLIP's 77-token limit. 2,575 of the 2,599 train images have a non-empty caption and enter the library.
- **Evaluation split:** 831 validation images and 858 test images (held out). Test images are never in the library; the
  app refuses an upload whose CONCH vector is within cosine 0.998 of any of them.

## ARCH

- **Source:** Warwick TIA Centre, https://warwick.ac.uk/fac/cross_fac/tia/data/arch
  - `books_set.zip`: https://warwick.ac.uk/fac/cross_fac/tia/data/arch/books_set.zip (5,275,751,113 bytes)
  - `pubmed_set.zip`: https://warwick.ac.uk/fac/cross_fac/tia/data/arch/pubmed_set.zip (478,791,695 bytes)
- **Licence:** CC BY-NC-SA 4.0. Research use only; commercial use is not allowed; publications must cite the paper.
  The page notes that the download differs slightly in sample count from the paper.
- **Cite:** Gamper and Rajpoot, *Multiple Instance Captioning: Learning Representations from Histopathology Textbooks
  and Articles*, CVPR 2021.
- **Used here:** every image with a non-empty caption: 4,267 from books_set and 3,309 from pubmed_set (7,576). Captions
  have whitespace collapsed and a leading panel letter ("A, ") removed, then are cut to 77 PLIP tokens.
- **Copy screen:** the 858 PathVQA test images were compared with all ARCH images (exact pixel hash, PLIP and CONCH
  similarity, pixel correlation); 0 copies were found, so no ARCH image was removed.

## The reference library (Library B)

10,151 rows = 2,575 PathVQA train + 7,576 ARCH, ordered by (corpus, image ID), row ID `corpus:image_id`. Its identity
is `rows_md5 = db8ecc45523628bb6d99f3cf9f6170d9` (md5 of the `row_id<TAB>dedup key` lines) and
`captions_md5 = 63a3724e7129fdd056098399b0296bb3`.

## What this repository distributes

| Distributed (GitHub Release `s2-bundle-v1.zip`, 87.8 MB) | Not distributed |
| --- | --- |
| `rows.tsv`: row ID, corpus, image ID, source set, md5 of each caption and of its dedup key | images |
| `plip.npy`, `conch.npy`, `qwen3vl.npy`: the library vectors (float32, rows in `rows.tsv` order) | captions |
| `test_guard_conch.npy`: CONCH vectors of the 858 test images (used only to refuse test uploads) | questions and answers |
| `MANIFEST.json`: counts, `rows_md5`, `captions_md5`, sha256 and size of every file | per-question test outputs |

`scripts/build_library.py` rebuilds images and captions from the official downloads and stops if any caption differs
from its md5. A different `transformers` version can change how the PLIP tokenizer cuts long captions; the check catches
that. Built on 2026-11-25: all 10,151 captions equal, re-encoded library images match their bundle vectors at cosine
1.0000 for all three encoders.
