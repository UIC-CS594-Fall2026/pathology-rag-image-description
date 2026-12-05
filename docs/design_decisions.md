# Design decisions

Each step was planned and its decision rule fixed before its results were seen; the 858 test images were run
once, after the configuration was frozen on validation.

| Decision | Choice | Reason and evidence |
| --- | --- | --- |
| Retrieval direction | image-to-image only | the query is an image with no text; captions are used only as the retrieved note |
| Encoders | PLIP + CONCH + Qwen3-VL-Embedding-2B, fused | step 8 fused PLIP and CONCH; step 9a added Qwen3-VL as a third, general-purpose view (FUSION3-v1) |
| Fusion | reciprocal rank fusion, c 60, top 10 each, equal weights | rank-based, so the three cosine scales need no calibration; deterministic tie rule (PLIP rank, then row ID) |
| Reranking | off | a CONCH reranker (step 9) and Qwen3-VL-Reranker-2B (step 9b, pooled -0.0194 [-0.0552, +0.0148]) did not help |
| Notes per image (k) | 1, cut to 60 words | pilot (200 validation images, PathVQA-only library (Library A), rule fixed in advance: highest judge hit): k = 1 beat k = 3 and k = 5 for both generators: LLaVA-Med (G1) 0.251 vs 0.198 and 0.194; Quilt-LLaVA (G2) 0.240 vs 0.212 and 0.227. F1 fell as k grew on both libraries ([results/pilot_k_selection.json](../results/pilot_k_selection.json)); one caption also keeps the evidence visible on the page |
| Caption dedup | dedup-v1 (lowercase, collapsed whitespace) | many PathVQA images share an identical synthesised caption |
| Prompt | short conservative prompt (C1): 2 to 3 sentences (image type, organ or tissue, stain, visible findings; a diagnosis only if clearly supported; leave out anything uncertain) | replaced the earlier 3-to-5-sentence prompt (P1) after a pilot A/B judge run on 200 validation images: judge hit +0.029 [+0.005, +0.054] |
| Library | PathVQA train + ARCH (Library B, 10,151 rows) | the frozen rule picked the PathVQA-only library (Library A; validation judge hit 0.2798 vs 0.2729); the combined library was selected for the test and demo for its broader collection, and the test evaluates it as that choice |
| Generator | LLaVA-Med v1.5 Mistral 7B (G1) | beat Quilt-LLaVA v1.5 7B (G2) on validation with both libraries |
| Vector search in the app | exact NumPy | 10,151 rows: exact is fast and has no approximation; identical picks to the Chroma pipeline (results/equivalence.json) |
| Test guard | CONCH cosine >= 0.998 to any test image is refused | keeps held-out images out of the demo; the validation maximum was 0.9952 |
| Low-match refusal | Qwen top-1 < 0.558 refused before generation | validation 0.5th percentile (4 of 831 flagged); PLIP and CONCH did not separate synthetic non-pathology images |
| Match strength | mean of the three cosines, cuts 0.811 and 0.909 | cuts set on validation; checked once on test after the fact: 12%, 28%, 42% judge hit (AUC 0.65) |
| Data distribution | vectors and checksums only | dataset licences: images and captions come from their official sources and are rebuilt and checked locally |
| Generator hosting | rented GPU + tunnel, not public hosting | GitHub Pages cannot run the Python backend or a GPU; each user runs the app locally |
| Token handling | bearer token sent only to the one https tunnel origin approved at start (or a loopback stand-in); no proxies, no redirects | the token must never reach a third origin |
| Reply verification | config, request ID, image md5 and prompt md5 must match | a description is shown only if it provably came from the frozen configuration (LLaVA-Med, description prompt, this library) for this image |
| Two Python environments | main (transformers 5) and `.venv-qwen` (transformers 4.57.3) | Qwen3-VL-Embedding needs its pinned transformers; PLIP and CONCH run in the main one |
| Claim checker | not built | deferred; listed as future work |
