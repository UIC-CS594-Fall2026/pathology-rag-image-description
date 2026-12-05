# Architecture

## Components

| Component | Code | Runs on |
| --- | --- | --- |
| Setup: datasets, models, bundle, library build | [scripts/](../scripts) | laptop, once |
| Encoders: PLIP, CONCH (main venv); Qwen3-VL-Embedding-2B (own venv, worker process) | [pipeline/encoders/](../pipeline/encoders) | laptop |
| Reference library (Library B): bundle vectors, rebuilt captions, exact search | [pipeline/library.py](../pipeline/library.py) | laptop |
| Chroma store: three HNSW collections, build, query, verify | [pipeline/chroma_store.py](../pipeline/chroma_store.py) | laptop |
| Fusion: FUSION3-v1, dedup-v1, k1, 60-word note | [pipeline/fusion.py](../pipeline/fusion.py) | laptop |
| Backend API and run records | [app/backend/server.py](../app/backend/server.py) | laptop, 127.0.0.1:8600 |
| Generator client (G1 client): origin pinning, preflight, reply verification | [app/backend/g1_client.py](../app/backend/g1_client.py) | laptop |
| Keyword search | [app/backend/caption_search.py](../app/backend/caption_search.py) | laptop |
| Web page | [app/frontend/](../app/frontend) (built `dist/` served by the backend) | browser |
| Generator server: LLaVA-Med (G1) with the frozen runtime and description prompt (C1) | [app/gpu/](../app/gpu), [pipeline/generation/](../pipeline/generation) | rented GPU or Colab Pro |
| Scoring and judge | [pipeline/scoring.py](../pipeline/scoring.py), [pipeline/judge.py](../pipeline/judge.py) | anywhere |

## One Describe, step by step

1. The page sends the upload (JPEG, PNG, TIFF, BMP or WEBP, at most 20 MB) to `POST /api/describe`. The backend gives it
   a run ID and saves it under `data/app/uploads/<run_id>/`.
2. PLIP and CONCH encode the file in process; the Qwen worker encodes it in `.venv-qwen`. Each vector must be finite
   and unit length.
3. **Test guard:** if the CONCH vector is within cosine 0.998 of any of the 858 test fingerprints, the upload is deleted
   and refused (validation maximum was 0.9952).
4. **Search:** for each encoder, cosine to all 10,151 library vectors, top 10 by (-round(cosine, 6), row ID).
5. **Fusion:** RRF score sum of 1/(60 + rank); ties go to the better PLIP rank, then row ID. A second implementation
   recomputes the order and must agree. Walk the fused list, skip a caption already taken (dedup-v1), take the first
   one, cut to 60 words.
6. **Low-match refusal:** if the Qwen top-1 cosine is below 0.558 (validation 0.5th percentile), the upload is refused
   as "not a pathology specimen image"; nothing goes to the GPU.
7. **Match strength:** the mean of the three cosines to the picked image: Low below 0.811, Medium below 0.909, High
   above. Each band shows its held-out test judge hit (12%, 28%, 42%).
8. **Generation:** the generator client preflights the connected server (ready, live, the complete frozen configuration), then
   sends the original upload bytes and the note with the bearer token, only to the origin approved at backend start.
   No proxies, no redirects. The reply is accepted only if its config, request ID, image md5 and prompt md5 match.
9. The run record (config, retrieval lists, metrics, LLaVA-Med reply) is written to `data/app/runs/<run_id>.json` and the
   page shows the description, the retrieved image, its caption and source ID, and the match band.

## Why the generator runs remotely

LLaVA-Med 7B needs about 16 GB of GPU memory. The laptop keeps retrieval, refusals and all records; the GPU notebook
only turns (image, note) into a description. `localhost` on the GPU machine is not reachable from the laptop, so the
notebook opens a tunnel (Cloudflare quick tunnel, or ngrok with your own static domain). Everything sent through it is
listed in the notebook; the tunnel provider can technically see it, and without the token the server answers 401.

## Vector storage

The research pipeline retrieved through Chroma (persistent, HNSW, cosine, `ef_construction` 800, `max_neighbors` 64,
`ef_search` equal to the library size, top 64 re-sorted by (-round(cosine, 6), row ID), first 10 kept) and checked every
list against exact search. With 10,151 rows, exact NumPy search is fast (under 10 ms for all three encoders) and has no
approximation, so the app uses it. On the 831 validation images the app's exact search and this repo's Chroma
collections both reproduce every recorded pick and note; 4 of 2,493 top 10 lists differ only by order between items
whose cosines are within 1e-6 ([results/equivalence.json](../results/equivalence.json)).
