# Retrieval-Augmented Pathology Image Description

This project explores whether retrieval-augmented generation (RAG) can improve descriptions of pathology images. When an image is uploaded, the system searches a library of 10,151 images from PathVQA train and ARCH (Library B). Three image encoders are used for retrieval, and their results are combined using Reciprocal Rank Fusion (RRF).

The caption of the best-matching reference image is passed to LLaVA-Med (G1) along with the uploaded image to generate a short description. The local web application displays the description, retrieved image, reference caption, and source information. It also supports keyword search across the reference captions.

The generated descriptions can contain incorrect findings. The LLM-based evaluation metric has not been validated by human experts.

## 1. Team Information

| Member | Contributions |
| --- | --- |
| Dhru Narendra Prajapati | Problem formulation, system architecture, dataset preparation, model selection, retrieval strategy, experimental design, application development, testing, evaluation, and documentation. |

During this project, I used Claude to understand technical concepts, explore application designs, and assist with implementation and debugging. Throughout the project, I retained responsibility for the research direction, experimental decisions, and interpretation of results.

More details about how I used these tools are available in [AI_USAGE.md](AI_USAGE.md).

## 2. Project Description

### Problem

Vision-language models such as LLaVA-Med can generate fluent descriptions of pathology images, but they can also introduce findings that are not present in the image. The idea behind this project is to investigate whether a caption from a visually similar reference image provides useful context and improves the generated description.

### Objectives

1. Retrieve the most relevant reference image from a captioned image library using image-to-image search.
2. Generate a short description using the uploaded image and one retrieved caption.
3. Evaluate the effect of retrieval on held-out PathVQA test images by comparing it with image-only generation and random-caption generation.
4. Build a local application that displays the retrieved evidence and rejects unsuitable inputs.

### Main Functionality

- **Describe:** Upload an image and view the LLaVA-Med description, retrieved Library image, caption, source ID, and match-strength label (Low, Medium, or High), along with the held-out hit rate for that band.
- **Input validation:** Images matching a held-out test image (CONCH cosine similarity >= 0.998) or falling below the pathology similarity threshold (Qwen top-1 cosine similarity < 0.558) are rejected before being sent to the GPU.
- **Keyword search:** Search the library captions using whole-word matching, with image thumbnails and a detailed view.
- **Run records:** Each description and keyword search is assigned a run ID. Its configuration, outputs, and metrics are saved to disk.

## 3. Datasets and System Functionalities

| Dataset | Usage in this project | Source and license |
| --- | --- | --- |
| PathVQA | 2,575 training images with open-ended answers are included in the reference library. Captions are synthesized from those answers. Another 858 test images are reserved for evaluation. | [Hugging Face](https://huggingface.co/datasets/flaviagiammarino/path-vqa) @ `16858328`, MIT according to the dataset card |
| ARCH | 7,576 captioned figures from books and PubMed form the remainder of the reference library. | [Warwick TIA](https://warwick.ac.uk/fac/cross_fac/tia/data/arch), CC BY-NC-SA 4.0, research use only |

**No dataset images or captions are redistributed.** The release bundle contains only the row IDs, computed image embeddings, test-image fingerprints, and checksums. The setup scripts download the datasets from their official sources, reconstruct the captions, and verify them against their checksums.

Dataset preparation is described in [docs/datasets.md](docs/datasets.md).

### Assumptions

- Visual similarity can help identify reference images with relevant pathology information.
- A single retrieved caption (k = 1, limited to 60 words) can provide useful context for generation.
- Captions constructed from PathVQA open-ended answers are suitable for retrieval.
- Uploaded images are microscopic or gross pathology images that are not part of the held-out test set.

### System Components

The pipeline consists of image embedding (PLIP, CONCH, and Qwen3-VL-Embedding-2B), vector storage and retrieval (Chroma and exact NumPy search in the application), rank fusion (FUSION3-v1), description generation (LLaVA-Med v1.5 Mistral 7B with a short, conservative description prompt), evaluation (v2 EM/F1 and an LLM judge), and the web application.

## 4. System Architecture

```mermaid
flowchart LR
  subgraph Laptop["Laptop (local, 127.0.0.1)"]
    UI["React page"] -->|upload| API["FastAPI backend"]
    API --> G["Test guard (CONCH vs 858 test fingerprints)"]
    API --> E1["PLIP"] & E2["CONCH"] & E3["Qwen3-VL-Embedding-2B (own venv)"]
    E1 & E2 & E3 --> S["Exact top 10 per encoder over the 10,151 library vectors"]
    S --> F["FUSION3-v1: RRF c=60, dedup-v1, k=1"]
    F --> LM["Low-match refusal and match strength"]
    LM -->|"image + one caption (60 words)"| C["Generator client: origin pinning, preflight, reply checks"]
    API --> KS["Keyword search over captions"]
  end
  subgraph GPU["GPU notebook (Vast.ai or Colab)"]
    T["Tunnel (Cloudflare or ngrok)"] --> SRV["LLaVA-Med v1.5 server: fixed prompt, greedy"]
  end
  C -->|"HTTPS + bearer token"| T
  SRV -->|description| C
  C --> API --> UI
```

### How the Pipeline Works

- **Embedding generation:** Each reference image is embedded once using PLIP (512 dimensions), CONCH (512 dimensions), and Qwen3-VL (2,048 dimensions). All vectors are unit-normalized and included in the release bundle. Uploaded images are embedded at runtime using the same three models.
- **Vector storage and retrieval:** During the experiments, vectors were stored in three Chroma HNSW collections using cosine similarity. Every Chroma top-10 result was verified against exact search. For the local application, I opted for exact NumPy search over the same 10,151 vectors, which takes under 10 ms per query. Across all 831 validation images, the application selected the same reference and note as the Chroma pipeline ([results/equivalence.json](results/equivalence.json)). Both retrieval implementations are available; the Chroma collections can be built using `python -m pipeline.chroma_store --build`.
- **Rank fusion and generation:** Reciprocal Rank Fusion combines the three top-10 lists. After repeated captions are skipped, the highest-ranked caption is truncated to 60 words and added to the fixed description prompt. The image and caption are sent to LLaVA-Med on a remote GPU through a tunnel.

For more details, see [docs/architecture.md](docs/architecture.md).

## 5. Implementation Details

| Part | Choice |
| --- | --- |
| Vector database | Chroma 1.5.9 persistent HNSW (cosine, ef_construction 800, M 64, ef_search = library size); exact NumPy search in the app |
| Embedding models | `vinid/plip` @ `67ade53d`; `MahmoodLab/CONCH` @ `f9ca9f87` (gated); `Qwen/Qwen3-VL-Embedding-2B` @ `9f2f7e71` |
| Fusion | FUSION3-v1: sum of 1/(60 + rank) over each encoder's top 10; ties to the better PLIP rank, then row ID; checked by a second implementation on every query |
| Generator | `microsoft/llava-med-v1.5-mistral-7b` @ `91bb16c1`, LLaVA-Med code `30697ca5`, transformers 4.36.2, greedy, 256 new tokens, seed 0 |
| Prompt | Short conservative prompt (C1, md5 `3bf99f50`): 2 to 3 sentences giving the image type, organ or tissue and stain, then the visible findings; a diagnosis only if the image clearly supports it; leave out anything uncertain. It replaced an earlier 3-to-5-sentence prompt (P1) after a pilot A/B on 200 validation images (judge hit +0.029 [+0.005, +0.054]) |
| Backend and UI | FastAPI + uvicorn on 127.0.0.1; React 18 + Vite (built `dist/` included) |
| Evaluation | text-only reader Qwen3-8B answers PathVQA questions from the description; v2 EM/F1; LLM judge (Claude Sonnet 5, fixed prompt) |

### Design Decisions

- Combined three image encoders rather than relying on a single model.
- Used one retrieved caption (k = 1) for description generation. In the pilot (200 validation images), k = 1 scored higher than k = 3 and k = 5 for both generators tested: judge hit 0.251 vs. 0.198 and 0.194 for LLaVA-Med, and 0.240 vs. 0.212 and 0.227 for Quilt-LLaVA (G2); see [results/pilot_k_selection.json](results/pilot_k_selection.json).
- Tested two rerankers but decided not to include either in the final pipeline.
- Selected the combined PathVQA train + ARCH library for the application demo.
- Used exact search in the local application.
- Added input validation before sending requests to the remote GPU.
- Restricted the bearer token to a single approved origin, without proxies or redirects.
- Verified response configuration, request ID, image hash, and prompt hash before displaying generated descriptions.

The reasoning behind these decisions is documented in [docs/design_decisions.md](docs/design_decisions.md).

## 6. Installation and Execution

### Requirements

Python 3.11, about 15 GB of free disk, a Hugging Face account with access to [MahmoodLab/CONCH](https://huggingface.co/MahmoodLab/CONCH), and a rented GPU with 24 GB (for example a Vast.ai RTX 3090) or a Colab L4 for the generator. A local NVIDIA GPU speeds up the encoders; on CPU, Qwen takes about 10 to 30 s per image.

### Initial Setup

Allow about 30 to 60 minutes, mostly for downloads.

```powershell
git clone <this repo> ; cd <repo>
$env:S2_DATA = "D:\s2_data"          # optional: keep the data outside the repo (recommended if it sits in OneDrive)
hf auth login                         # after CONCH access is granted
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
```

On Linux or macOS: `export S2_DATA=...; bash scripts/setup.sh`. The script creates `.venv` and `.venv-qwen`, fetches the bundle (GitHub Release asset, sha256-checked), downloads the three encoders, shows the dataset licences and asks you to accept them, downloads PathVQA train (0.5 GB) and ARCH (5.8 GB), rebuilds the reference library (about 4 minutes; every caption is checked), creates your bearer token and runs `scripts/check_setup.py`. Each step can also be run alone; see the usage line at the top of each script.

### Running the Demo

1. Rent a 24 GB GPU on Vast.ai (template PyTorch (Vast), Jupyter, 40 to 60 GB disk), upload [app/gpu/g1_vast.ipynb](app/gpu/g1_vast.ipynb), Run All, paste your token from `data/secrets/app1_g1_token.txt` into the hidden box, wait for the **READY** message in section 3 (about 10 minutes the first time). Colab alternative: [app/gpu/g1_colab.ipynb](app/gpu/g1_colab.ipynb).

2. In section 0 set `ENABLE_TUNNEL = True` (and optionally your own `NGROK_DOMAIN`), run sections 0 and 4, copy the URL.

3. On the laptop: `.venv\Scripts\python app\backend\server.py --approve-g1-origin <URL> --g1-url <URL>`

4. Open http://127.0.0.1:8600, wait for "Library ready" and "Encoders ready", upload an image, press Describe.

5. When done: notebook section 6 with `CONFIRM_STOP = True`, then **Destroy** the Vast instance (it bills until then).

### Running Without a GPU

`python app/make_token.py --standin`, `python app/backend/standin_g1.py --port 8602`, then start the server with `--g1-url http://127.0.0.1:8602`. Retrieval, refusals and keyword search are real; the description is a labelled placeholder.

### Running Tests

`python tests/test_pipeline.py` (no data needed); with setup done: `python tests/test_live_encoders.py`, `python app/tests/test_api.py`, `test_search.py`, `test_live_guard.py`, `test_binding.py`, `rehearse_g1_server.py`, `test_vast_notebook.py` (run from the repo root), and `python -m pipeline.chroma_store --build` then `--verify 1000`.

## 7. Evaluation

### Evaluation Methodology

For each held-out PathVQA image, the generator produces a description. A fixed text-only reader (Qwen3-8B) then answers the associated PathVQA questions using only that description.

Open-ended answers are evaluated using v2 exact match (EM), token F1, and an LLM judge that classifies answers as correct, partially correct, or incorrect against the reference answer.

A **judge hit** means an exact match or an answer classified as correct or partially correct. This metric is intended as a proxy for description usefulness and has not been human-validated.

The configuration was fixed using 831 validation images before running the 858 held-out test images once. Confidence intervals are calculated using 95% image-cluster bootstrap.

**Held-out test (858 images, 2,751 open questions)** ([results/test_s11b_judge.json](results/test_s11b_judge.json)):

| Reader source | Judge hit | Correct only | v2 F1 |
| --- | --- | --- | --- |
| **LLaVA-Med + retrieved caption (this system)** | **0.2806** [0.2583, 0.3030] | 0.1047 | 0.0951 |
| LLaVA-Med, image only | 0.1101 [0.0966, 0.1244] | 0.0214 | 0.0257 |
| LLaVA-Med + random library caption | 0.0345 [0.0272, 0.0426] | 0.0065 | 0.0067 |

### What Worked

Adding the retrieved caption improved the judge-hit score by 0.1705 compared with image-only generation and by 0.2461 compared with random-caption generation. The confidence intervals for these improvements remained above zero on both cohorts and for yes/no questions.

The test score (0.2806) was close to the validation score (0.2729). The match-strength labels also showed a relationship with held-out performance: judge-hit rates were 12% for Low, 28% for Medium, and 42% for High, with an AUC of 0.65. These bands were fixed on validation data and checked post hoc on the test data ([results/confidence_test_posthoc.json](results/confidence_test_posthoc.json)).

### What Did Not Work as Expected

Absolute scores remain low: the judge-hit score was 0.2806, but only 0.1047 of answers were fully correct, and v2 F1 was 0.0951. Of LLaVA-Med's judge hits, 63% were partial rather than fully correct.

Under the original fixed selection rule, the PathVQA-only library (Library A, 2,575 images) performed slightly better on validation than the combined PathVQA + ARCH library (Library B), 0.2798 vs. 0.2729. I chose the combined library for the demo, and the reported test results reflect that choice.

### Limitations

- The LLM judge has not been human-validated, and the reader-based evaluation measures answer quality rather than directly evaluating the generated descriptions. The planned claim checker was not implemented.
- The generator sometimes copies clinical history from reference captions that cannot be inferred from the uploaded image. Weak reference captions can also lead to invented findings.
- Images outside the two datasets generally receive Low match-strength labels.
- LLaVA-Med can generate confident descriptions even when they are incorrect.
- The low-match filter rejects clearly non-pathology images, but synthetic H&E-colored blotches can still pass.
- Since ARCH is included in the reference library, it should not be treated as an unseen dataset.

Further analysis is available in [docs/evaluation.md](docs/evaluation.md).

### Reproducing the Results

The retrieval pipeline can be reproduced using the setup scripts. `scripts/build_library.py` verifies every caption, and `tests/test_live_encoders.py` checks live embeddings against the release bundle.

Description generation requires the GPU notebook. The scoring implementation is in `pipeline/scoring.py`. The LLM judge can be run using `python -m pipeline.judge`; this requires paid API access and runs in dry-run mode by default.
