"""Official dataset sources, licences and checksums (confirmed 2026-11-25), and the release bundle location."""

PATHVQA = {
    "name": "PathVQA (Hugging Face mirror of the authors' release)",
    "repo": "flaviagiammarino/path-vqa", "revision": "1685832883334b5bb5beaf4e4b333fdeecaa4ad9",
    "page": "https://huggingface.co/datasets/flaviagiammarino/path-vqa",
    "licence": "MIT, as stated on the dataset card (images come from pathology textbooks and the PEIR library)",
    "citation": "He et al., PathVQA: 30000+ Questions for Medical Visual Question Answering, arXiv:2003.10286 (2020)",
    "files": {  # train split only: Library B uses PathVQA train images; sha256 equals the Hugging Face LFS etag
        "data/train-00000-of-00007-f2d0e9ef9f022d38.parquet": ("fa75b76f6498a22223f2fe081529cb835042047259519e509f46c91d49731c1b", 42779735),
        "data/train-00001-of-00007-47d8e0220bf6c933.parquet": ("5c6ed7602cc83a5a992e7da699b2b269b873779515cd84d35ee58e104858221d", 81047201),
        "data/train-00002-of-00007-7fb5037c4c5da7be.parquet": ("ceda7a0f84de7271821ce62a05106f2655990e8737557a623426030e78f98acc", 104271162),
        "data/train-00003-of-00007-74b9b7b81cc55f90.parquet": ("d252ad1ad205df77a72b64c99f34e30f1992c5a3f0212ec8c738ad9a4701467e", 89988001),
        "data/train-00004-of-00007-77eea90af4a55dce.parquet": ("900989f212e1efb3f0c93f48307d547fb01caa19c8a8129028de53cafdff31f3", 46128500),
        "data/train-00005-of-00007-5332ec423be520bd.parquet": ("72c19236d378815270cb0fd55d8a1a9be74a3a032048e8090f563662265f30b4", 55813048),
        "data/train-00006-of-00007-637a58c700b604af.parquet": ("3e171b2cbc3b6bc07152f59e41e7a05e2d43fd2949e6c92bddacbeecdd75127b", 57264408),
    },
}
ARCH = {
    "name": "ARCH (Gamper and Rajpoot, CVPR 2021), Warwick TIA Centre",
    "page": "https://warwick.ac.uk/fac/cross_fac/tia/data/arch",
    "licence": "CC BY-NC-SA 4.0; research use only, commercial use not allowed; cite the paper",
    "citation": "Gamper and Rajpoot, Multiple Instance Captioning: Learning Representations from Histopathology "
                "Textbooks and Articles, CVPR 2021",
    "files": {
        "books_set.zip": ("https://warwick.ac.uk/fac/cross_fac/tia/data/arch/books_set.zip",
                          "0c2db5703a92be733251ee5c67ff80cb20cf0f06a75b6cf0ed1ad15d38a741ff", 5275751113),
        "pubmed_set.zip": ("https://warwick.ac.uk/fac/cross_fac/tia/data/arch/pubmed_set.zip",
                           "36d5c951892cc0993e9ef134b659be404c5d5cbc37c2ed3f68a926f28893e8d9", 478791695),
    },
}
# GitHub Release v1.0 asset; fetch_bundle.py checks size and sha256 before unpacking
BUNDLE = {"file": "s2-bundle-v1.zip",
          "url": "https://github.com/UIC-CS594-Fall2026/pathology-rag-image-description/releases/download/v1.0/s2-bundle-v1.zip",
          "sha256": "41b2d6fa6d95d523e0b6e0a82a475aec16a7d0b1824a95308803afcff7aaefc8", "bytes": 87782945}
