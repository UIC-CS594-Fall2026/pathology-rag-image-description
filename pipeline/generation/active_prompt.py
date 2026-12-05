"""Active description prompt for future runs: C1, adopted at Step 10 (2026-11-21; system2/PROMPT_ADOPTION.md).
prompts.py (P1, historical) and prompts_step10.py (C1, frozen) stay byte-identical; past runs resolve by their own id.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prompts as P  # noqa: E402
import prompts_step10 as P10  # noqa: E402

ACTIVE_PROMPT = "C1"
ACTIVE_PROMPT_MD5 = "3bf99f50a7e7123d6c0fd9a2629632ce"
READER_MODEL = "Qwen/Qwen3-8B"  # unchanged; text-only reader
ADOPTION = {"step": "10", "judge_run": "prompt10-judge-ab-v1-20261121T014143",
            "record": "system2/reports/prompt10/prompt10_judge_ab_v1.json", "record_md5": "0b0f3adf4d1d5b3db475b994467fa093",
            "doc": "system2/PROMPT_ADOPTION.md", "date": "2026-11-21"}
BODIES = {**P.GENERATOR, "C1": P10.GEN_C1}  # P1 and P2 as defined in prompts.py, plus C1


def body(prompt_id=None):
    """Instruction body; None means the active prompt."""
    return BODIES[prompt_id or ACTIVE_PROMPT]


def generator_prompt(notes=(), prompt_id=None):
    """Full generator prompt; None means the active prompt. Historical runs pass their own id (e.g. "P1")."""
    pid = prompt_id or ACTIVE_PROMPT
    return P10.c1_prompt(notes) if pid == "C1" else P.generator_prompt(pid, notes)
