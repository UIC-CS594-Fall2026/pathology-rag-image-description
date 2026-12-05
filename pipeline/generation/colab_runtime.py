"""Colab runtime benchmark on the 16-train-image bundle. One generator per fresh runtime (both repos ship 'llava').

Colab, generator G1:  !git clone https://github.com/microsoft/LLaVA-Med && cd LLaVA-Med && git checkout 30697ca50b5c29a8e955c99330b259776aef27b9 && pip install -e .
                      !python colab_runtime.py --stage generator --model G1
Colab, generator G2:  !git clone https://github.com/aldraus/quilt-llava && cd quilt-llava && git checkout 7e70fc39f792ac55de010eb37bff0a6d6f491c13 && pip install -e .
                      !python colab_runtime.py --stage generator --model G2
Colab, reader:        !pip install vllm   (optional; falls back to transformers)
                      !python colab_runtime.py --stage reader
Use colab_benchmark.ipynb, which installs with --no-deps (COLAB_RUN.md). v4 (grid-v4): 256-token cap and stop reason per
output; replies carry the original q_index; reader runs the abstain mode on every question and the forced mode on yes/no questions, for each generator
description plus the image's own caption (REF) and an empty description (NONE).

Pilot (pilot_bundle_v1, resumable; colab_pilot.ipynb, COLAB_RUN.md):
    python colab_runtime.py --stage pilot-generator --model G1 --bundle /content/pilot --out <Drive>/pilot_v1
    python colab_runtime.py --stage pilot-reader --bundle /content/pilot --out <Drive>/pilot_v1
Each output is appended to a JSONL on Drive; a restart re-validates the identity and every record, then skips done
keys. --backend standin replaces the models for local dry runs only. Stage 1b (pilot_bundle_v1b) uses the same stages;
its meta sets fixed_sources to [] so the reader skips the baselines already read in stage 1a.
Step 8 (fusion bundles, opt-in per bundle): gen_inputs items may name "aliases" (logical set -> set with a byte-identical
prompt), generated once and expanded to complete logical rows; meta "reader_dedup" answers each identical (description,
question, mode) once. Every session logs its environment (GPU, driver, CUDA, cuDNN, Python, packages, precision flags).
"""

import argparse
import collections
import datetime
import hashlib
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]  # bundle: prompts.py beside this file; repo: system2/prompts.py
from prompts import GEN_SETTINGS  # noqa: E402

MODELS = {
    # decode contracts mirror each pinned llava/eval/model_vqa.py (LLaVA-Med line 81; quilt-llava lines 77 to 84)
    "G1": {"repo": "microsoft/llava-med-v1.5-mistral-7b", "revision": "91bb16c122001ddc9cf1fd36ce1dae09448943a2",
           "name": "llava-med-v1.5-mistral-7b", "conv": "mistral_instruct", "image": "process_images",
           "decode": "generated_only", "strip_stop": False},
    "G2": {"repo": "wisdomik/Quilt-Llava-v1.5-7b", "revision": "1bdf5f8b75fb26acc80b08aba7f1979e8e9b12bd",
           "name": "quilt-llava-v1.5-7b", "conv": "vicuna_v1", "image": "preprocess",
           "decode": "prompt_plus_generated", "strip_stop": True},
}
READER = {"repo": "Qwen/Qwen3-8B", "revision": "b968826d9c46dd6066d109eabc6255188de91218"}
# v3: memory-only cap so the KV cache fits a 24 GB GPU; reader inputs are under ~1k tokens, longer ones raise in vLLM
READER_ENGINE = {"max_model_len": 4096}
GEN = {"do_sample": False, "num_beams": 1, "max_new_tokens": GEN_SETTINGS["max_new_tokens"], "use_cache": True}


def new_tokens(output_ids, input_ids, contract):
    """Generated token ids for one sequence; output_ids and input_ids are plain int lists."""
    if contract == "generated_only":
        return list(output_ids)
    if contract == "prompt_plus_generated":
        n = len(input_ids)
        diff = sum(a != b for a, b in zip(output_ids[:n], input_ids)) + max(0, n - len(output_ids))
        if diff:
            raise ValueError(f"{diff} leading output ids differ from the prompt; contract violated")
        return list(output_ids[n:])
    raise ValueError(f"unknown decode contract {contract}")


def stop_reason(new, eos_id, cap):
    """eos: the model ended; cap: cut at max_new_tokens without an end token; other: neither. eos_id: int or list."""
    ids = eos_id if isinstance(eos_id, (list, tuple)) else [eos_id]
    if any(i is not None and i in new for i in ids):
        return "eos"
    return "cap" if len(new) >= cap else "other"


def selftest():
    assert GEN["max_new_tokens"] == 256 and stop_reason([5, 2], 2, 256) == "eos"
    assert stop_reason(list(range(3, 259)), 2, 256) == "cap" and stop_reason([5, 6], 2, 256) == "other"
    assert stop_reason([5, 32000], 2, 256) == "other" and stop_reason([5, 32000], [2, 32000], 256) == "eos"
    prompt, gen = list(range(1000, 1100)), list(range(150))
    assert new_tokens(gen, prompt, "generated_only") == gen  # 100-token prompt, 150 generated: keep all 150
    assert new_tokens(prompt + gen, prompt, "prompt_plus_generated") == gen
    assert new_tokens(gen[:3], prompt, "generated_only") == gen[:3]
    for bad in (gen, prompt[:50]):
        try:
            new_tokens(bad, prompt, "prompt_plus_generated")
            raise AssertionError("prefix mismatch accepted")
        except ValueError:
            pass
    store_selftest()
    print("colab_runtime selftest: ok (long generated-only output kept whole; prompt prefix enforced; end-token lists; "
          "pilot store: torn line recovered, identity, duplicate, extra, foreign and bad records rejected)")


def env():
    import torch
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    pkgs = subprocess.run(["pip", "freeze"], capture_output=True, text=True).stdout
    keep = [p for p in pkgs.splitlines() if p.split("==")[0].lower() in {"torch", "transformers", "vllm", "accelerate", "llava"}]
    return {"gpu": gpu, "packages": keep}


def env_full():
    """Session environment for the step 8 records; read only, changes no setting. Missing items are recorded as errors."""
    import platform
    out = {"python": platform.python_version(), "platform": platform.platform(),
           "colab_release_tag": os.environ.get("COLAB_RELEASE_TAG")}
    probes = {
        "nvidia_smi": lambda: subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,compute_cap",
                                              "--format=csv,noheader"], capture_output=True, text=True).stdout.strip(),
        "os_release": lambda: next((x.split("=", 1)[1].strip().strip('"') for x in open("/etc/os-release")
                                    if x.startswith("PRETTY_NAME=")), None),
        "torch": lambda: torch_info(),
        "pip_freeze": lambda: subprocess.run(["pip", "freeze"], capture_output=True, text=True).stdout.splitlines()}
    for k, f in probes.items():
        try:
            out[k] = f()
        except Exception as e:  # noqa: BLE001 (an environment probe must never stop a run)
            out[k] = f"unavailable: {type(e).__name__}: {e}"
    if isinstance(out.get("pip_freeze"), list):
        out["pip_freeze_md5"] = md5_text("\n".join(out["pip_freeze"]))
    return out


def torch_info():
    import torch
    b = torch.backends
    return {"version": torch.__version__, "cuda": torch.version.cuda, "cudnn": b.cudnn.version(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
            "capability": list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None,
            "matmul_allow_tf32": b.cuda.matmul.allow_tf32, "cudnn_allow_tf32": b.cudnn.allow_tf32,
            "cudnn_benchmark": b.cudnn.benchmark, "cudnn_deterministic": b.cudnn.deterministic,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "sdp_enabled": {"flash": b.cuda.flash_sdp_enabled(), "mem_efficient": b.cuda.mem_efficient_sdp_enabled(),
                            "math": b.cuda.math_sdp_enabled()}}


def as_ids(x):
    """An end-token setting (None, int or list) as a sorted list of ints."""
    return sorted({int(i) for i in (x if isinstance(x, (list, tuple)) else [x]) if i is not None})


class LlavaBackend:
    """One pinned generator; describe() is the only generation path for both the bench and the pilot."""

    def __init__(self, model_key):
        self.key, self.m, self._img = model_key, MODELS[model_key], (None, None)

    def load(self):
        import torch
        from huggingface_hub import snapshot_download
        from llava.model.builder import load_pretrained_model
        t0 = time.time()
        path = snapshot_download(self.m["repo"], revision=self.m["revision"])
        self.tok, self.model, self.proc, _ = load_pretrained_model(path, None, self.m["name"])
        load_s = time.time() - t0
        torch.cuda.reset_peak_memory_stats()
        gc = getattr(self.model, "generation_config", None)
        # generate() gets no eos kwarg, so it stops on generation_config.eos_token_id
        self.end_ids = {"tokenizer_eos": as_ids(self.tok.eos_token_id),
                        "generation_config_eos": as_ids(getattr(gc, "eos_token_id", None)),
                        "model_config_eos": as_ids(getattr(self.model.config, "eos_token_id", None)),
                        "generation_config_pad": as_ids(getattr(gc, "pad_token_id", None))}
        self.end_ids["effective"] = self.end_ids["generation_config_eos"] or self.end_ids["tokenizer_eos"]
        p = next(self.model.parameters())
        model_settings = {"weights_dtype": str(p.dtype), "image_tensor_dtype": "float16 (.half())", "device": str(p.device),
                          "attn_implementation": getattr(self.model.config, "_attn_implementation", None),
                          "use_cache": GEN["use_cache"]}
        return {"load_seconds": load_s, "end_token_ids": self.end_ids, "model_settings": model_settings}

    def image(self, file):
        from llava.mm_utils import process_images
        from PIL import Image
        if self._img[0] != file:
            img = Image.open(file).convert("RGB")
            if self.m["image"] == "process_images":
                x = process_images([img], self.proc, self.model.config)[0].unsqueeze(0).half().cuda()
            else:
                x = self.proc.preprocess(img, return_tensors="pt")["pixel_values"][0].unsqueeze(0).half().cuda()
            self._img = (file, x)
        return self._img[1]

    def describe(self, file, text):
        import torch
        from llava.constants import DEFAULT_IM_END_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
        from llava.conversation import SeparatorStyle, conv_templates
        from llava.mm_utils import tokenizer_image_token
        m, tok, model, x = self.m, self.tok, self.model, self.image(file)
        qs = (DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN if model.config.mm_use_im_start_end
              else DEFAULT_IMAGE_TOKEN) + "\n" + text
        conv = conv_templates[m["conv"]].copy()
        conv.append_message(conv.roles[0], qs)
        conv.append_message(conv.roles[1], None)
        ids = tokenizer_image_token(conv.get_prompt(), tok, IMAGE_TOKEN_INDEX, return_tensors="pt").unsqueeze(0).cuda()
        stop = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
        torch.cuda.synchronize()
        s = time.time()
        with torch.inference_mode():
            gen = model.generate(ids, images=x, **GEN)
        torch.cuda.synchronize()
        secs = time.time() - s
        new = new_tokens(gen[0].tolist(), ids[0].tolist(), m["decode"])
        text_out = tok.decode(new, skip_special_tokens=True).strip()
        if m["strip_stop"] and text_out.endswith(stop):
            text_out = text_out[:-len(stop)].strip()
        return {"new": new, "text": text_out, "seconds": secs, "tokenizer_eos": tok.eos_token_id}

    def peak_gpu_gb(self):
        import torch
        return torch.cuda.max_memory_allocated() / 1e9


def generator(model_key, data):
    be = LlavaBackend(model_key)
    load_s, m = be.load()["load_seconds"], be.m
    outs, times, hit_cap = [], [], 0
    for item in data["items"]:
        for key, text in item["prompts"].items():
            r = be.describe(item["file"], text)
            new, text_out = r["new"], r["text"]
            times.append(r["seconds"])
            why = stop_reason(new, r["tokenizer_eos"], GEN["max_new_tokens"])
            hit_cap += int(why == "cap")
            outs.append({"image_id": item["image_id"], "set": key, "tokens": len(new), "stop": why,
                         "seconds": times[-1], "description": text_out, "bundle_version": data["meta"]["bundle_version"]})
    rec = {"stage": "generator", "model": m, "settings": GEN, "load_seconds": load_s, "calls": len(times),
           "seconds_per_request": {"p50": sorted(times)[len(times) // 2], "p95": sorted(times)[int(0.95 * (len(times) - 1))], "mean": sum(times) / len(times)}, "batch_size": 1,
           "share_hit_max_new_tokens": hit_cap / len(times),
           "stop_reasons": {r: sum(o["stop"] == r for o in outs) for r in ("eos", "cap", "other")},
           "mean_output_tokens": sum(o["tokens"] for o in outs) / len(outs),
           "peak_gpu_gb": be.peak_gpu_gb(), "env": env()}
    return rec, outs


def reader_messages(description, question, mode):
    from prompts import READER_MODES, READER_SYSTEM
    return [{"role": "system", "content": READER_SYSTEM},
            {"role": "user", "content": READER_MODES[mode].format(description=description, question=question)}]


def reader(data):
    from prompts import NO_DESCRIPTION, READER_MODES, digests
    version, descs = data["meta"]["bundle_version"], {}
    for g in ("G1", "G2"):
        f = f"descriptions_{g}.json"
        if not os.path.exists(f):
            raise SystemExit(f"run stage {g} first ({f} missing)")
        for o in json.load(open(f)):
            if o.get("bundle_version") != version:
                raise SystemExit(f"{f} is from bundle {o.get('bundle_version')}, not {version}")
            descs[(g, o["image_id"], o["set"])] = o["description"]
    for it in data["items"]:  # reader checks: the image's own caption (ceiling) and no description (floor)
        descs[("REF", it["image_id"], "caption")] = it["caption"]
        descs[("NONE", it["image_id"], "empty")] = NO_DESCRIPTION
    qs = {it["image_id"]: it["questions"] for it in data["items"]}
    jobs = [(k, q, mode) for k in descs for q in qs[k[1]] for mode in READER_MODES if mode == "abstain" or q["yes_no"]]
    msgs = [reader_messages(descs[k], q["q"], mode) for k, q, mode in jobs]
    t0 = time.time()
    try:
        from vllm import LLM, SamplingParams
        llm = LLM(READER["repo"], revision=READER["revision"], seed=0, **READER_ENGINE)
        load_s = time.time() - t0
        s = time.time()
        res = llm.chat(msgs, SamplingParams(temperature=0, max_tokens=24),
                       chat_template_kwargs={"enable_thinking": False})
        replies, backend = [r.outputs[0].text for r in res], "vllm"
    except ImportError:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(READER["repo"], revision=READER["revision"], padding_side="left")
        model = AutoModelForCausalLM.from_pretrained(READER["repo"], revision=READER["revision"],
                                                     torch_dtype=torch.bfloat16, device_map="cuda")
        load_s = time.time() - t0
        s, replies, backend = time.time(), [], "transformers"
        for b in range(0, len(msgs), 32):
            texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                     for m in msgs[b:b + 32]]
            enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
            out = model.generate(**enc, do_sample=False, max_new_tokens=24)
            replies += [tok.decode(new_tokens(o.tolist(), i.tolist(), "prompt_plus_generated"), skip_special_tokens=True)
                        for o, i in zip(out, enc.input_ids)]  # HF decoder-only generate returns prompt plus new tokens
    secs = time.time() - s
    def first(r):
        w = r.strip().lower().split()
        w = w[1:] if w[:1] == ["answer:"] else w
        return w[0].strip(".,;:") if w else ""
    by_mode = {}
    for mode in READER_MODES:
        rs = [r for (k, q, m), r in zip(jobs, replies) if m == mode]
        yn = [first(r) for (k, q, m), r in zip(jobs, replies) if m == mode and q["yes_no"]]
        by_mode[mode] = {"calls": len(rs), "yes_no_valid_share": sum(w in ("yes", "no") for w in yn) / max(1, len(yn)),
                         "unknown_share": sum(first(r) == "unknown" for r in rs) / max(1, len(rs))}
    p = digests()
    rec = {"stage": "reader", "model": READER, "engine": READER_ENGINE if backend == "vllm" else {}, "backend": backend,
           "load_seconds": load_s, "calls": len(jobs), "calls_per_second": len(jobs) / secs,
           "prompt_md5": {"abstain": p["reader"], "forced": p["reader_forced"]}, "modes": by_mode,
           "unknown_share": by_mode["abstain"]["unknown_share"], "env": env()}
    return rec, [{"key": list(k), "mode": m, "prompt_md5": rec["prompt_md5"][m], "q_index": q["q_index"], "q": q["q"], "reply": r}
                 for (k, q, m), r in zip(jobs, replies)]


# ---------------------------------------------------------------- pilot: resumable, validated, append-only

STOPS = ("eos", "cap", "other")
END_KEEP = 4  # last returned token ids kept per output
READER_CHUNK = 4096  # reader jobs per vLLM call; each finished chunk is appended before the next starts
FIXED_SOURCES = (("REF", "caption"), ("NONE", "empty"), ("S1", "frozen"))
INTERRUPTED = 3  # exit code of a simulated interruption (stand-in dry runs only)


def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def md5_text(s):
    return hashlib.md5(s.encode("utf-8")).hexdigest()


def atomic_json(path, obj):
    with open(path + ".tmp", "w", encoding="utf-8") as h:
        json.dump(obj, h, indent=2, sort_keys=True)
    os.replace(path + ".tmp", path)


def load_pilot(bundle):
    """Meta, generator inputs, reader inputs; every listed file must match its md5 in bundle_meta.json."""
    mpath = os.path.join(bundle, "bundle_meta.json")
    meta = json.load(open(mpath, encoding="utf-8"))
    bad = [f for f, h in meta["files_md5"].items()
           if not os.path.exists(os.path.join(bundle, f)) or md5_file(os.path.join(bundle, f)) != h]
    if bad:
        raise SystemExit(f"{len(bad)} bundle files missing or changed, e.g. {bad[:3]}")
    meta["_md5"] = md5_file(mpath)
    gen = json.load(open(os.path.join(bundle, "gen_inputs.json"), encoding="utf-8"))
    rdr = json.load(open(os.path.join(bundle, "reader_inputs.json"), encoding="utf-8"))
    return meta, gen, rdr


def require_runtime(meta):
    if md5_file(os.path.abspath(__file__)) != meta["files_md5"]["colab_runtime.py"]:
        raise SystemExit("this colab_runtime.py is not the bundle's copy; run the one inside the unpacked bundle")


def pilot_identity(meta, stage, model_key=None, backend="real"):
    """Everything an output depends on; a resumed run must match it exactly."""
    ident = {"bundle_version": meta["bundle_version"], "bundle_meta_md5": meta["_md5"], "stage": stage,
             "backend": backend, "runtime_md5": meta["files_md5"]["colab_runtime.py"],
             "prompts_py_md5": meta["files_md5"]["prompts.py"], "prompt_md5": meta["prompt_md5"]}
    if stage == "generator":
        ident.update(model=model_key, model_spec=MODELS[model_key], settings=GEN, end_keep=END_KEEP)
    else:
        ident.update(model="reader", model_spec=READER, engine=READER_ENGINE, chunk=READER_CHUNK,
                     sampling={"temperature": 0, "max_tokens": 24, "seed": 0, "enable_thinking": False},
                     generator_ids={g: pilot_identity(meta, "generator", g, backend)["id"] for g in MODELS})
        if meta.get("reader_dedup"):
            ident["reader_dedup"] = "one call per identical (description, question, mode); replies copied to every logical row"
    ident["id"] = md5_text(json.dumps(ident, sort_keys=True))[:12]
    return ident


class JsonlStore:
    """Append-only JSONL of finished outputs plus an identity file; load() rejects anything it cannot vouch for."""

    def __init__(self, path, ident, want, keyfn, check):
        self.path, self.ident, self.want, self.keyfn, self.check = path, ident, want, keyfn, check
        self.id_path = path[:-len(".jsonl")] + ".identity.json"

    def open(self):
        if os.path.exists(self.id_path):
            old = json.load(open(self.id_path, encoding="utf-8"))
            if old != self.ident:
                diff = sorted(k for k in set(old) | set(self.ident) if old.get(k) != self.ident.get(k))
                raise SystemExit(f"{self.id_path}: configuration identity differs in {diff}; outputs not reused")
        elif os.path.exists(self.path):
            raise SystemExit(f"{self.path} exists without {self.id_path}; unidentified outputs are not reused")
        else:
            os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
            atomic_json(self.id_path, self.ident)

    def load(self, recover=False):
        """Validated records by key. An unterminated last line is moved aside if recover is set, else rejected."""
        if not os.path.exists(self.path):
            return {}
        raw = open(self.path, "rb").read()
        cut = raw.rfind(b"\n") + 1
        if cut < len(raw):
            if not recover:
                raise SystemExit(f"{self.path}: unterminated last line ({len(raw) - cut} bytes)")
            side = f"{self.path}.torn-{datetime.datetime.now():%Y%m%dT%H%M%S%f}"
            with open(side, "wb") as h:
                h.write(raw[cut:])
            with open(self.path, "r+b") as h:
                h.truncate(cut)
            print(f"recovered: moved an unterminated {len(raw) - cut}-byte last line to {side}; it will be redone")
            raw = raw[:cut]
        done = {}
        for n, line in enumerate(raw.decode("utf-8").split("\n")[:-1], 1):
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                raise SystemExit(f"{self.path} line {n}: not valid JSON")
            if not isinstance(rec, dict) or rec.get("identity_id") != self.ident["id"]:
                raise SystemExit(f"{self.path} line {n}: identity differs from {self.ident['id']}")
            key = self.keyfn(rec)
            if key not in self.want:
                raise SystemExit(f"{self.path} line {n}: unexpected key {key}")
            if key in done:
                raise SystemExit(f"{self.path} line {n}: duplicate key {key}")
            err = self.check(rec, key)
            if err:
                raise SystemExit(f"{self.path} line {n}: {err}")
            done[key] = rec
        return done

    def append(self, recs):
        data = "".join(json.dumps(r, sort_keys=True) + "\n" for r in recs)
        with open(self.path, "a", encoding="utf-8") as h:
            h.write(data)
            h.flush()
            os.fsync(h.fileno())


def alias_map(gen):
    """{(image, logical set): (image, generated set)} from items' "aliases"; only byte-identical prompts may share an output."""
    out = {}
    for it in gen["items"]:
        al, pr = it.get("aliases", {}), it["prompts"]
        for a, c in al.items():
            if a == c or a not in pr or c not in pr or c in al or pr[a] != pr[c]:
                raise SystemExit(f"{it['image_id']}: alias {a} -> {c} is not a byte-identical prompt of a generated set")
            out[(it["image_id"], a)] = (it["image_id"], c)
    return out


def gen_store(out, meta, gen, model_key, backend):
    prompts = {(it["image_id"], s): t for it in gen["items"] for s, t in it["prompts"].items()}
    amap = alias_map(gen)
    cap = GEN["max_new_tokens"]

    def check(r, key):
        if r.get("model") != model_key:
            return f"model {r.get('model')} in the {model_key} file"
        if r.get("bundle_version") != meta["bundle_version"] or r.get("prompt_md5") != md5_text(prompts[key]):
            return "bundle version or prompt md5 differs from the bundle"
        if not isinstance(r.get("description"), str) or r.get("stop") not in STOPS or r.get("stop_effective") not in STOPS:
            return "description, stop or stop_effective invalid"
        t, e = r.get("tokens"), r.get("end_ids")
        if not isinstance(t, int) or not 0 <= t <= cap or not isinstance(e, list) or len(e) != min(END_KEEP, t) \
                or not all(isinstance(i, int) for i in e):
            return "tokens or end_ids invalid"
        return None
    ident = pilot_identity(meta, "generator", model_key, backend)
    return JsonlStore(os.path.join(out, f"gen_{model_key}.jsonl"), ident, set(prompts) - set(amap),
                      lambda r: (r.get("image_id"), r.get("set")), check), prompts


def reader_jobs(rdr, descs):
    """Every (source, image, set, q_index, mode) the pilot reader answers, with its description and question."""
    qs = {it["image_id"]: it["questions"] for it in rdr["items"]}
    return {(src, img, st, q["q_index"], m): (descs[(src, img, st)], q["q"], m)
            for (src, img, st) in descs for q in qs[img] for m in ("abstain", "forced") if m == "abstain" or q["yes_no"]}


def request_id(job):
    """One reader request: identical description, question and mode give the same id (reader_dedup bundles)."""
    d, q, m = job
    return md5_text(json.dumps([md5_text(d), q, m]))[:16]


def request_groups(jobs):
    groups = {}
    for k in sorted(jobs):
        groups.setdefault(request_id(jobs[k]), []).append(k)
    return groups


def reader_store(out, meta, rdr, descs, backend):
    jobs = reader_jobs(rdr, descs)
    pm = {"abstain": meta["prompt_md5"]["reader"], "forced": meta["prompt_md5"]["reader_forced"]}
    dedup = bool(meta.get("reader_dedup"))

    def check(r, key):
        d, q, m = jobs[key]
        if r.get("prompt_md5") != pm[m] or r.get("q") != q or r.get("desc_md5") != md5_text(d):
            return "prompt md5, question text or description md5 differs"
        if dedup and r.get("request") != request_id(jobs[key]):
            return "request id differs"
        return None if isinstance(r.get("reply"), str) else "reply is not text"
    ident = pilot_identity(meta, "reader", None, backend)
    key = lambda r: (*r.get("key", [None] * 3), r.get("q_index"), r.get("mode"))  # noqa: E731
    return JsonlStore(os.path.join(out, "reader.jsonl"), ident, set(jobs), key, check), jobs, pm


def fixed_sources(meta):
    """Reader baselines named by the bundle; pilot_v1 predates the field and reads all three."""
    return [tuple(s) for s in meta.get("fixed_sources", FIXED_SOURCES)]


def pilot_descriptions(out, meta, gen, rdr, backend):
    """Generator sets plus the bundle's fixed baselines; both generator files must be complete under the current identity."""
    from prompts import NO_DESCRIPTION
    descs = {}
    for g in MODELS:
        store, _ = gen_store(out, meta, gen, g, backend)
        if not os.path.exists(store.id_path):
            raise SystemExit(f"no {g} outputs in {out}; run pilot-generator --model {g} first")
        store.open()
        done = store.load()
        if set(done) != store.want:
            raise SystemExit(f"{g}: {len(done)} of {len(store.want)} outputs; finish pilot-generator --model {g} first")
        descs.update({(g, img, s): r["description"] for (img, s), r in done.items()})
        descs.update({(g, img, a): done[c]["description"] for (img, a), c in alias_map(gen).items()})
    text = {("REF", "caption"): "ref_text", ("NONE", "empty"): None, ("S1", "frozen"): "s1_text"}
    for it in rdr["items"]:
        descs.update({(a, it["image_id"], b): it[text[(a, b)]] if text[(a, b)] else NO_DESCRIPTION
                      for a, b in fixed_sources(meta)})
    return descs


def log_event(out, tag, rec):
    with open(os.path.join(out, f"events_{tag}.jsonl"), "a", encoding="utf-8") as h:
        h.write(json.dumps({"time": datetime.datetime.now().isoformat(timespec="seconds"), **rec}) + "\n")
        h.flush()
        os.fsync(h.fileno())


def events(out, tag):
    """Session log (informational): a torn line from an interruption is skipped, never fatal."""
    path = os.path.join(out, f"events_{tag}.jsonl")
    rows = []
    for x in open(path, encoding="utf-8") if os.path.exists(path) else []:
        try:
            rows.append(json.loads(x))
        except json.JSONDecodeError:
            pass
    return rows


class StandInGenerator:
    """Dry runs only: deterministic fake output per (image bytes, prompt); loads no model."""
    EOS = 2

    def __init__(self, model_key):
        self.key = model_key

    def load(self):
        ids = {"tokenizer_eos": [2], "generation_config_eos": [2], "model_config_eos": [2], "generation_config_pad": []}
        return {"load_seconds": 0.0, "end_token_ids": {**ids, "effective": [2]}}

    def describe(self, file, text):
        h = hashlib.md5(open(file, "rb").read() + text.encode() + self.key.encode()).digest()
        new = [3 + b for b in (h * 16)][:5 + h[0] % 120]
        if h[1] % 10 == 0:
            new = [3 + b for b in (h * 16)][:GEN["max_new_tokens"]]
        elif h[1] % 10 != 1:
            new = new + [self.EOS]
        return {"new": new, "text": f"Stand-in {self.key} description {h.hex()[:12]}.", "seconds": 0.0, "tokenizer_eos": self.EOS}

    def peak_gpu_gb(self):
        return 0.0


class VllmReader:
    def load(self):
        from vllm import LLM, SamplingParams
        t0 = time.time()
        self.llm = LLM(READER["repo"], revision=READER["revision"], seed=0, **READER_ENGINE)
        self.sp = SamplingParams(temperature=0, max_tokens=24)
        return {"load_seconds": time.time() - t0, "backend": "vllm"}

    def chat(self, msgs):
        res = self.llm.chat(msgs, self.sp, chat_template_kwargs={"enable_thinking": False})
        return [r.outputs[0].text for r in res]


class StandInReader:
    def load(self):
        return {"load_seconds": 0.0, "backend": "standin"}

    def chat(self, msgs):
        return [("unknown", "yes", "no", "Answer: liver")[int(md5_text(m[-1]["content"]), 16) % 4] for m in msgs]


def session_id(tag):
    return f"{tag}-{datetime.datetime.now():%Y%m%dT%H%M%S}-{os.getpid()}"


def pilot_generator(model_key, bundle, out, backend="real", stop_after=None):
    """Generate every (image, set) of the bundle not yet in gen_{model}.jsonl, appending each output as it finishes."""
    meta, gen, _ = load_pilot(bundle)
    require_runtime(meta)
    store, prompts = gen_store(out, meta, gen, model_key, backend)
    store.open()
    done = store.load(recover=True)
    files = {it["image_id"]: os.path.join(bundle, it["file"]) for it in gen["items"]}
    amap = alias_map(gen)
    todo = [(it["image_id"], s) for it in gen["items"] for s in sorted(it["prompts"])
            if (it["image_id"], s) not in done and (it["image_id"], s) not in amap]
    sid = session_id(model_key)
    log_event(out, model_key, {"event": "start", "session": sid, "identity_id": store.ident["id"],
                               "done_at_start": len(done), "todo": len(todo)})
    print(f"{model_key}: {len(done)} of {len(store.want)} done; {len(todo)} to generate (session {sid})", flush=True)
    if todo:
        be = StandInGenerator(model_key) if backend == "standin" else LlavaBackend(model_key)
        info = be.load()
        log_event(out, model_key, {"event": "loaded", "session": sid, **info, "env": env_full() if backend == "real" else None})
        cap = GEN["max_new_tokens"]
        for n, (img, s) in enumerate(todo, 1):
            r = be.describe(files[img], prompts[(img, s)])
            new = r["new"]
            store.append([{"image_id": img, "set": s, "model": model_key, "identity_id": store.ident["id"],
                           "bundle_version": meta["bundle_version"], "prompt_md5": md5_text(prompts[(img, s)]),
                           "tokens": len(new), "end_ids": new[-END_KEEP:] if new else [],
                           "stop": stop_reason(new, r["tokenizer_eos"], cap),
                           "stop_effective": stop_reason(new, info["end_token_ids"]["effective"], cap),
                           "seconds": r["seconds"], "description": r["text"], "session": sid}])
            if n % 50 == 0 or n == len(todo):
                print(f"{model_key}: {len(done) + n} of {len(store.want)}", flush=True)
            if stop_after and n >= stop_after:
                log_event(out, model_key, {"event": "simulated_interruption", "session": sid, "written": n})
                raise SystemExit(INTERRUPTED)
        log_event(out, model_key, {"event": "end", "session": sid, "written": len(todo), "peak_gpu_gb": be.peak_gpu_gb()})
    return finish_generator(out, meta, gen, model_key, backend)


def finish_generator(out, meta, gen, model_key, backend):
    store, _ = gen_store(out, meta, gen, model_key, backend)
    store.open()
    done = store.load()
    if set(done) != store.want:
        raise SystemExit(f"{model_key}: {len(done)} of {len(store.want)} outputs after the run")
    recs = list(done.values())
    t = sorted(r["seconds"] for r in recs)
    ev = events(out, model_key)
    per_set = collections.Counter(r["set"] for r in recs)
    amap = alias_map(gen)
    logical = collections.Counter(s for (_, s) in list(done) + list(amap))
    rec = {"stage": "pilot-generator", "model": MODELS[model_key], "model_key": model_key, "settings": GEN,
           "identity": store.ident, "calls": len(recs), "per_set": dict(sorted(per_set.items())),
           "logical_rows": sum(logical.values()), "logical_per_set": dict(sorted(logical.items())), "aliases": len(amap),
           "seconds_per_request": {"p50": t[len(t) // 2], "p95": t[int(0.95 * (len(t) - 1))], "mean": sum(t) / len(t)},
           "mean_output_tokens": sum(r["tokens"] for r in recs) / len(recs),
           "share_hit_max_new_tokens": sum(r["stop"] == "cap" for r in recs) / len(recs),
           "stop_reasons": {x: sum(r["stop"] == x for r in recs) for x in STOPS},
           "stop_reasons_effective": {x: sum(r["stop_effective"] == x for r in recs) for x in STOPS},
           "last_token_id_counts": dict(collections.Counter(str(r["end_ids"][-1]) if r["end_ids"] else "none"
                                                            for r in recs).most_common(10)),
           "empty_descriptions": sum(not r["description"].strip() for r in recs),
           "end_token_ids": [e["end_token_ids"] for e in ev if e.get("event") == "loaded"],
           "session_env": [{k: e.get(k) for k in ("session", "model_settings", "env")} for e in ev if e.get("event") == "loaded"],
           "sessions": [e for e in ev if e.get("event") != "loaded"],
           "peak_gpu_gb": max([e.get("peak_gpu_gb", 0.0) for e in ev if e.get("event") == "end"], default=None),
           "jsonl_md5": md5_file(store.path), "created": datetime.datetime.now().isoformat(timespec="seconds")}
    if backend == "real":
        rec["env"] = env()
    atomic_json(os.path.join(out, f"runtime_{model_key}.json"), rec)
    print(json.dumps({k: rec[k] for k in ("calls", "per_set", "logical_rows", "stop_reasons", "stop_reasons_effective",
                                          "last_token_id_counts", "mean_output_tokens")}, indent=1))
    return rec


def pilot_reader(bundle, out, backend="real", stop_after=None):
    """Answer every pilot reader job not yet in reader.jsonl, in chunks; refuses unless both generators are complete."""
    meta, gen, rdr = load_pilot(bundle)
    require_runtime(meta)
    descs = pilot_descriptions(out, meta, gen, rdr, backend)
    store, jobs, pm = reader_store(out, meta, rdr, descs, backend)
    store.open()
    done = store.load(recover=True)
    todo = [k for k in sorted(jobs) if k not in done]
    if meta.get("reader_dedup"):
        return pilot_reader_dedup(out, meta, gen, rdr, backend, store, jobs, pm, done, todo, stop_after)
    sid = session_id("reader")
    log_event(out, "reader", {"event": "start", "session": sid, "identity_id": store.ident["id"],
                              "done_at_start": len(done), "todo": len(todo)})
    print(f"reader: {len(done)} of {len(jobs)} done; {len(todo)} to answer (session {sid})", flush=True)
    if todo:
        llm = StandInReader() if backend == "standin" else VllmReader()
        log_event(out, "reader", {"event": "loaded", "session": sid, **llm.load()})
        for c, s in enumerate(range(0, len(todo), READER_CHUNK), 1):
            part = todo[s:s + READER_CHUNK]
            t0 = time.time()
            replies = llm.chat([reader_messages(*jobs[k]) for k in part])
            if len(replies) != len(part):
                raise SystemExit(f"reader returned {len(replies)} replies for {len(part)} jobs")
            store.append([{"key": list(k[:3]), "q_index": k[3], "mode": k[4], "q": jobs[k][1], "prompt_md5": pm[k[4]],
                           "desc_md5": md5_text(jobs[k][0]), "reply": r, "identity_id": store.ident["id"], "session": sid}
                          for k, r in zip(part, replies)])
            log_event(out, "reader", {"event": "chunk", "session": sid, "jobs": len(part), "seconds": time.time() - t0})
            print(f"reader: {len(done) + s + len(part)} of {len(jobs)}", flush=True)
            if stop_after and c >= stop_after:
                log_event(out, "reader", {"event": "simulated_interruption", "session": sid, "chunks": c})
                raise SystemExit(INTERRUPTED)
        log_event(out, "reader", {"event": "end", "session": sid, "written": len(todo)})
    return finish_reader(out, meta, gen, rdr, backend)


def pilot_reader_dedup(out, meta, gen, rdr, backend, store, jobs, pm, done, todo, stop_after):
    """reader_dedup bundles: one call per request, its reply written to every logical row; a request already answered
    (e.g. split by a torn line) is copied from its saved reply, never called again."""
    groups = request_groups(jobs)
    req = {k: rid for rid, ks in groups.items() for k in ks}
    answered = {req[k]: r["reply"] for k, r in done.items()}
    pending = sorted({req[k] for k in todo})
    sid = session_id("reader")
    rec = lambda k, r: {"key": list(k[:3]), "q_index": k[3], "mode": k[4], "q": jobs[k][1], "prompt_md5": pm[k[4]],  # noqa: E731
                        "desc_md5": md5_text(jobs[k][0]), "reply": r, "request": req[k], "identity_id": store.ident["id"],
                        "session": sid}
    copy = [rid for rid in pending if rid in answered]
    call = [rid for rid in pending if rid not in answered]
    log_event(out, "reader", {"event": "start", "session": sid, "identity_id": store.ident["id"], "done_at_start": len(done),
                              "todo": len(todo), "requests_to_call": len(call), "requests_copied": len(copy)})
    print(f"reader: {len(done)} of {len(jobs)} logical replies done; {len(call)} requests to call (session {sid})", flush=True)
    if copy:
        store.append([rec(k, answered[rid]) for rid in copy for k in groups[rid] if k not in done])
    if call:
        llm = StandInReader() if backend == "standin" else VllmReader()
        info = llm.load()
        log_event(out, "reader", {"event": "loaded", "session": sid, **info, "env": env_full() if backend == "real" else None})
        for c, s in enumerate(range(0, len(call), READER_CHUNK), 1):
            part = call[s:s + READER_CHUNK]
            t0 = time.time()
            replies = llm.chat([reader_messages(*jobs[groups[rid][0]]) for rid in part])
            if len(replies) != len(part):
                raise SystemExit(f"reader returned {len(replies)} replies for {len(part)} requests")
            store.append([rec(k, r) for rid, r in zip(part, replies) for k in groups[rid] if k not in done])
            log_event(out, "reader", {"event": "chunk", "session": sid, "jobs": len(part), "seconds": time.time() - t0})
            print(f"reader: {s + len(part)} of {len(call)} requests", flush=True)
            if stop_after and c >= stop_after:
                log_event(out, "reader", {"event": "simulated_interruption", "session": sid, "chunks": c})
                raise SystemExit(INTERRUPTED)
    log_event(out, "reader", {"event": "end", "session": sid, "written": len(todo)})
    return finish_reader(out, meta, gen, rdr, backend)


def check_requests(done, jobs):
    """reader_dedup: every logical row of one request carries the same reply; returns the request count."""
    groups = request_groups(jobs)
    bad = [rid for rid, ks in groups.items() if len({done[k]["reply"] for k in ks}) != 1]
    if bad:
        raise SystemExit(f"{len(bad)} reader requests have differing replies across their logical rows")
    return len(groups)


def first_word(r):
    w = r.strip().lower().split()
    w = w[1:] if w[:1] == ["answer:"] else w
    return w[0].strip(".,;:") if w else ""


def finish_reader(out, meta, gen, rdr, backend):
    descs = pilot_descriptions(out, meta, gen, rdr, backend)
    store, jobs, pm = reader_store(out, meta, rdr, descs, backend)
    store.open()
    done = store.load()
    if set(done) != set(jobs):
        raise SystemExit(f"reader: {len(done)} of {len(jobs)} replies after the run")
    yn = {(it["image_id"], q["q_index"]) for it in rdr["items"] for q in it["questions"] if q["yes_no"]}
    by_mode = {}
    for m in ("abstain", "forced"):
        rs = [r for k, r in done.items() if k[4] == m]
        y = [first_word(r["reply"]) for k, r in done.items() if k[4] == m and (k[1], k[3]) in yn]
        by_mode[m] = {"calls": len(rs), "unknown_share": sum(first_word(r["reply"]) == "unknown" for r in rs) / len(rs),
                      "yes_no_valid_share": sum(w in ("yes", "no") for w in y) / max(1, len(y))}
    ev = events(out, "reader")
    secs = sum(e["seconds"] for e in ev if e.get("event") == "chunk")
    rec = {"stage": "pilot-reader", "model": READER, "engine": READER_ENGINE, "identity": store.ident,
           "calls": len(done), "sources": len({k[:3] for k in done}), "modes": by_mode, "prompt_md5": pm,
           "model_requests": check_requests(done, jobs) if meta.get("reader_dedup") else len(done),
           "session_env": [{k: e.get(k) for k in ("session", "env")} for e in ev if e.get("event") == "loaded"],
           "calls_per_second": len(done) / secs if secs else None, "sessions": [e for e in ev if e.get("event") != "chunk"],
           "jsonl_md5": md5_file(store.path), "created": datetime.datetime.now().isoformat(timespec="seconds")}
    if backend == "real":
        rec["env"] = env()
    atomic_json(os.path.join(out, "runtime_reader.json"), rec)
    print(json.dumps({k: rec[k] for k in ("calls", "model_requests", "sources", "modes")}, indent=1))
    return rec


def store_selftest():
    """JsonlStore regressions in a temporary folder: recovery, identity and record checks."""
    import tempfile
    want = {("a", "s1"), ("a", "s2")}
    ok = lambda r, k: None if r.get("v") == 1 else "bad value"  # noqa: E731
    key = lambda r: (r.get("image_id"), r.get("set"))  # noqa: E731
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "gen_T.jsonl")
        st = JsonlStore(p, {"id": "X1"}, want, key, ok)
        st.open()
        rec = {"image_id": "a", "set": "s1", "v": 1, "identity_id": "X1"}
        st.append([rec])
        with open(p, "a", encoding="utf-8") as h:
            h.write('{"image_id": "a", "set": "s2", "v"')  # torn write
        expect_exit(lambda: st.load(), "torn line accepted without recovery")
        assert set(st.load(recover=True)) == {("a", "s1")} and open(p, encoding="utf-8").read().endswith("}\n")
        assert any(f.startswith("gen_T.jsonl.torn-") for f in os.listdir(tmp)), "torn line not kept aside"
        expect_exit(lambda: JsonlStore(p, {"id": "X2"}, want, key, ok).open(), "changed identity accepted")
        os.rename(p[:-6] + ".identity.json", p + ".bak")
        expect_exit(lambda: JsonlStore(p, {"id": "X1"}, want, key, ok).open(), "outputs without identity accepted")
        os.rename(p + ".bak", p[:-6] + ".identity.json")
        for bad, why in ((rec, "duplicate"), ({**rec, "set": "s9"}, "extra key"), ({**rec, "set": "s2", "v": 0}, "bad record"),
                         ({**rec, "set": "s2", "identity_id": "X0"}, "foreign identity")):
            raw = open(p, "rb").read()
            st.append([bad])
            expect_exit(lambda: st.load(recover=True), f"{why} accepted")
            open(p, "wb").write(raw)
        st.append([{**rec, "set": "s2"}])
        assert set(st.load()) == want


def expect_exit(fn, msg):
    try:
        fn()
    except SystemExit:
        return
    raise AssertionError(msg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["generator", "reader", "selftest", "pilot-generator", "pilot-reader"], required=True)
    parser.add_argument("--model", choices=list(MODELS))
    parser.add_argument("--bundle", default=HERE, help="pilot: the unpacked bundle folder")
    parser.add_argument("--out", help="pilot: output folder on Drive (appended to, never overwritten)")
    parser.add_argument("--backend", choices=["real", "standin"], default="real", help="standin: local dry runs only")
    parser.add_argument("--stop-after", type=int, help="standin only: simulate an interruption after N outputs (reader: chunks)")
    args = parser.parse_args()
    if args.stage == "selftest":
        selftest()
        raise SystemExit(0)
    if args.stage.startswith("pilot"):
        if not args.out or (args.stage == "pilot-generator" and not args.model):
            parser.error("pilot stages need --out, and pilot-generator needs --model")
        if args.stop_after and args.backend != "standin":
            parser.error("--stop-after is for stand-in dry runs only")
        if args.stage == "pilot-generator":
            pilot_generator(args.model, args.bundle, args.out, args.backend, args.stop_after)
        else:
            pilot_reader(args.bundle, args.out, args.backend, args.stop_after)
        raise SystemExit(0)
    data = json.load(open("inputs.json"))
    rec, outs = generator(args.model, data) if args.stage == "generator" else reader(data)
    rec["created"] = datetime.datetime.now().isoformat(timespec="seconds")
    rec["bundle"] = data["meta"]
    tag = args.model or "reader"
    json.dump(outs, open(f"descriptions_{tag}.json" if args.stage == "generator" else "reader_replies.json", "w"), indent=1)
    json.dump(rec, open(f"runtime_{tag}.json", "w"), indent=2)
    print(json.dumps({k: v for k, v in rec.items() if k not in ("env", "bundle")}, indent=2))
