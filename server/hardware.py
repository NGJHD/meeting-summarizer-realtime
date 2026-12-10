"""NVIDIA detection, model choice and VRAM placement (CLAUDE.md section 8).

NVIDIA only (section 0.4). The batch app's Vulkan, CPU and unified-memory paths
are gone; their measurements live in that repo's BUILD_NOTES.

Two budgets, because the card is shared differently at the two times the LLM
runs:

- **Live:** whisper (GPU) is resident beside the LLM for the whole meeting, so
  the LLM gets what whisper leaves.
- **Full summary:** whisper has been unloaded, so the LLM has the whole card --
  the batch app's arithmetic.

The model is Qwen4-35B-A3B UD-Q4_K_XL, a mixture-of-experts model, used for
**both**: only as many layers' routed experts sit on the card as fit, the rest
in system RAM (`--n-cpu-moe`). That is what ends the old split, in which the
live notes ran a 3-bit model because the 4-bit one did not fit beside whisper:
now the same 4-bit file runs live with more of its experts in RAM (BUILD_NOTES
section 9). The Qwen3.8 files are legacy: selectable while present, never
downloaded, so an install that updated its code before its weights still runs.
"""

from __future__ import annotations

import re
import subprocess
import threading

from . import config

CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# --- live budget, GiB. Measured on the 16 GB card, layout A (BUILD_NOTES 2). ---
# large-v3-turbo resident with its CUDA context and buffers.
WHISPER_RESERVE_GIB = 1.9
# KV cache at ctx 8192 (q8_0) plus llama.cpp's compute buffers. Measured at
# about 0.56; rounded up because being wrong here pages the model.
LIVE_OVERHEAD_GIB = 0.8
# The draft context for --spec-type draft-mtp.
MTP_GIB = 0.7
# What Windows and the desktop already hold on the card (~500 MiB measured).
DESKTOP_GIB = 0.5
# Section 16 test 8: at least this much left over during a block call.
HEADROOM_GIB = 0.5

# --- summary budget: the batch app's, at ctx 32768 with whisper gone. ---
# IQ3_XXS sat at 11.69 GiB resident with 10.18 GiB of weights. Legacy only.
SUMMARY_OVERHEAD_GIB = 1.5

# --- mixture-of-experts placement (Qwen4), from the batch app's measurements
# (its BUILD_NOTES 9az), MiB. Everything that is not a routed expert -- plus KV,
# compute and MTP draft buffers -- is the fixed cost, which grows with the
# context; each layer's experts moved onto the card costs ~550 MiB.
#
# Over-placing does not fail on Windows: the driver pages device memory into
# system RAM and the model runs ten times slower, with no error. Hence the
# reserves, and the extra layer of margin on the live budget, where whisper
# shares the card.
MOE_FIXED_BASE_MIB = 3430
MOE_FIXED_PER_CTX_TOKEN_MIB = 0.0266
MOE_LAYER_MIB = 550
MOE_SUMMARY_RESERVE_MIB = 1536
MOE_TABLE_OVERRIDE = "per_layer_token_embd=CPU"

_QWEN4_EFFORT = {"set": ("xhigh", "high", "low", "off"), "default": "high",
                 "alias": {"medium": "high", "none": "off"}}
_QWEN38_EFFORT = {"set": ("xhigh", "medium", "low", "none"), "default": "medium",
                  "alias": {"high": "medium", "off": "none"}}
_QWEN4_REV = ("https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/"
              "3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q4_K_XL/")

# Qwen3.8-27B has 64 transformer blocks, 0-63.
NUM_LAYERS = 64
# Roughly the share of a block's weights that the FFN tensors account for, and
# therefore what moving one block to the CPU frees on the GPU.
FFN_FRACTION = 0.67

MODELS = [
    {
        "key": "q4_k_xl",
        # llama.cpp is given the first shard and opens the second -- the
        # 10.7 GiB per-layer n-gram table, kept off the card -- by itself.
        "file": "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
        "files": [
            {"file": "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
             "url": _QWEN4_REV + "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
                    "?download=true",
             "min_size": 24_700_000_000, "size": 24_719_106_144},
            {"file": "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
             "url": _QWEN4_REV + "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
                    "?download=true",
             "min_size": 11_500_000_000, "size": 11_520_258_240},
        ],
        "label": "Qwen4-35B-A3B UD-Q4_K_XL",
        "size_gb": 36.2,
        "moe": True,
        "moe_layers": 41,           # blocks 0-40; 40 is the MTP head
        "min_build": 13077,
        "spec": "draft-mtp",
        "effort": _QWEN4_EFFORT,
    },
]

LEGACY_MODELS = [
    {
        "key": "iq4_xs",
        "file": "Qwen3.8-27B-UD-IQ4_XS.gguf",
        "label": "Qwen3.8-27B-UD-IQ4_XS (older)",
        "size_gb": 14.3,
        "spec": "draft-mtp",
        "effort": _QWEN38_EFFORT,
    },
    {
        "key": "iq3_xxs",
        "file": "Qwen3.8-27B-UD-IQ3_XXS.gguf",
        "label": "Qwen3.8-27B-UD-IQ3_XXS (older)",
        "size_gb": 10.9,
        "spec": "draft-mtp",
        "effort": _QWEN38_EFFORT,
    },
]
ALL_MODELS = MODELS + LEGACY_MODELS
BY_KEY = {m["key"]: m for m in ALL_MODELS}

_probe_cache: dict = {}
_probe_lock = threading.Lock()


def _run(cmd: list, timeout: int = 20) -> str:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                              creationflags=CREATE_NO_WINDOW)
    except (OSError, subprocess.SubprocessError):
        return ""
    return (proc.stdout or "") + (proc.stderr or "")


def _probe() -> dict:
    """Every NVIDIA card, then the one both servers will use.

    The largest by VRAM, and by name and UUID rather than by index: nvidia-smi
    and CUDA number the cards differently, and both servers default to CUDA
    device 0, which on the dev machine is the 10 GB card (section 8).
    """
    cards = []
    out = _run(["nvidia-smi", "--query-gpu=name,memory.total,uuid",
                "--format=csv,noheader,nounits"], timeout=15)
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 3 and parts[1].isdigit():
            cards.append({"name": parts[0], "vram_mb": int(parts[1]), "uuid": parts[2]})
    if not cards:
        return {"vendor": "none", "vram_mb": 0, "device": "no NVIDIA GPU found",
                "uuid": "", "cards": []}
    chosen = max(cards, key=lambda c: c["vram_mb"])
    return {"vendor": "nvidia", "vram_mb": chosen["vram_mb"], "device": chosen["name"],
            "uuid": chosen["uuid"], "cards": cards}


def detect_gpu() -> dict:
    """The card this machine will use. Cached: it shells out to nvidia-smi."""
    if _probe_cache:
        return dict(_probe_cache)
    with _probe_lock:
        if not _probe_cache:
            _probe_cache.update(_probe())
    return dict(_probe_cache)


def probed() -> bool:
    """True once detect_gpu has run. Lets child_env avoid triggering it."""
    return bool(_probe_cache)


def free_vram_mb() -> int:
    """Free memory on the chosen card right now, for the Port check (section 8)."""
    uuid = detect_gpu().get("uuid")
    if not uuid:
        return 0
    out = _run(["nvidia-smi", "--id=%s" % uuid, "--query-gpu=memory.free",
                "--format=csv,noheader,nounits"], timeout=15)
    m = re.search(r"\d+", out)
    return int(m.group()) if m else 0


def model_path(key: str):
    """The file llama.cpp is given: the first shard where there are two."""
    return config.MODELS / BY_KEY[key]["file"]


def model_files(key: str) -> list:
    m = BY_KEY[key]
    return [config.MODELS / f["file"] for f in m.get("files", [])] or [model_path(key)]


def model_present(key: str) -> bool:
    """Every file there, none a truncated download."""
    sizes = {f["file"]: f.get("min_size", 0) for f in BY_KEY[key].get("files", [])}
    for path in model_files(key):
        try:
            if path.stat().st_size < sizes.get(path.name, 0):
                return False
        except OSError:
            return False
    return True


_build_cache: dict = {}


def llama_build() -> int:
    """llama-server's build number, 0 if unknown. The code update carries no
    binaries, so an install can arrive here with a llama.cpp too old for
    Qwen4 -- better found now than an hour into a meeting."""
    if "cuda" not in _build_cache:
        build = 0
        if config.LLAMA_SERVER.exists():
            m = re.search(r"build\s+(\d+)", _run([str(config.LLAMA_SERVER), "--version"], 30))
            build = int(m.group(1)) if m else 0
        _build_cache["cuda"] = build
    return _build_cache["cuda"]


def forget_build() -> None:
    _build_cache.clear()


def runnable(key: str) -> bool:
    if not model_present(key):
        return False
    need = int(BY_KEY[key].get("min_build") or 0)
    have = llama_build() if need else 0
    return not need or have == 0 or have >= need


def any_model_present() -> bool:
    return any(model_present(m["key"]) for m in ALL_MODELS)


def effort_for(key: str, requested: str):
    """Nearest effort this model accepts; None (send none) if unknown. An
    unknown value is an HTTP 500 in these templates -- "medium" on Qwen4."""
    m = BY_KEY.get(key)
    if not m or "effort" not in m:
        return None
    spec = m["effort"]
    value = spec["alias"].get(requested, requested)
    return value if value in spec["set"] else spec["default"]


def family_key(model_name: str) -> str:
    lower = (model_name or "").lower()
    if "qwen4" in lower:
        return "q4_k_xl"
    if "qwen3.8" in lower or "qwen3_8" in lower:
        return "iq4_xs"
    return ""


def moe_fixed_mib(ctx_size: int) -> int:
    return int(MOE_FIXED_BASE_MIB + MOE_FIXED_PER_CTX_TOKEN_MIB * max(ctx_size, 0))


def moe_cpu_layers(key: str, room_mib: float) -> int:
    """Layers whose routed experts stay in RAM, given MiB free for experts."""
    layers = int(BY_KEY[key].get("moe_layers") or 0)
    on_gpu = max(0, min(layers, int(room_mib // MOE_LAYER_MIB)))
    return layers - on_gpu


def model_gib(key: str) -> float:
    """The weights' real size in GiB, from the file where possible.

    GiB on both sides of every comparison: mixing decimal GB with GiB once
    overstated every model by 7% and offloaded blocks that would have fitted.
    """
    path = model_path(key)
    if path.exists():
        return path.stat().st_size / float(2 ** 30)
    return BY_KEY[key]["size_gb"] * 1e9 / float(2 ** 30)


def _regex_for(first_layer: int) -> str:
    """Offload the FFN tensors of `first_layer`..63, as an explicit alternation."""
    first = max(0, min(first_layer, NUM_LAYERS - 1))
    return r"blk\.(%s)\.ffn_.*=CPU" % "|".join(str(n) for n in range(first, NUM_LAYERS))


def _offload_for(key: str, available_gib: float, overhead_gib: float) -> str:
    """FFN blocks to push to system RAM so the rest fits in `available_gib`."""
    size = model_gib(key)
    deficit = (size + overhead_gib) - available_gib
    if deficit <= 0:
        return ""
    per_layer = size * FFN_FRACTION / NUM_LAYERS
    return _regex_for(NUM_LAYERS - min(NUM_LAYERS, int(deficit / per_layer) + 1))


def _live_need(key: str, mtp: bool) -> float:
    return (model_gib(key) + LIVE_OVERHEAD_GIB + (MTP_GIB if mtp else 0.0)
            + WHISPER_RESERVE_GIB + DESKTOP_GIB + HEADROOM_GIB)


def choose_live_key(vram_mb: int | None = None) -> str:
    """The model for the live meeting.

    Qwen4 wherever it is present and loadable: it is placed to fit beside
    whisper, so it needs no threshold. Otherwise the legacy rule -- the best
    dense model that fits beside whisper *whole*.
    """
    if vram_mb is None:
        vram_mb = detect_gpu()["vram_mb"]
    here = [m["key"] for m in ALL_MODELS if runnable(m["key"])]
    if not here:
        return MODELS[0]["key"]
    for key in here:
        if BY_KEY[key].get("moe"):
            return key
    for key in here:
        if _live_need(key, mtp=False) <= vram_mb / 1024.0:
            return key
    return here[-1]


def live_plan(key: str, cfg: dict) -> dict:
    """How to launch llama-server for the live meeting on this card."""
    llm = cfg["llm"]
    if BY_KEY[key].get("moe"):
        return _moe_plan(key, cfg, int(llm.get("ctx_size", 8192)), live=True)
    vram = detect_gpu()["vram_mb"] / 1024.0
    available = vram - WHISPER_RESERVE_GIB - DESKTOP_GIB - HEADROOM_GIB
    regex = _offload_for(key, available, LIVE_OVERHEAD_GIB)
    spec = str(llm.get("spec_type", "auto"))
    if spec == "auto":
        # MTP costs ~700 MiB: only where it still fits whole beside whisper.
        spec = (BY_KEY[key].get("spec") or "") if (
            not regex and _live_need(key, mtp=True) <= vram) else ""
    layers = str(llm.get("gpu_layers", "auto"))
    explicit = str(llm.get("cpu_ffn_regex") or "")
    return {
        "key": key,
        "path": model_path(key),
        "ctx_size": int(llm.get("ctx_size", 8192)),
        "layers": "99" if layers == "auto" else layers,
        "regex": regex if explicit == "auto" else explicit,
        "spec": spec,
        "budget": 0,                      # thinking is off live (section 7)
    }


def _moe_plan(key: str, cfg: dict, ctx: int, live: bool) -> dict:
    """Placement for Qwen4, live (beside whisper) or for the summary.

    Live: what whisper, the desktop and the headroom floor leave, less one
    more layer's worth of margin -- a wrong guess here pages the card under
    a running meeting. Summary: the whole card less the batch app's reserve.
    `llm.n_cpu_moe` set to a number pins it.
    """
    llm = cfg["llm"]
    vram = detect_gpu()["vram_mb"]
    if live:
        room = (vram - 1024 * (WHISPER_RESERVE_GIB + DESKTOP_GIB + HEADROOM_GIB)
                - moe_fixed_mib(ctx) - MOE_LAYER_MIB)
    else:
        room = vram - MOE_SUMMARY_RESERVE_MIB - moe_fixed_mib(ctx)
    n_cpu_moe = moe_cpu_layers(key, room)
    try:
        n_cpu_moe = int(llm.get("n_cpu_moe"))
    except (TypeError, ValueError):
        pass
    spec = str(llm.get("spec_type", "auto"))
    if spec == "auto":
        spec = BY_KEY[key].get("spec") or ""
    budget = 0
    if not live:
        s = cfg["summary"]
        budget = int(s.get("final_budget_tokens") or 0) if s.get("final_thinking", True) else 0
    return {
        "key": key,
        "path": model_path(key),
        "ctx_size": ctx,
        "layers": "99",
        "regex": MOE_TABLE_OVERRIDE,
        "n_cpu_moe": n_cpu_moe,
        "moe": True,
        # Live: a smaller micro-batch lets whisper be scheduled between
        # batches (section 8's first fallback for GPU contention); block
        # prompts are ~2.5k tokens, so prompt speed hardly matters there.
        # Summary: 1024, which reads prompts 2.4x faster with experts in RAM.
        "ubatch": 512 if live else 1024,
        "spec": spec,
        "budget": max(0, budget),
    }


def summary_plan(key: str, cfg: dict) -> dict:
    """How to launch llama-server for the full summary: whisper is gone by then."""
    s = cfg["summary"]
    if BY_KEY[key].get("moe"):
        return _moe_plan(key, cfg, int(s.get("ctx_size", 65536)), live=False)
    vram = detect_gpu()["vram_mb"] / 1024.0
    regex = _offload_for(key, vram, SUMMARY_OVERHEAD_GIB)
    spec = (BY_KEY[key].get("spec") or "") if not regex else ""
    budget = int(s.get("final_budget_tokens") or 0) if s.get("final_thinking", True) else 0
    return {
        "key": key,
        "path": model_path(key),
        "ctx_size": int(s.get("ctx_size", 32768)),
        "layers": "99",
        "regex": regex,
        "spec": spec,
        "budget": max(0, budget),
    }


def summary_key(cfg: dict) -> str:
    """The configured summary model if it runs here, else the best that does."""
    wanted = str(cfg["summary"].get("model") or "q4_k_xl")
    if wanted in BY_KEY and runnable(wanted):
        return wanted
    for m in ALL_MODELS:
        if runnable(m["key"]):
            return m["key"]
    return wanted


def describe(cfg: dict) -> dict:
    """Everything the Model dropdown needs."""
    gpu = detect_gpu()
    recommended = choose_live_key(gpu["vram_mb"])
    external, port = config.external_llm(cfg)
    return {
        "vram_mb": gpu["vram_mb"],
        "device": gpu["device"],
        "recommended": recommended,
        "selected": "external" if external else recommended,
        "external": {"enabled": external, "port": port},
        "models": [
            {
                "key": m["key"],
                "label": m["label"],
                "available": runnable(m["key"]),
                "fits": bool(m.get("moe")) or
                        _live_need(m["key"], mtp=False) <= gpu["vram_mb"] / 1024.0,
            }
            for m in ALL_MODELS if m in MODELS or model_present(m["key"])
        ],
    }
