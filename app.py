#!/usr/bin/env python3
"""
HuggingFace vs vLLM: Interactive Inference Demo
================================================

A single, lightweight Gradio app for showing clients the difference between
naive HuggingFace inference and vLLM-accelerated serving, live.

  * Ask a question and watch BOTH engines stream their answer side-by-side, in
    real time. vLLM visibly races ahead.
  * Run a load test to see throughput under N concurrent requests, with metrics
    and charts.

Models are warmed up when the app starts, so the first query is instant.
The Hugging Face token can be set from the UI or from .env / the HF_TOKEN env var.

Model: google/gemma-3-270m-it (Gemma 3, 270M, instruction-tuned). Override with
the DEMO_MODEL env var / .env.

Run:
    source /home/srikanth/venv/bin/activate
    python app.py
Then open http://localhost:7860
"""

import os
import time
import uuid
import queue
import asyncio
import threading


def _load_dotenv(path=None):
    """Minimal .env loader (no dependency)."""
    if path is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if not os.path.exists(path):
        return
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and val:  # empty values are ignored (e.g. HF_TOKEN= left blank)
                os.environ.setdefault(key, val)


_load_dotenv()

# --- WSL2 + CUDA settings (must be set before importing vllm) ---
os.environ.setdefault("VLLM_WSL2_ENABLE_PIN_MEMORY", "1")   # fixes "UVA is not available"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")   # fixes "Could not find nvcc"
os.environ["TORCHDYNAMO_DISABLE"] = "1"
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

# --- Configuration (all overridable via env vars / .env) ---
MODEL_NAME = os.environ.get("DEMO_MODEL", "google/gemma-3-270m-it")
# bfloat16 is required by Gemma 3 (float16 is numerically unstable); it's the
# same 2 bytes as fp16 so memory stays low. Override with DEMO_DTYPE if needed.
DTYPE = os.environ.get("DEMO_DTYPE", "bfloat16")
MAX_MODEL_LEN = int(os.environ.get("DEMO_MAX_MODEL_LEN", "1024"))
GPU_MEM_UTIL = float(os.environ.get("DEMO_GPU_MEM_UTIL", "0.30"))
SERVER_PORT = int(os.environ.get("DEMO_PORT", "7860"))

# Chart colors (HuggingFace = red, vLLM = green, brand accent = cyan)
HF_COLOR = "#ef4444"
VLLM_COLOR = "#22c55e"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Engine state. Both engines are loaded once (at startup, or from the UI) and
# kept resident. A background asyncio loop drives vLLM's async streaming API.
# ---------------------------------------------------------------------------
_engines = {"hf_model": None, "hf_tok": None, "vllm": None, "ready": False, "error": None}
_load_lock = threading.Lock()
_loop = None


def _ensure_loop():
    """Start a background asyncio event loop (once) to drive vLLM async calls."""
    global _loop
    if _loop is None:
        _loop = asyncio.new_event_loop()
        threading.Thread(target=_loop.run_forever, daemon=True).start()
    return _loop


def _run_coro(coro):
    """Run a coroutine on the background loop from a sync context and wait."""
    return asyncio.run_coroutine_threadsafe(coro, _ensure_loop()).result()


# ---------------------------------------------------------------------------
# Loading / warmup
# ---------------------------------------------------------------------------
def _load_engines(progress=None):
    """Load HF model + vLLM async engine once and warm them up.
    Returns (ok: bool, status_markdown: str)."""
    if _engines["ready"]:
        return True, _status_ready()

    with _load_lock:
        if _engines["ready"]:
            return True, _status_ready()
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            if progress:
                progress(0.1, desc="Loading HuggingFace model...")
            tok = AutoTokenizer.from_pretrained(MODEL_NAME)
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            torch_dtype = getattr(torch, DTYPE)
            hf_model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch_dtype)
            hf_model.to("cuda")
            hf_model.eval()
            _engines["hf_model"] = hf_model
            _engines["hf_tok"] = tok

            # Warm up HuggingFace so the first timed/streamed generation doesn't
            # pay the one-time CUDA kernel init cost.
            if progress:
                progress(0.35, desc="Warming up HuggingFace...")
            with torch.no_grad():
                warm = tok("Hello", return_tensors="pt").to("cuda")
                hf_model.generate(**warm, max_new_tokens=4, do_sample=False)

            if progress:
                progress(0.55, desc="Loading vLLM engine (this can take a minute)...")
            from vllm import AsyncLLMEngine, AsyncEngineArgs
            engine_args = AsyncEngineArgs(
                model=MODEL_NAME,
                max_model_len=MAX_MODEL_LEN,
                enforce_eager=True,            # no CUDA graphs -> less memory (saves VRAM)
                dtype=DTYPE,                   # bf16: low memory, stable for Gemma
                gpu_memory_utilization=GPU_MEM_UTIL,
                max_num_seqs=32,               # allow the concurrency test
                max_num_batched_tokens=MAX_MODEL_LEN,
                disable_log_stats=True,
            )
            _ensure_loop()
            llm = AsyncLLMEngine.from_engine_args(engine_args)
            _engines["vllm"] = llm

            # Warm up vLLM.
            if progress:
                progress(0.9, desc="Warming up vLLM...")
            _run_coro(_vllm_collect("Hello", 4, 0.0))

            _engines["ready"] = True
            _engines["error"] = None
            if progress:
                progress(1.0, desc="Ready")
            return True, _status_ready()

        except Exception as e:
            _engines["error"] = _friendly_error(e)
            return False, _engines["error"]


def _reset_engines():
    """Tear down loaded engines so a new token / model can be loaded."""
    try:
        if _engines.get("vllm") is not None and hasattr(_engines["vllm"], "shutdown"):
            _engines["vllm"].shutdown()
    except Exception:
        pass
    _engines.update({"hf_model": None, "hf_tok": None, "vllm": None,
                     "ready": False, "error": None})
    try:
        import gc, torch
        gc.collect()
        torch.cuda.empty_cache()
    except Exception:
        pass


def _status_ready():
    return f"✅ **Model ready**: `{MODEL_NAME}` ({DTYPE}) loaded and warmed up on GPU."


def _friendly_error(e):
    msg = str(e)
    if "gated" in msg.lower() or "401" in msg or "restricted" in msg.lower() \
            or "authenticated" in msg.lower():
        return (
            f"### ⚠️ Cannot access `{MODEL_NAME}`, it is a **gated** model.\n\n"
            f"1. Open https://huggingface.co/{MODEL_NAME} and click **Agree and access repository**.\n"
            "2. Create a token at https://huggingface.co/settings/tokens\n"
            "3. Paste it in the **HF token** box above and click **Load / reload model** "
            "(or put it in `.env` / the `HF_TOKEN` env var and restart).\n"
        )
    return f"### ❌ Failed to load the model\n\n```\n{msg[:1200]}\n```"


def set_token_and_load(token, progress=None):
    """UI action: set the HF token (if given) and (re)load the model."""
    token = (token or "").strip()
    if token:
        os.environ["HF_TOKEN"] = token
        # huggingface_hub also reads HUGGING_FACE_HUB_TOKEN
        os.environ["HUGGING_FACE_HUB_TOKEN"] = token
        if _engines["ready"]:
            _reset_engines()  # reload with the new token
    _, msg = _load_engines(progress)
    return msg


# ---------------------------------------------------------------------------
# vLLM async helpers
# ---------------------------------------------------------------------------
def _sampling_params(max_tokens, temperature):
    from vllm import SamplingParams
    return SamplingParams(temperature=float(max(temperature, 0.0)), max_tokens=int(max_tokens))


async def _vllm_collect(prompt, max_tokens, temperature):
    """Run one vLLM request to completion. Returns (text, num_tokens)."""
    sp = _sampling_params(max_tokens, temperature)
    final = None
    async for out in _engines["vllm"].generate(prompt, sp, request_id=uuid.uuid4().hex):
        final = out
    if final is None:
        return "", 0
    return final.outputs[0].text, len(final.outputs[0].token_ids)


async def _vllm_stream_to_queue(prompt, max_tokens, temperature, q):
    """Stream one vLLM request, pushing ('delta', text) then ('done', (ntok, secs))."""
    sp = _sampling_params(max_tokens, temperature)
    prev = ""
    ntok = 0
    t0 = time.time()
    async for out in _engines["vllm"].generate(prompt, sp, request_id=uuid.uuid4().hex):
        text = out.outputs[0].text
        ntok = len(out.outputs[0].token_ids)
        delta = text[len(prev):]
        prev = text
        if delta:
            q.put(("delta", delta))
    q.put(("done", (ntok, time.time() - t0)))


async def _vllm_batch(prompts, max_tokens, temperature):
    """Run prompts concurrently through vLLM. Returns (total_tokens, seconds)."""
    sp = _sampling_params(max_tokens, temperature)

    async def one(p):
        final = None
        async for out in _engines["vllm"].generate(p, sp, request_id=uuid.uuid4().hex):
            final = out
        return len(final.outputs[0].token_ids) if final else 0

    t0 = time.time()
    counts = await asyncio.gather(*[one(p) for p in prompts])
    return sum(counts), time.time() - t0


# ---------------------------------------------------------------------------
# HuggingFace helpers
# ---------------------------------------------------------------------------
def _hf_stream_to_queue(prompt, max_tokens, temperature, q):
    """Stream one HF generation, pushing ('delta', text) then ('done', (ntok, secs))."""
    import torch
    from transformers import TextIteratorStreamer

    tok = _engines["hf_tok"]
    model = _engines["hf_model"]
    streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
    inputs = tok(prompt, return_tensors="pt").to("cuda")

    gen_kwargs = dict(**inputs, max_new_tokens=int(max_tokens), streamer=streamer)
    if temperature and temperature > 0:
        gen_kwargs.update(do_sample=True, temperature=float(temperature))
    else:
        gen_kwargs.update(do_sample=False)

    def _generate():
        with torch.no_grad():
            model.generate(**gen_kwargs)

    t0 = time.time()
    gen_thread = threading.Thread(target=_generate)
    gen_thread.start()

    text = ""
    for chunk in streamer:
        text += chunk
        q.put(("delta", chunk))
    dt = time.time() - t0
    ntok = len(tok(text, add_special_tokens=False).input_ids)
    q.put(("done", (ntok, dt)))


def _hf_generate_once(prompt, max_tokens, temperature):
    """Run one HF generation to completion (no streaming). Returns (text, ntok, secs)."""
    import torch

    tok = _engines["hf_tok"]
    model = _engines["hf_model"]
    inputs = tok(prompt, return_tensors="pt").to("cuda")
    prompt_len = inputs["input_ids"].shape[1]

    gen_kwargs = dict(max_new_tokens=int(max_tokens))
    if temperature and temperature > 0:
        gen_kwargs.update(do_sample=True, temperature=float(temperature))
    else:
        gen_kwargs.update(do_sample=False)

    t0 = time.time()
    with torch.no_grad():
        out = model.generate(**inputs, **gen_kwargs)
    dt = time.time() - t0
    new_tokens = int(out.shape[1] - prompt_len)
    text = tok.decode(out[0][prompt_len:], skip_special_tokens=True)
    return text, new_tokens, dt


# ---------------------------------------------------------------------------
# Streaming comparison (the "Ask" button): both engines in parallel
# ---------------------------------------------------------------------------
def stream_compare(prompt, max_tokens, temperature):
    """Gradio generator: yields (hf_text, vllm_text, stats_md) as both stream."""
    import gradio as gr

    if not _engines["ready"]:
        ok, msg = _load_engines()
        if not ok:
            yield "", "", msg
            return

    if not prompt or not prompt.strip():
        raise gr.Error("Please enter a prompt.")

    hf_q, vllm_q = queue.Queue(), queue.Queue()

    threading.Thread(target=_hf_stream_to_queue,
                     args=(prompt, max_tokens, temperature, hf_q), daemon=True).start()
    asyncio.run_coroutine_threadsafe(
        _vllm_stream_to_queue(prompt, max_tokens, temperature, vllm_q), _ensure_loop())

    hf_text, vllm_text = "", ""
    hf_done = vllm_done = False
    hf_stats = vllm_stats = None

    def drain(q):
        nonlocal hf_text, vllm_text
        got = False
        try:
            while True:
                kind, val = q.get_nowait()
                got = True
                yield kind, val
        except queue.Empty:
            pass
        if not got:
            yield None, None

    yield hf_text, vllm_text, "*Generating…*"

    while not (hf_done and vllm_done):
        progressed = False
        for kind, val in drain(hf_q):
            if kind == "delta":
                hf_text += val
                progressed = True
            elif kind == "done":
                hf_stats = val
                hf_done = True
                progressed = True
        for kind, val in drain(vllm_q):
            if kind == "delta":
                vllm_text += val
                progressed = True
            elif kind == "done":
                vllm_stats = val
                vllm_done = True
                progressed = True

        if progressed:
            yield hf_text, vllm_text, _stream_stats_md(hf_stats, vllm_stats)
        else:
            time.sleep(0.02)

    yield hf_text, vllm_text, _stream_stats_md(hf_stats, vllm_stats, final=True)


def _stream_stats_md(hf_stats, vllm_stats, final=False):
    def fmt(stats, name):
        if stats is None:
            return f"**{name}:** generating…"
        ntok, secs = stats
        tps = ntok / secs if secs > 0 else 0
        return f"**{name}:** {ntok} tokens in {secs:.2f}s → **{tps:.1f} tok/s**"

    lines = [fmt(hf_stats, "HuggingFace"), fmt(vllm_stats, "vLLM")]
    if final and hf_stats and vllm_stats:
        hf_tps = hf_stats[0] / hf_stats[1] if hf_stats[1] > 0 else 0
        vllm_tps = vllm_stats[0] / vllm_stats[1] if vllm_stats[1] > 0 else 0
        speed = vllm_tps / hf_tps if hf_tps > 0 else 0
        lines.append(f"\n> ⚡ **vLLM was {speed:.1f}x faster** on this single request.")
    return "\n\n".join(lines)


# ---------------------------------------------------------------------------
# Load test (the "Run load test" button): throughput under N requests
# ---------------------------------------------------------------------------
def _bar_chart(title, ylabel, hf_val, vllm_val):
    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    bars = ax.bar(["HuggingFace", "vLLM"], [hf_val, vllm_val],
                  color=[HF_COLOR, VLLM_COLOR], width=0.55, edgecolor="white")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    top = max(hf_val, vllm_val)
    ax.set_ylim(0, top * 1.3 if top > 0 else 1)
    for bar, val in zip(bars, [hf_val, vllm_val]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + top * 0.02,
                f"{val:.1f}", ha="center", fontweight="bold")
    fig.tight_layout()
    return fig


def _line_chart(levels, hf_vals, vllm_vals, title, ylabel):
    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    ax.plot(levels, hf_vals, "o-", color=HF_COLOR, label="HuggingFace")
    ax.plot(levels, vllm_vals, "o-", color=VLLM_COLOR, label="vLLM")
    ax.set_xlabel("Concurrent requests")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_xticks(levels)
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    return fig


def _pct(vals, p):
    if not vals:
        return 0.0
    s = sorted(vals)
    k = (len(s) - 1) * p / 100.0
    f = int(k)
    c = min(f + 1, len(s) - 1)
    return s[f] + (s[c] - s[f]) * (k - f)


async def _vllm_measure(prompt, max_tokens, temperature, n):
    """n concurrent vLLM requests. Returns (total_tokens, wall, per_request_latencies)."""
    sp = _sampling_params(max_tokens, temperature)
    wall0 = time.time()

    async def one():
        final = None
        async for out in _engines["vllm"].generate(prompt, sp, request_id=uuid.uuid4().hex):
            final = out
        ntok = len(final.outputs[0].token_ids) if final else 0
        return ntok, time.time() - wall0  # latency from common submit time

    res = await asyncio.gather(*[one() for _ in range(n)])
    wall = time.time() - wall0
    return sum(r[0] for r in res), wall, [r[1] for r in res]


def _hf_measure(prompt, max_tokens, temperature, n):
    """n sequential HF requests. Returns (total_tokens, wall, per_request_latencies).
    Latency is completion time from the common submit moment, so it captures the
    queueing HuggingFace suffers under load."""
    wall0 = time.time()
    total = 0
    lats = []
    for _ in range(n):
        _, gen, _ = _hf_generate_once(prompt, max_tokens, temperature)
        total += gen
        lats.append(time.time() - wall0)
    return total, time.time() - wall0, lats


def run_load_test(prompt, max_tokens, num_requests, temperature, progress=None):
    """Sweep concurrency, compare HF (sequential) vs vLLM (concurrent).
    Returns md + throughput bar + total-time bar + scaling curve + latency curve."""
    import gradio as gr

    if not _engines["ready"]:
        ok, msg = _load_engines(progress)
        if not ok:
            return msg, None, None, None, None
    if not prompt or not prompt.strip():
        raise gr.Error("Please enter a prompt.")

    num_requests = int(num_requests)
    levels = sorted(set([l for l in [1, 4, 8, 16, 32] if l <= num_requests] + [num_requests]))

    hf_tp_curve, vllm_tp_curve, hf_p95_curve, vllm_p95_curve = [], [], [], []
    hf_time = vllm_time = hf_tp = vllm_tp = 0.0
    steps = len(levels)
    for idx, n in enumerate(levels):
        if progress:
            progress(idx / steps, desc=f"N={n}: HuggingFace (sequential)...")
        hf_tok, hf_wall, hf_lats = _hf_measure(prompt, max_tokens, temperature, n)
        if progress:
            progress((idx + 0.5) / steps, desc=f"N={n}: vLLM (batched)...")
        vllm_tok, vllm_wall, vllm_lats = _run_coro(
            _vllm_measure(prompt, max_tokens, temperature, n))

        hf_tp_n = hf_tok / hf_wall if hf_wall > 0 else 0
        vllm_tp_n = vllm_tok / vllm_wall if vllm_wall > 0 else 0
        hf_tp_curve.append(hf_tp_n)
        vllm_tp_curve.append(vllm_tp_n)
        hf_p95_curve.append(_pct(hf_lats, 95))
        vllm_p95_curve.append(_pct(vllm_lats, 95))
        if n == num_requests:
            hf_time, vllm_time = hf_wall, vllm_wall
            hf_tp, vllm_tp = hf_tp_n, vllm_tp_n

    speed = vllm_tp / hf_tp if hf_tp > 0 else 0

    md = f"""
### Load test: {num_requests} concurrent requests

| Metric | HuggingFace | vLLM | Speed-up |
|--------|------------:|-----:|---------:|
| Total time (s) | {hf_time:.2f} | {vllm_time:.2f} | - |
| Throughput (tok/s) | {hf_tp:.1f} | {vllm_tp:.1f} | **{speed:.1f}×** |

> **vLLM is {speed:.1f}x faster under {num_requests} concurrent requests.**
> HuggingFace processes them one at a time; vLLM uses continuous batching +
> PagedAttention, so its advantage grows with load.
"""
    tp_chart = _bar_chart(f"Throughput ({num_requests} requests)",
                          "Tokens / second", hf_tp, vllm_tp)
    time_chart = _bar_chart(f"Total time ({num_requests} requests)",
                            "Seconds (lower is better)", hf_time, vllm_time)
    scaling_chart = _line_chart(levels, hf_tp_curve, vllm_tp_curve,
                                "Throughput scaling", "Tokens / second")
    latency_chart = _line_chart(levels, hf_p95_curve, vllm_p95_curve,
                                "p95 latency under load", "Seconds (lower is better)")
    if progress:
        progress(1.0, desc="Done")
    return md, tp_chart, time_chart, scaling_chart, latency_chart


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
.gradio-container { max-width: 1100px !important; margin: auto !important; }
h1, h2, h3 { color: #29ddff !important; }
"""


def build_theme():
    import gradio as gr
    return gr.themes.Base(
        primary_hue=gr.themes.colors.cyan,
        secondary_hue=gr.themes.colors.purple,
        neutral_hue=gr.themes.colors.slate,
    ).set(
        body_background_fill="#0a0e14",
        body_background_fill_dark="#0a0e14",
        background_fill_primary="#161b22",
        background_fill_primary_dark="#161b22",
        body_text_color="#ffffff",
        body_text_color_dark="#ffffff",
        block_background_fill="#161b22",
        block_background_fill_dark="#161b22",
        button_primary_background_fill="#29ddff",
        button_primary_background_fill_dark="#29ddff",
        button_primary_text_color="#0a0e14",
        button_primary_text_color_dark="#0a0e14",
    )


def build_ui(initial_status="Model not loaded yet."):
    import gradio as gr

    with gr.Blocks(title="HuggingFace vs vLLM Demo") as demo:
        gr.Markdown("# HuggingFace vs vLLM: Live Inference Demo")
        gr.Markdown(f"*Same model (`{MODEL_NAME}`), two engines. "
                    "Watch vLLM race ahead, especially under load.*")

        # --- Model / token controls ---
        with gr.Accordion("Model & Hugging Face token", open=False):
            with gr.Row():
                hf_token = gr.Textbox(
                    label="HF token (for gated models like Gemma)",
                    placeholder="hf_... (leave blank if already set in .env / HF_TOKEN)",
                    type="password", scale=3,
                )
                load_btn = gr.Button("Load / reload model", scale=1)
            status = gr.Markdown(initial_status)

        # --- Query + params ---
        with gr.Row():
            with gr.Column(scale=2):
                prompt = gr.Textbox(
                    label="Your query",
                    value="Explain what a large language model is in simple terms.",
                    lines=3,
                )
            with gr.Column(scale=1):
                max_tokens = gr.Slider(8, 256, value=64, step=1, label="Max tokens")
                temperature = gr.Slider(0.0, 1.5, value=0.7, step=0.1, label="Temperature")
                num_requests = gr.Slider(1, 32, value=8, step=1,
                                         label="Concurrent requests (load test)")

        ask_btn = gr.Button("Ask (stream both)", variant="primary", size="lg")

        # --- Side-by-side streaming outputs ---
        with gr.Row():
            hf_out = gr.Textbox(label="🔴 HuggingFace", lines=8, interactive=False)
            vllm_out = gr.Textbox(label="🟢 vLLM", lines=8, interactive=False)
        stream_stats = gr.Markdown()

        gr.Markdown("---")

        # --- Load test ---
        load_test_btn = gr.Button("Run load test (throughput under load)", size="lg")
        load_metrics = gr.Markdown()
        with gr.Row():
            tp_plot = gr.Plot(label="Throughput")
            time_plot = gr.Plot(label="Total time")
        with gr.Row():
            scaling_plot = gr.Plot(label="Throughput scaling")
            latency_plot = gr.Plot(label="p95 latency under load")

        # --- Wiring ---
        def _load_cb(token, progress=gr.Progress()):
            return set_token_and_load(token, progress)

        load_btn.click(fn=_load_cb, inputs=[hf_token], outputs=[status])

        ask_btn.click(
            fn=stream_compare,
            inputs=[prompt, max_tokens, temperature],
            outputs=[hf_out, vllm_out, stream_stats],
        )

        def _load_test_cb(prompt, max_tokens, num_requests, temperature,
                          progress=gr.Progress()):
            return run_load_test(prompt, max_tokens, num_requests, temperature, progress)

        load_test_btn.click(
            fn=_load_test_cb,
            inputs=[prompt, max_tokens, num_requests, temperature],
            outputs=[load_metrics, tp_plot, time_plot, scaling_plot, latency_plot],
        )

        gr.Markdown("---")
        gr.Markdown("**Tip:** raise *Concurrent requests* and run the load test to see "
                    "vLLM's advantage grow. Naive HuggingFace handles one request at a "
                    "time; vLLM batches them.")

    return demo


if __name__ == "__main__":
    print("=" * 65)
    print("HuggingFace vs vLLM: Live Inference Demo")
    print(f"Model: {MODEL_NAME} ({DTYPE})")
    print("=" * 65)
    print("Warming up models at startup (this can take a minute)...")
    ok, msg = _load_engines()
    print("READY" if ok else "NOT READY, set the HF token in the UI")
    print(f"Open: http://localhost:{SERVER_PORT}")
    print("=" * 65)
    build_ui(initial_status=msg).launch(
        server_name="0.0.0.0",
        server_port=SERVER_PORT,
        share=False,
        theme=build_theme(),
        css=CUSTOM_CSS,
    )
