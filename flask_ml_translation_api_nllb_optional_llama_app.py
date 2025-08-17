import os
import time
from typing import Optional, Literal

from flask import Flask, jsonify, request

# --- Config ------------------------------------------------------------------
# You can force CPU by setting: HF_FORCE_CPU=1
# Optional: point LLAMA_MODEL to a local GGUF file to enable the Llama engine.
HF_FORCE_CPU = os.getenv("HF_FORCE_CPU", "0") == "1"
LLAMA_MODEL = os.getenv("LLAMA_MODEL")  # e.g., "/models/llama-3-instruct.Q4_K_M.gguf"
MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "256"))
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.2"))
TOP_P = float(os.getenv("TOP_P", "0.95"))

# --- App ---------------------------------------------------------------------
app = Flask(__name__)

# Lazy singletons so cold start is fast ------------------------------------------------
_hf_pipe = None
_llama = None


def _device_map():
    # Conservative: default to CPU, but try CUDA if available and not forced off.
    if HF_FORCE_CPU:
        return "cpu"
    try:
        import torch  # noqa
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def load_nllb_pipeline():
    """Load a small, bilingual-friendly NLLB model for FR⟷EN.

    facebook/nllb-200-distilled-600M is a good tradeoff of speed/quality.
    You can swap with M2M100 or Helsinki models if preferred.
    """
    global _hf_pipe
    if _hf_pipe is not None:
        return _hf_pipe

    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline

    model_id = os.getenv("TRANSFORMER_MODEL", "facebook/nllb-200-distilled-600M")
    device = 0 if _device_map() == "cuda" else -1

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_id)

    _hf_pipe = {
        "tokenizer": tokenizer,
        "model": model,
        "pipe": pipeline("translation", model=model, tokenizer=tokenizer, device=device),
        "id": model_id,
    }
    return _hf_pipe


def load_llama():
    """Optionally load a local Llama GGUF model via llama-cpp-python.

    Set env var LLAMA_MODEL to the path of a .gguf file.
    """
    global _llama
    if _llama is not None:
        return _llama
    if not LLAMA_MODEL:
        return None
    try:
        from llama_cpp import Llama  # type: ignore

        _llama = Llama(
            model_path=LLAMA_MODEL,
            n_ctx=int(os.getenv("LLAMA_CTX", "4096")),
            n_threads=int(os.getenv("LLAMA_THREADS", str(os.cpu_count() or 4))),
            n_gpu_layers=int(os.getenv("LLAMA_N_GPU_LAYERS", "0")),
            verbose=False,
        )
        return _llama
    except Exception as e:
        app.logger.warning(f"Failed to load Llama model: {e}")
        return None


# --- Utilities ----------------------------------------------------------------
Lang = Literal["en", "fr"]
Engine = Literal["nllb", "llama"]


def _lang_code(lang: Lang) -> str:
    # NLLB language tags
    return {"en": "eng_Latn", "fr": "fra_Latn"}[lang]


def translate_with_nllb(text: str, source: Optional[Lang], target: Lang) -> str:
    res = load_nllb_pipeline()
    tokenizer = res["tokenizer"]
    pipe = res["pipe"]

    tokenizer.src_lang = _lang_code(source or target) if source else _lang_code("en")
    forced_bos = res["tokenizer"].convert_tokens_to_ids(_lang_code(target))

    out = pipe(
        text,
        forced_bos_token_id=forced_bos,
        max_length=min(len(text) * 3 + 32, 512),
    )
    return out[0]["translation_text"]


def translate_with_llama(text: str, source: Optional[Lang], target: Lang) -> Optional[str]:
    llm = load_llama()
    if llm is None:
        return None

    sys_prompt = (
        "You are a precise professional translator. Translate the user's message "
        "faithfully without extra commentary. Keep URLs, names, and numbers intact."
    )
    user_prompt = f"Translate from {source or 'auto-detected'} to {target}:\n{text}"

    try:
        # Prefer Chat API if available
        if hasattr(llm, "create_chat_completion"):
            resp = llm.create_chat_completion(
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=TEMPERATURE,
                top_p=TOP_P,
                max_tokens=MAX_NEW_TOKENS,
            )
            return resp["choices"][0]["message"]["content"].strip()
        else:
            # Fallback to plain completion
            prompt = (
                f"<|system|>\n{sys_prompt}\n<|user|>\n{user_prompt}\n<|assistant|>"
            )
            resp = llm(
                prompt,
                temperature=TEMPERATURE,
                top_p=TOP_P,
                max_tokens=MAX_NEW_TOKENS,
                stop=["<|user|>", "</s>", "<|assistant|>"],
            )
            return resp["choices"][0]["text"].strip()
    except Exception as e:
        app.logger.error(f"Llama translation failed: {e}")
        return None


# --- Routes -------------------------------------------------------------------
@app.get("/health")
def health():
    start = time.time()
    engines = ["nllb"]
    if load_llama() is not None:
        engines.append("llama")
    # Touch the HF pipe lazily to report model id without fully warming it.
    model_id = os.getenv("TRANSFORMER_MODEL", "facebook/nllb-200-distilled-600M")
    latency_ms = int((time.time() - start) * 1000)
    return jsonify({
        "status": "ok",
        "engines": engines,
        "hf_model": model_id,
        "latency_ms": latency_ms,
    })


@app.post("/translate")
def translate():
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    source = data.get("source")
    target = data.get("target")
    engine = data.get("engine", "nllb")

    if not text:
        return jsonify({"error": "'text' is required"}), 400

    # Validate langs
    if target not in ("en", "fr"):
        return jsonify({"error": "'target' must be 'en' or 'fr'"}), 400
    if source is not None and source not in ("en", "fr"):
        return jsonify({"error": "'source' must be 'en', 'fr', or omitted for auto"}), 400

    if engine not in ("nllb", "llama"):
        return jsonify({"error": "engine must be 'nllb' or 'llama'"}), 400

    try:
        if engine == "llama":
            translated = translate_with_llama(text, source, target)
            if translated is None:
                # Fallback: if llama not available, transparently use NLLB
                translated = translate_with_nllb(text, source, target)
                return jsonify({
                    "engine": "nllb (fallback)",
                    "source": source or "auto",
                    "target": target,
                    "text": text,
                    "translation": translated,
                })
            return jsonify({
                "engine": "llama",
                "source": source or "auto",
                "target": target,
                "text": text,
                "translation": translated,
            })
        else:
            translated = translate_with_nllb(text, source, target)
            return jsonify({
                "engine": "nllb",
                "source": source or "auto",
                "target": target,
                "text": text,
                "translation": translated,
            })
    except Exception as e:
        app.logger.exception("Translation failed")
        return jsonify({"error": str(e)}), 500


# --- Local dev entrypoint -----------------------------------------------------
if __name__ == "__main__":
    # For local testing only; use gunicorn for production.
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
