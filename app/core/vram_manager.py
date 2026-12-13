from typing import Any
import ollama
from app.core.config import settings


def get_loaded_ollama_models() -> list[dict[str, Any]]:
    """Ollama üzerinde o an VRAM/RAM'de yüklü olan aktif modelleri listeler."""
    try:
        ps_resp = ollama.ps()
        models_raw = ps_resp.get("models") if isinstance(ps_resp, dict) else getattr(ps_resp, "models", [])
        out: list[dict[str, Any]] = []
        for m in models_raw or []:
            if isinstance(m, dict):
                name = str(m.get("name") or m.get("model") or "")
                size_vram = int(m.get("size_vram") or 0)
                size_total = int(m.get("size") or 0)
            else:
                name = str(getattr(m, "name", "") or getattr(m, "model", ""))
                size_vram = int(getattr(m, "size_vram", 0) or 0)
                size_total = int(getattr(m, "size", 0) or 0)
            if name:
                out.append(
                    {
                        "name": name,
                        "vram_mb": round(size_vram / (1024 * 1024), 1),
                        "total_mb": round(size_total / (1024 * 1024), 1),
                    }
                )
        return out
    except Exception:
        return []


def unload_ollama_model(model_name: str) -> bool:
    """
    RTX 4060 (8 GB VRAM) üzerinde iki büyük modelin (qwen2.5:7b + qwen3-vl:4b-instruct)
    aynı anda VRAM'i taşırıp CPU'ya düşmesini önlemek için belirtilen modeli keep_alive=0 ile boşaltır.
    """
    target = (model_name or "").strip()
    if not target:
        return False
    try:
        ollama.generate(model=target, prompt="", keep_alive=0)
        return True
    except Exception:
        return False


def prepare_vram_for_vision(unload_text_llm: bool = True) -> dict[str, Any]:
    """
    Vision LLM (qwen3-vl:4b-instruct) çalışmadan önce 8 GB VRAM bütçesini korur:
    Eğer metin modeli (qwen2.5:7b) VRAM'de yüklüyse geçici olarak boşaltır.
    """
    if not settings.VRAM_AUTO_SWAP or not unload_text_llm:
        return {"swapped": False, "unloaded_model": None}

    text_model = (settings.OLLAMA_MODEL or "qwen2.5:7b").strip()
    vision_model = (settings.VISION_MODEL or "qwen3-vl:4b-instruct").strip()
    if text_model == vision_model:
        return {"swapped": False, "unloaded_model": None}

    loaded = get_loaded_ollama_models()
    loaded_names = {m["name"] for m in loaded}
    if any(text_model in ln for ln in loaded_names):
        ok = unload_ollama_model(text_model)
        return {"swapped": ok, "unloaded_model": text_model if ok else None}
    return {"swapped": False, "unloaded_model": None}


def release_vision_vram_for_text_llm() -> bool:
    """
    Görselden metin çıkarıldıktan hemen sonra metin sentezi (qwen2.5:7b, 16K ctx) başlayacağı zaman
    Vision LLM'in tuttuğu ~4.3 GB VRAM'i serbest bırakır.
    """
    if not settings.VRAM_AUTO_SWAP:
        return False
    vision_model = (settings.VISION_MODEL or "qwen3-vl:4b-instruct").strip()
    text_model = (settings.OLLAMA_MODEL or "qwen2.5:7b").strip()
    if vision_model == text_model:
        return False
    return unload_ollama_model(vision_model)


def get_vram_profile_status() -> dict[str, Any]:
    """PyTorch CUDA (BGE-M3 + Reranker) ve Ollama aktif VRAM kullanım özetini döndürür."""
    cuda_info: dict[str, Any] = {
        "cuda_available": False,
        "device_name": "CPU",
        "total_mb": 0.0,
        "torch_allocated_mb": 0.0,
        "torch_reserved_mb": 0.0,
    }
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            cuda_info = {
                "cuda_available": True,
                "device_name": props.name,
                "total_mb": round(props.total_memory / (1024 * 1024), 1),
                "torch_allocated_mb": round(torch.cuda.memory_allocated(0) / (1024 * 1024), 1),
                "torch_reserved_mb": round(torch.cuda.memory_reserved(0) / (1024 * 1024), 1),
            }
    except Exception:
        pass

    ollama_models = get_loaded_ollama_models()
    ollama_vram_mb = round(sum(m["vram_mb"] for m in ollama_models), 1)
    return {
        "auto_swap_enabled": bool(settings.VRAM_AUTO_SWAP),
        "text_keep_alive": settings.OLLAMA_KEEP_ALIVE,
        "vision_keep_alive": settings.VISION_KEEP_ALIVE,
        "cuda": cuda_info,
        "ollama_loaded_models": ollama_models,
        "ollama_vram_mb": ollama_vram_mb,
    }
