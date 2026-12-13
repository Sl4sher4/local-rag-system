import json
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from app.core.config import settings

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_LOCK = threading.Lock()
_RECENT_SIGNATURES: dict[str, float] = {}
_DEDUP_WINDOW_SECONDS = 3600.0


def get_error_log_path() -> Path:
    """hatalar.md dosyasının tam yolunu çözümler."""
    configured = Path(settings.ERROR_LOG_FILE)
    if configured.is_absolute():
        return configured
    cwd_candidate = Path.cwd() / configured
    if cwd_candidate.exists():
        return cwd_candidate.resolve()
    return (_PROJECT_ROOT / configured).resolve()


def log_error(
    source: str,
    title: str,
    error: BaseException | str,
    context: Optional[dict[str, Any]] = None,
    resolution: Optional[str] = None,
) -> bool:
    """
    Çalışma zamanında veya testlerde yakalanan hataları anında hatalar.md dosyasına ekler.
    Aynı hatanın 30 saniye içinde art arda dosyayı şişirmesini (spam) önler.
    Yeni kayıt yazıldıysa True, yakın zamanda aynı hata zaten yazıldıysa False döndürür.
    """
    err_type = type(error).__name__ if isinstance(error, BaseException) else "RuntimeWarning"
    err_msg = str(error).strip() or err_type
    signature = f"{source}|{title}|{err_type}|{err_msg[:160]}"

    now_ts = time.monotonic()
    with _LOCK:
        last_seen = _RECENT_SIGNATURES.get(signature)
        if last_seen is not None and (now_ts - last_seen) < _DEDUP_WINDOW_SECONDS:
            return False
        _RECENT_SIGNATURES[signature] = now_ts

        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        tb_snippet = ""
        if isinstance(error, BaseException) and error.__traceback__ is not None:
            tb_lines = traceback.format_exception(type(error), error, error.__traceback__)
            tb_snippet = "".join(tb_lines[-3:]).strip()

        lines = [
            f"\n### 🔴 [{timestamp}] {title}",
            f"- **Kaynak Katman:** `{source}`",
            f"- **Hata Tipi & Mesajı:** `{err_type}: {err_msg}`",
        ]
        if context:
            safe_ctx = json.dumps(context, ensure_ascii=False)
            lines.append(f"- **Bağlam:** `{safe_ctx[:500]}`")
        if resolution:
            lines.append(f"- **Durum / Aksiyon:** {resolution}")
        if tb_snippet:
            lines.append(f"- **Teknik İz (Traceback):**\n```text\n{tb_snippet[:800]}\n```")

        entry = "\n".join(lines) + "\n"

        path = get_error_log_path()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                header = "# 📋 Proje Hata ve Çözüm Günlüğü (`hatalar.md`)\n\n## ⚡ Canlı Otomatik Hata Kayıtları\n"
                path.write_text(header + entry, encoding="utf-8")
            else:
                with open(path, "a", encoding="utf-8") as f:
                    f.write(entry)
            return True
        except OSError:
            return False


def read_error_log() -> str:
    """hatalar.md içeriğini okur."""
    path = get_error_log_path()
    try:
        if path.exists():
            return path.read_text(encoding="utf-8")
    except OSError:
        pass
    return ""
