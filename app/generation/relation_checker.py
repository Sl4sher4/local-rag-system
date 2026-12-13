import json
import re
from pathlib import Path
from typing import Any, Optional

import ollama

from app.core.config import settings
from app.core.error_logger import log_error
from app.generation.llm import sanitize_prompt_injection

_PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_FALLBACK_RELATION_INSTRUCTION = (
    "Önceki sohbet ile yeni soru arasındaki ilişkiyi analiz et. Yeni soru önceki soruya zamirle veya konu devamıyla "
    "bağlıysa is_related=true yap ve zamirleri çözerek standalone_question üret; bağımsız yeni bir konuysa "
    "is_related=false yap ve soruyu aynen koru. Yalnızca JSON döndür: "
    '{"is_related": bool, "relation_type": "...", "standalone_question": "...", "reason": "..."}'
)

_OLD_CITATION_CLEAN_RE = re.compile(
    r"\s*\[(?:[^\]]+?\.(?:pdf|docx|pptx|xlsx|csv|md|txt|web|jpg|jpeg|png|webp),\s*Sayfa[^\]]*|PostgreSQL[^\]]*)\]",
    flags=re.IGNORECASE,
)


def get_relation_instruction_path() -> Path:
    """relation_instruction.txt dosyasının tam yolunu çözümler."""
    configured = Path(settings.RELATION_INSTRUCTION_FILE)
    if configured.is_absolute():
        return configured
    cwd_candidate = Path.cwd() / configured
    if cwd_candidate.exists():
        return cwd_candidate.resolve()
    return (_PROJECT_ROOT / configured).resolve()


def load_relation_instruction() -> str:
    """relation_instruction.txt içeriğini diskten anlık okur."""
    path = get_relation_instruction_path()
    try:
        if path.exists():
            content = path.read_text(encoding="utf-8").strip()
            if content:
                return content
    except OSError:
        pass
    return DEFAULT_FALLBACK_RELATION_INSTRUCTION


def save_relation_instruction(content: str) -> Path:
    """relation_instruction.txt dosyasını UTF-8 olarak günceller."""
    path = get_relation_instruction_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def analyze_question_relation(
    current_question: str,
    chat_history: Optional[list[dict]] = None,
    enabled: bool = True,
) -> dict[str, Any]:
    """
    Sohbet geçmişi mevcutsa relation_instruction.txt talimatını çalıştırarak yeni sorunun
    önceki turlarla ilişkili olup olmadığını belirler.
    - İlişkiliyse (is_related=True): Zamirleri çözülmüş müstakil soruyu (standalone_question) üretir.
    - İlişkisizse (is_related=False): Eski sohbet geçmişini bu tur için izole eder ki eski konu yeni aramayı kirletmesin.
    """
    raw_q = (current_question or "").strip()
    safe_q, _ = sanitize_prompt_injection(raw_q)

    if not enabled:
        return {
            "checked": False,
            "is_related": bool(chat_history),
            "relation_type": "disabled",
            "original_question": raw_q,
            "standalone_question": safe_q,
            "reason": "Bağlı soru analizi kapalı.",
        }

    valid_turns = [
        t for t in (chat_history or [])
        if isinstance(t, dict) and t.get("role") in ("user", "assistant") and str(t.get("content", "")).strip()
    ]
    if not valid_turns:
        return {
            "checked": False,
            "is_related": False,
            "relation_type": "first_turn",
            "original_question": raw_q,
            "standalone_question": safe_q,
            "reason": "Önceki sohbet geçmişi yok (ilk soru).",
        }

    # Kullanıcı önceki sorunun birebir aynısını tekrar sorduysa eski yanıt bağlamını taşıma
    last_user_turns = [str(t["content"]).strip() for t in valid_turns if t.get("role") == "user"]
    if last_user_turns and last_user_turns[-1].lower() == safe_q.lower():
        return {
            "checked": True,
            "is_related": False,
            "relation_type": "repeated_question",
            "original_question": raw_q,
            "standalone_question": safe_q,
            "reason": "Aynı soru tekrar sorulduğu için önceki yanıt bağlamı temiz tutuldu.",
        }

    recent_turns = valid_turns[-4:]
    formatted_history: list[str] = []
    for t in recent_turns:
        role_label = "Kullanıcı" if t.get("role") == "user" else "Asistan"
        clean_txt = _OLD_CITATION_CLEAN_RE.sub("", str(t.get("content", "")).strip())
        formatted_history.append(f"{role_label}: {clean_txt[:3200]}")

    relation_system_prompt = load_relation_instruction()
    user_payload = (
        "<onceki_sohbet>\n"
        + "\n".join(formatted_history)
        + "\n</onceki_sohbet>\n\n"
        f"<yeni_soru>\n{safe_q}\n</yeni_soru>\n\n"
        "Yukarıdaki kurallara göre JSON çıktısını üret:"
    )

    model_name = (settings.ROUTER_MODEL or settings.OLLAMA_MODEL or "qwen2.5:7b").strip()
    try:
        res = ollama.chat(
            model=model_name,
            messages=[
                {"role": "system", "content": relation_system_prompt},
                {"role": "user", "content": user_payload},
            ],
            format="json",
            options={
                "temperature": 0.0,
                "num_predict": 384,
                "num_ctx": 8192,
            },
        )
        raw_content = res.get("message", {}).get("content", "")
        parsed = json.loads(raw_content)

        is_related = bool(parsed.get("is_related", False))
        rel_type = str(parsed.get("relation_type") or ("topic_continuation" if is_related else "new_topic")).strip()
        cand_standalone = str(parsed.get("standalone_question") or safe_q).strip() or safe_q
        reason = str(parsed.get("reason") or "").strip()

        # İlişkisizse model yanlışlıkla soruyu değiştirmiş olsa bile orijinal temiz soruyu koru
        final_standalone = cand_standalone if is_related else safe_q

        return {
            "checked": True,
            "is_related": is_related,
            "relation_type": rel_type,
            "original_question": raw_q,
            "standalone_question": final_standalone,
            "reason": reason or ("Önceki soruyla bağlantılı takip sorusu." if is_related else "Önceki sohbetten bağımsız yeni konu."),
        }
    except Exception as exc:
        log_error(
            source="app.generation.relation_checker.analyze_question_relation",
            title="Bağlı Soru İlişki Analizi Hatası",
            error=exc,
            context={"question": safe_q[:250], "model": model_name},
            resolution="Hata durumunda soru olduğu gibi korundu ve sohbet geçmişi yedek olarak tutuldu.",
        )
        return {
            "checked": False,
            "is_related": True,
            "relation_type": "fallback",
            "original_question": raw_q,
            "standalone_question": safe_q,
            "reason": f"İlişki analizi yedek modu ({type(exc).__name__})",
        }
