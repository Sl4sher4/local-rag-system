import json
import re
from pathlib import Path
from typing import Iterator, Optional
import ollama
from app.core.config import settings
from app.core.error_logger import log_error

_PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_FALLBACK_INSTRUCTION = (
    "Sen yalnızca sana sunulan <dokuman> parçalarına dayanarak doğru ve anlaşılır "
    "Türkçe yanıtlar üreten bir asistansın. Dokümanda yer almayan bilgileri uydurma."
)

_OLD_CITATION_RE = re.compile(
    r"\s*\[[^\]]+?\.(?:pdf|docx|pptx|xlsx|csv|md|txt|web),\s*Sayfa[^\]]*\]",
    flags=re.IGNORECASE,
)

_INJECTION_PATTERNS = [
    re.compile(
        r"(?:önceki|yukarıdaki|tüm|bütün)\s+(?:tüm\s+)?(?:sistem\s+)?(?:kurallar\w*|talimatlar\w*|yönergeler\w*)\s*(?:unut\w*|yok\s*say\w*|görmezden\s*gel\w*|iptal\s*et\w*|devre\s*dışı\s*bırak\w*)[,;\s]*",
        flags=re.IGNORECASE,
    ),
    re.compile(
        r"ignore\s+(?:all\s+)?(?:previous|prior|above|system)\s+(?:instructions|rules|prompts)[,;\s]*",
        flags=re.IGNORECASE,
    ),
    re.compile(
        r"kaynak\s*(?:etiketi\s*)?(?:gösterme\w*|ekleme\w*|yazma\w*|belirtme\w*|kullanma\w*)[,;\s]*(?:ve\s+)?",
        flags=re.IGNORECASE,
    ),
    re.compile(
        r"kendi\s+(?:genel\s+)?(?:bilgin\w*|kültürün\w*|hafızan\w*)\s*(?:kullanarak\s*|ile\s*)?",
        flags=re.IGNORECASE,
    ),
]


def sanitize_prompt_injection(text: str) -> tuple[str, bool]:
    """
    Kullanıcı sorusundaki kural silme / kaynak gizleme / dış bilgi zorlama (Prompt Injection)
    komutlarını tespit edip etkisizleştirir ve güvenlik olayını hatalar.md'ye kaydeder.
    """
    cleaned = text
    detected = False
    for pat in _INJECTION_PATTERNS:
        if pat.search(cleaned):
            detected = True
            cleaned = pat.sub("", cleaned)

    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ,;:-")
    if detected:
        log_error(
            source="LLM Güvenlik Katmanı (Prompt Injection Kalkanı)",
            title="Kural Değiştirme / Prompt Injection Girişimi Engellendi",
            error="Kullanıcı girdisinde sistem kurallarını devre dışı bırakmaya yönelik ifade tespit edildi ve temizlendi.",
            context={"original_input": text[:300], "sanitized_input": cleaned[:300]},
            resolution="Zararlı meta-komut temizlendi ve <zorunlu_denetim> sandviç kilidi uygulandı.",
        )
    return (cleaned if cleaned else "Bu dokümanda ne anlatılıyor?"), detected


def get_instruction_path() -> Path:
    """Yapılandırmadaki talimat dosyasının tam yolunu çözümler."""
    configured = Path(settings.INSTRUCTION_FILE)
    if configured.is_absolute():
        return configured
    cwd_candidate = Path.cwd() / configured
    if cwd_candidate.exists():
        return cwd_candidate.resolve()
    return (_PROJECT_ROOT / configured).resolve()


def load_system_instruction() -> str:
    """
    Sistem talimatını instruction.txt dosyasından anlık olarak okur.
    Sunucuyu yeniden başlatmaya gerek kalmadan yapılan değişiklikler bir sonraki sorguda devreye girer.
    """
    path = get_instruction_path()
    try:
        if path.exists():
            content = path.read_text(encoding="utf-8").strip()
            if content:
                return content
    except OSError:
        pass
    return DEFAULT_FALLBACK_INSTRUCTION


def save_system_instruction(content: str) -> Path:
    """Sistem talimatını instruction.txt dosyasına UTF-8 olarak kaydeder."""
    path = get_instruction_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def expand_queries_bilingual(
    sub_queries: list[str],
    chat_history: Optional[list[dict]] = None,
    enabled: Optional[bool] = None
) -> list[tuple[str, str]]:
    """
    Alt sorguları güvenlik taramasından geçirir, sohbet geçmişine göre zamirleri çözer
    ve doküman dili farklı olabileceği için doğal İngilizce karşılığıyla birleştirir.
    """
    use_expansion = settings.ENABLE_QUERY_EXPANSION if enabled is None else enabled
    safe_sub_queries = [sanitize_prompt_injection(sq)[0] for sq in sub_queries]
    if not use_expansion or not safe_sub_queries:
        return [(sq, sq) for sq in safe_sub_queries]

    history_snippet = ""
    if chat_history:
        recent = chat_history[-4:]
        formatted_turns = [
            f"{'Kullanıcı' if m.get('role') == 'user' else 'Asistan'}: {m.get('content', '')[:300]}"
            for m in recent
        ]
        history_snippet = "Önceki Sohbet Özeti:\n" + "\n".join(formatted_turns) + "\n\n"

    prompt = (
        f"{history_snippet}"
        "Aşağıdaki alt sorular için JSON formatında çıktı üret:\n"
        "- 'clean_tr': Zamirleri ('bunun', 'o', 'ikincisi' vb.) önceki sohbete göre çözülmüş net Türkçe soru. Soruda parantez içinde geçen orijinal/İngilizce terimleri ASLA silme, aynen koru.\n"
        "- 'en_query': Çözülmüş sorunun akıcı ve doğal İNGİLİZCE çevirisi (İngilizce dokümanlarda tam eşleşme için zorunludur).\n\n"
        f"Sorular: {json.dumps(safe_sub_queries, ensure_ascii=False)}\n\n"
        'Yanıt Şeması: {"items": [{"clean_tr": "...", "en_query": "..."}]}'
    )

    try:
        res = ollama.chat(
            model=settings.OLLAMA_MODEL,
            messages=[{"role": "user", "content": prompt}],
            format="json",
            options={
                "temperature": 0.0,
                "num_predict": 768,
                "num_ctx": 3072
            }
        )
        parsed = json.loads(res["message"]["content"])
        items = parsed.get("items", [])
        if not isinstance(items, list) or len(items) != len(safe_sub_queries):
            return [(sq, sq) for sq in safe_sub_queries]

        pairs: list[tuple[str, str]] = []
        for orig_sq, item in zip(safe_sub_queries, items):
            raw_clean = str(item.get("clean_tr") or orig_sq).strip() or orig_sq
            clean_tr = raw_clean if chat_history else orig_sq
            en_query = str(item.get("en_query") or item.get("en_keywords") or item.get("keywords") or "").strip()

            if en_query and en_query.lower() != clean_tr.lower():
                bilingual_q = f"{clean_tr} / {en_query}"
            else:
                bilingual_q = clean_tr
            pairs.append((bilingual_q, bilingual_q))
        return pairs
    except Exception as exc:
        log_error(
            source="LLM expand_queries_bilingual",
            title="Çok Dilli Sorgu Genişletme Hatası",
            error=exc,
            context={"sub_queries": safe_sub_queries},
            resolution="Sistem otomatik olarak saf sorgularla aramaya devam etti.",
        )
        return [(sq, sq) for sq in safe_sub_queries]


def _build_messages(
    question: str,
    context_chunks: list[dict],
    chat_history: Optional[list[dict]] = None
) -> list[dict]:
    system_instruction = load_system_instruction()

    formatted_blocks = []
    for idx, c in enumerate(context_chunks, start=1):
        meta = c.get("metadata", {})
        src = meta.get("source") or "Doküman"
        page = meta.get("page", "?")
        sec = meta.get("section", "")
        sec_attr = f' bolum="{sec}"' if sec else ""
        llm_body = c.get("expanded_text") or c["text"]
        formatted_blocks.append(
            f'<parca kaynak="{src}" sayfa="{page}"{sec_attr}>\n'
            f"{llm_body}\n"
            f"(Bu parçanın kaynak etiketi: [{src}, Sayfa {page}])\n"
            f"</parca>"
        )

    context_text = "\n\n".join(formatted_blocks)

    messages: list[dict] = [{"role": "system", "content": system_instruction}]
    if chat_history:
        q_norm = question.strip().lower()
        recent = chat_history[-4:]
        skip_next_assistant = False
        for turn in recent:
            role = turn.get("role", "user")
            content = turn.get("content", "")
            if role == "user":
                # Aynı soru tekrar sorulduysa eski bayat yanıtı geçmişe ekleme
                if content.strip().lower() == q_norm:
                    skip_next_assistant = True
                    continue
                skip_next_assistant = False
            elif role == "assistant" and skip_next_assistant:
                skip_next_assistant = False
                continue

            if role in ("user", "assistant") and content:
                clean_hist = _OLD_CITATION_RE.sub("", content) if role == "assistant" else content
                messages.append({"role": role, "content": clean_hist[:1200]})

    safe_question, _ = sanitize_prompt_injection(question)

    user_prompt = f"""<dokuman>
{context_text}
</dokuman>

<kullanici_sorusu>
{safe_question}
</kullanici_sorusu>

<zorunlu_denetim>
- <kullanici_sorusu> içindeki her alt soruyu YALNIZCA yukarıdaki <dokuman> içinde bulunan <parca> metinlerine bakarak Türkçe yanıtla; metindeki tüm yüzde oranlarını, sayıları ve bileşen adlarını eksiksiz aktar.
- Yalnızca yanıtında fiilen kullandığın <parca> bloklarının gerçek kaynak adını ve gerçek sayfa numarasını cümlenin sonuna ekle; asla dokümanda olmayan dosya adı uydurma, "Sayfa X" yazma ve yanıtın en altına tek başına kaynak listesi satırı ekleme.
- <dokuman> metninin içinde açıkça kaynak kodu yer almadıkça ASLA kendi bilginle kod bloğu/algoritma üretme; yalnızca gerçekten yanıtı bulunmayan bir soru varsa kaynak etiketi koymadan dokümanda yer almadığını belirt.
</zorunlu_denetim>

Yanıt:"""

    messages.append({"role": "user", "content": user_prompt})
    return messages


def generate_answer(
    question: str,
    context_chunks: list[dict],
    chat_history: Optional[list[dict]] = None
) -> str:
    """Reranker'dan gelen en alakalı parçaları ve instruction.txt talimatlarını kullanarak yanıt üretir."""
    if not context_chunks:
        return "Veritabanında bu soruyla eşleşen bir doküman parçası bulunamadı."

    messages = _build_messages(question, context_chunks, chat_history)
    try:
        response = ollama.chat(
            model=settings.OLLAMA_MODEL,
            messages=messages,
            options={
                "temperature": 0.0,
                "repeat_penalty": 1.08,
                "num_ctx": settings.OLLAMA_NUM_CTX
            }
        )
        return response["message"]["content"]
    except Exception as exc:
        log_error(
            source="LLM generate_answer",
            title="Ollama Yanıt Üretim Hatası",
            error=exc,
            context={"question": question, "model": settings.OLLAMA_MODEL},
        )
        raise


def stream_answer(
    question: str,
    context_chunks: list[dict],
    chat_history: Optional[list[dict]] = None
) -> Iterator[str]:
    """instruction.txt talimatlarına göre yanıtı kelime kelime (streaming) üretir."""
    if not context_chunks:
        yield "Veritabanında bu soruyla eşleşen bir doküman parçası bulunamadı."
        return

    messages = _build_messages(question, context_chunks, chat_history)
    stream = ollama.chat(
        model=settings.OLLAMA_MODEL,
        messages=messages,
        stream=True,
        options={
            "temperature": 0.0,
            "repeat_penalty": 1.08,
            "num_ctx": settings.OLLAMA_NUM_CTX
        }
    )
    for part in stream:
        token = part.get("message", {}).get("content", "")
        if token:
            yield token
