import json
import re
from typing import Any, Optional

import ollama

from app.core.config import settings
from app.core.error_logger import log_error

ROUTER_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_rag_documents",
            "description": (
                "Qdrant vektör veritabanında yüklü olan dokümanlarda (PDF, Word, PowerPoint, Excel, CSV, MD, TXT, "
                "ders kitapları, makaleler, yönetmelikler, vaka analizleri ve ders notları) bilgi arar. "
                "Kavramsal, akademik, teorik veya yüklü dosyaların içeriğiyle ilgili sorularda bu aracı çağır."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "rag_query": {
                        "type": "string",
                        "description": "Yüklü dokümanlarda aranacak odaklanmış soru veya alt sorular.",
                    },
                    "reason": {
                        "type": "string",
                        "description": "Bu sorunun neden doküman araması (RAG) gerektirdiğinin kısa nedeni.",
                    },
                },
                "required": ["rag_query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_company_postgres",
            "description": (
                "Anadolu Kurumsal Teknoloji ve Ticaret A.Ş.'nin canlı PostgreSQL veritabanında Text-to-SQL sorgusu çalıştırır. "
                "Şirketin 100 ticari ürünü (alış fiyatı, kâr marjı, satış fiyatı, stok), 500 cari hesabı (müşteri/tedarikçi borç, "
                "alacak, bakiye, şehir, adres), 25 çalışanı (ad-soyad, maaş, görev, departman, ev adresi, telefon, TC), "
                "12 satışçının son 5 yıllık (2022-2026) satış/kâr/hedef/prim performansı, aylık 1.000+ ticari alış-satış hareketi "
                "ve muhasebe kayıtları (gelir, mal alış, tahsilat, ödeme, maaş ve kira giderleri) sorulduğunda bu aracı çağır."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "db_question": {
                        "type": "string",
                        "description": "PostgreSQL şirket veritabanında SQL'e çevrilip yanıtlanacak doğal dil sorusu (soruda geçen özel kişi/ürün/cari isimlerini asla silmeden aynen koru).",
                    },
                    "reason": {
                        "type": "string",
                        "description": "Bu sorunun neden PostgreSQL şirket veritabanı gerektirdiğinin kısa nedeni.",
                    },
                },
                "required": ["db_question"],
            },
        },
    },
]


_COMPANY_DB_SIGNAL_RE = re.compile(
    r"\b(?:postgresql|postgre|veritaban\w*|şirketimiz\w*|firmamız\w*|satışçılar?\w*|satışçımız\w*|"
    r"çalışanlar?\w*|çalışanımız\w*|personel\w*|maaş\w*|ev\s+adres\w*|cari\s+hesap\w*|cariler\w*|"
    r"tedarikçi\s+(?:cari|ödeme|bakiye|hesap)\w*|muhasebe\w*|ticari\s+hareket\w*|"
    r"(?:gerçekleşen|yıllık|5\s+yıllık)\s+ciro\w*|(?:kazanılan|kazandığ\w*)\s+prim\w*|prim\s+tutar\w*|"
    r"net\s+k[aâ]r\w*|stok\s+miktar\w*|k[aâ]r\s+marj\w*|PER-\d{3}|URN-\d{3}|CRI-\d{4})\b",
    flags=re.IGNORECASE,
)

_DOC_RAG_SIGNAL_RE = re.compile(
    r"\b(?:doküman\w*|belge\w*|kitap\w*|ders\s+not\w*|pdf\w*|slayt\w*|sunum\w*|tablo\w*|"
    r"vaka\w*|shipping\s+wars|porter\w*|amazon\s+air|fedex|walmart|tps|dss|mis|ess|"
    r"veri\s+ambar\w*|data\s+warehouse|data\s+mart|hadoop|hdfs|mapreduce|nat|ipv4|encapsulation|"
    r"kapsülleme|segmentasyon|pınar\s+milk|iot)\b",
    flags=re.IGNORECASE,
)


def _split_numbered_items(question: str) -> list[str]:
    q = (question or "").strip()
    if re.search(r"(?:^|\s)1[\)\.]\s+", q) and re.search(r"(?:^|\s)2[\)\.]\s+", q):
        _, rest = re.split(r"(?:^|\s)1[\)\.]\s+", q, maxsplit=1)
        parts = re.split(r"(?:\s+|^)(?:[2-9]|[1-9]\d+)[\)\.]\s+", rest)
        return [p.strip() for p in parts if p and p.strip()]
    return [q] if q else []
def _extract_field(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _parse_tool_calls(message_obj: Any) -> list[dict[str, Any]]:
    """
    Ollama yanıtındaki native tool_calls listesini (veya model metin içinde JSON araç çağrısı
    döndürdüyse onu) standart [{'name': ..., 'arguments': {...}}] formatına çevirir.
    """
    parsed_calls: list[dict[str, Any]] = []
    raw_tool_calls = _extract_field(message_obj, "tool_calls") or []

    for tc in raw_tool_calls:
        fn = _extract_field(tc, "function")
        if not fn:
            continue
        name = str(_extract_field(fn, "name", "")).strip()
        args = _extract_field(fn, "arguments") or {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {}
        if not isinstance(args, dict):
            args = {}
        if name in ("search_rag_documents", "query_company_postgres"):
            parsed_calls.append({"name": name, "arguments": args})

    if parsed_calls:
        return parsed_calls

    # Yedek ayrıştırıcı: Model metin içinde JSON tool_call ürettiyse yakala
    content = str(_extract_field(message_obj, "content", "") or "").strip()
    if not content:
        return []

    for tool_name in ("search_rag_documents", "query_company_postgres"):
        if tool_name in content:
            arg_key = "rag_query" if tool_name == "search_rag_documents" else "db_question"
            parsed_calls.append({"name": tool_name, "arguments": {arg_key: ""}})

    return parsed_calls


def route_question_with_tools(
    question: str,
    loaded_documents: Optional[list[str]] = None,
    source_filter: Optional[str] = None,
    chat_history: Optional[list[dict]] = None,
) -> dict[str, Any]:
    """
    Soruya doğrudan cevap vermeye çalışmadan önce Ollama Function Calling (tools) ile
    sorunun nasıl çözüleceğine karar verir:
      - 'rag'      : Yalnızca Qdrant yüklü dokümanları (search_rag_documents)
      - 'postgres' : Yalnızca PostgreSQL şirket veritabanı Text-to-SQL (query_company_postgres)
      - 'hybrid'   : Hem RAG dokümanları hem PostgreSQL şirket veritabanı birlikte
    """
    clean_q = (question or "").strip()
    docs_list = loaded_documents or []
    docs_summary = ", ".join(docs_list[:20]) if docs_list else "(Henüz Qdrant'a yüklenmiş doküman yok)"

    history_hint = ""
    if chat_history:
        recent = chat_history[-2:]
        lines = [
            f"{'Kullanıcı' if m.get('role') == 'user' else 'Asistan'}: {str(m.get('content', ''))[:2000]}"
            for m in recent
        ]
        history_hint = "\nSon Sohbet Bağlamı:\n" + "\n".join(lines) + "\n"

    filter_hint = (
        f"\nNot: Kullanıcı arayüzde '{source_filter}' doküman filtresini seçmiş durumda.\n"
        if source_filter
        else ""
    )

    router_system_prompt = (
        "Sen bir Kurumsal Function Calling Yönlendiricisisin (Tool Router). "
        "KESİN KURAL: Kullanıcının sorusuna ASLA kendin cevap vermeye çalışma! "
        "Tek görevin, soruyu çözmek için aşağıdaki iki araçtan hangisinin veya her ikisinin çağrılması gerektiğine karar vermektir:\n\n"
        "1. `search_rag_documents`: Yüklü dokümanlar, PDF kitaplar, ders notları, teorik kavramlar, vaka analizleri "
        "(ör. MIS, TPS/DSS, Porter, NAT/IPv4, pazarlama segmentasyonu, Amazon/FedEx vb.) veya yüklenen dosyalarla ilgili sorular için çağır.\n"
        f"   - Şu an yüklü RAG dokümanları: {docs_summary}\n\n"
        "2. `query_company_postgres`: Şirketimizin (Anadolu Kurumsal Teknoloji ve Ticaret A.Ş.) canlı PostgreSQL veritabanındaki "
        "veriler için çağır:\n"
        "   - `urunler`: 100 ticari ürün, birim alış fiyatı, kâr marjı yüzdesi, birim satış fiyatı, stok miktarı\n"
        "   - `cariler`: 500 müşteri ve tedarikçi cari hesabı, borç, alacak, güncel bakiye, şehir, adres, vergi no\n"
        "   - `calisanlar`: 25 çalışan (12'si satışçı), ad-soyad, maaş, görev, departman, ev adresi, telefon, TC kimlik\n"
        "   - `ticari_hareketler`: 2026 yılı aylık 1.000+ ürün alış ve kârlı satış faturası, ciro ve net kâr\n"
        "   - `muhasebe_kayitlari`: Gelir, mal alış maliyeti, müşteri tahsilatı, tedarikçi ödemesi, maaş ve kira/operasyon gider fişleri\n"
        "   - `satisci_performans`: 12 satışçının son 5 yıllık (2022, 2023, 2024, 2025, 2026) hedef, ciro, net kâr, başarı oranı ve primleri\n\n"
        "3. İKİSİ BİRDEN (`search_rag_documents` VE `query_company_postgres` birlikte): Eğer kullanıcının sorusu "
        "hem yüklü dokümanlardaki bir bilgiyi/kavramı/kuralı HEM DE şirketimizin PostgreSQL veritabanındaki ürün/çalışan/maaş/cari/satış/muhasebe "
        "verilerini aynı anda içeriyorsa İKİ ARACI BİRDEN aynı yanıtta çağır!"
    )

    user_msg = f"{history_hint}{filter_hint}Kullanıcı Sorusu: {clean_q}"
    model_name = (settings.ROUTER_MODEL or settings.OLLAMA_MODEL or "qwen2.5:7b").strip()

    try:
        res = ollama.chat(
            model=model_name,
            messages=[
                {"role": "system", "content": router_system_prompt},
                {"role": "user", "content": user_msg},
            ],
            tools=ROUTER_TOOLS,
            options={
                "temperature": 0.0,
                "num_predict": 1024,
                "num_ctx": 8192,
            },
        )
        msg = _extract_field(res, "message")
        calls = _parse_tool_calls(msg)

        rag_queries: list[str] = []
        db_questions: list[str] = []
        reasons: list[str] = []

        for c in calls:
            args = c.get("arguments") or {}
            if c["name"] == "search_rag_documents":
                raw_rq = args.get("rag_query")
                if isinstance(raw_rq, dict):
                    raw_rq = raw_rq.get("rag_query") or clean_q
                rq = str(raw_rq or clean_q).strip() or clean_q
                rag_queries.append(rq)
                if args.get("reason"):
                    reasons.append(f"RAG: {args['reason']}")
            elif c["name"] == "query_company_postgres":
                raw_dq = args.get("db_question")
                if isinstance(raw_dq, dict):
                    raw_dq = raw_dq.get("db_question") or clean_q
                dq = str(raw_dq or clean_q).strip() or clean_q
                # Yönlendiricinin şemayı bilmeden sözde-SQL (SELECT ...) yazıp 'yil' gibi sütunları
                # düşürmesini önle; doğal dil sorusunu doğrudan Text-to-SQL motoruna ilet
                if re.match(r"^\s*(?:SELECT|WITH)\b", dq, flags=re.IGNORECASE):
                    dq = clean_q
                db_questions.append(dq)
                if args.get("reason"):
                    reasons.append(f"PostgreSQL: {args['reason']}")

        # Çok maddeli uzun sorularda (1) ... 2) ... 3) ...) model tek araç çağırdıysa veya
        # uzun argüman yüzünden araçlardan birini düşürdüyse madde bazlı hibrit tamamlama uygula
        numbered_parts = _split_numbered_items(clean_q)
        if len(numbered_parts) > 1:
            part_db = [p for p in numbered_parts if _COMPANY_DB_SIGNAL_RE.search(p)]
            part_rag = [
                p for p in numbered_parts
                if (p not in part_db) or _DOC_RAG_SIGNAL_RE.search(p)
            ]
            if part_db:
                if not db_questions or (len(db_questions) == 1 and db_questions[0] == clean_q):
                    db_questions = part_db
                else:
                    db_questions = part_db
                if not any(c["name"] == "query_company_postgres" for c in calls):
                    calls.append({"name": "query_company_postgres", "arguments": {"db_question": " ".join(part_db)}})
                    reasons.append("Çok maddeli sorudaki şirket veritabanı maddesi PostgreSQL'e yönlendirildi.")
            if part_rag and not rag_queries:
                rag_queries.extend(part_rag)
                calls.append({"name": "search_rag_documents", "arguments": {"rag_query": " ".join(part_rag)}})
                reasons.append("Çok maddeli sorudaki doküman maddeleri Qdrant RAG'a yönlendirildi.")
            elif part_db and rag_queries and len(rag_queries) == 1 and rag_queries[0] == clean_q and part_rag:
                # RAG sorgusundan saf PostgreSQL maddesini ayıkla ki Qdrant aday havuzunu kirletmesin
                rag_queries = part_rag
        elif _COMPANY_DB_SIGNAL_RE.search(clean_q) and not _DOC_RAG_SIGNAL_RE.search(clean_q) and not source_filter:
            # Tek maddeli soru açıkça şirket çalışanı/satışçısı/maaşı/adresi/cirosu/primi/carisi hakkındaysa
            # model yanlışlıkla RAG seçmiş olsa bile doğrudan PostgreSQL Text-to-SQL rotasına yönlendir
            if not db_questions:
                db_questions = [clean_q]
                calls = [{"name": "query_company_postgres", "arguments": {"db_question": clean_q}}]
                reasons = ["Şirket çalışan/satış/finans verisi algılandığı için doğrudan PostgreSQL seçildi."]
            rag_queries = []

        # Kullanıcı özellikle belirli bir dokümanı filtrelediyse ve model sadece DB seçtiyse;
        # doküman aramasını da koruyalım ki seçili belge göz ardı edilmesin (yalnızca birleştirme durumlarında)
        use_rag = bool(rag_queries)
        use_db = bool(db_questions)

        if not use_rag and not use_db:
            # Model araç çağırmadıysa varsayılan olarak güvenli RAG rotasına dön
            use_rag = True
            rag_queries = [clean_q]
            reasons.append("Araç çağrısı üretilmediği için varsayılan RAG araması seçildi.")

        if use_rag and use_db:
            route = "hybrid"
            badge = "🔀 Hibrit (RAG Doküman + PostgreSQL Veritabanı)"
        elif use_db:
            route = "postgres"
            badge = "🗄️ Şirket Veritabanı (PostgreSQL Text-to-SQL)"
        else:
            route = "rag"
            badge = "📚 Doküman Arama (Qdrant Hibrit RAG)"

        return {
            "route": route,
            "badge": badge,
            "use_rag": use_rag,
            "use_postgres": use_db,
            "rag_queries": rag_queries if use_rag else [],
            "db_questions": db_questions if use_db else [],
            "tool_calls": calls,
            "reason": " | ".join(reasons) if reasons else badge,
            "model": model_name,
        }
    except Exception as exc:
        log_error(
            source="app.retrieval.tool_router.route_question_with_tools",
            title="Function Calling Yönlendirici Hatası (Varsayılan RAG'a Geçildi)",
            error=exc,
            context={"question": clean_q[:250], "model": model_name},
            resolution="Yönlendirici hatasında kesinti olmaması için RAG rotası uygulandı.",
        )
        return {
            "route": "rag",
            "badge": "📚 Doküman Arama (Yedek Rota)",
            "use_rag": True,
            "use_postgres": False,
            "rag_queries": [clean_q],
            "db_questions": [],
            "tool_calls": [],
            "reason": f"Yönlendirici yedek modu ({type(exc).__name__})",
            "model": model_name,
        }
