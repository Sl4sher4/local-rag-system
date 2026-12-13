import json
import threading
import uuid
from typing import Any, Optional

from app.db.postgres import CompanyPostgresDB, company_db

CHAT_SCHEMA_SQL = """
CREATE SCHEMA IF NOT EXISTS app_meta;

CREATE TABLE IF NOT EXISTS app_meta.sohbet_oturumlari (
    session_id VARCHAR(40) PRIMARY KEY,
    baslik VARCHAR(180) NOT NULL DEFAULT 'Yeni Sohbet',
    olusturulma_zamani TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    guncellenme_zamani TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS app_meta.sohbet_mesajlari (
    mesaj_id BIGSERIAL PRIMARY KEY,
    session_id VARCHAR(40) NOT NULL REFERENCES app_meta.sohbet_oturumlari(session_id) ON DELETE CASCADE,
    rol VARCHAR(20) NOT NULL CHECK (rol IN ('user', 'assistant')),
    icerik TEXT NOT NULL,
    metadata_json JSONB,
    olusturulma_zamani TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_sohbet_mesaj_oturum
    ON app_meta.sohbet_mesajlari(session_id, mesaj_id);
"""


def _auto_title_from_question(question: str, max_len: int = 62) -> str:
    cleaned = " ".join((question or "").strip().split())
    if not cleaned:
        return "Yeni Sohbet"
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 1].rstrip() + "…"


class PersistentChatStore:
    """
    Sohbet geçmişini tarayıcı yenilense veya uygulama kapatılıp açılsa bile korumak için
    PostgreSQL 'app_meta' şeması altında saklayan iş parçacığı güvenli oturum yöneticisi.
    Not: 'public' şeması yalnızca kurumsal ticari tablolara ayrıldığı için Text-to-SQL şemasını kirletmez.
    """

    def __init__(self, db: Optional[CompanyPostgresDB] = None) -> None:
        self._db = db or company_db
        self._lock = threading.Lock()
        self._initialized_uris: set[str] = set()

    def _get_conn(self):
        return self._db.connect()

    def ensure_schema(self) -> None:
        uri = self._db.get_uri()
        if uri in self._initialized_uris:
            return
        with self._lock:
            if uri in self._initialized_uris:
                return
            conn = self._get_conn()
            try:
                conn.autocommit = False
                with conn.cursor() as cur:
                    cur.execute(CHAT_SCHEMA_SQL)
                conn.commit()
                self._initialized_uris.add(uri)
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def create_session(self, title: Optional[str] = None, session_id: Optional[str] = None) -> dict[str, Any]:
        self.ensure_schema()
        sid = (session_id or uuid.uuid4().hex[:16]).strip()
        clean_title = (title or "").strip()[:180] or "Yeni Sohbet"
        conn = self._get_conn()
        try:
            conn.autocommit = False
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO app_meta.sohbet_oturumlari (session_id, baslik)
                    VALUES (%s, %s)
                    ON CONFLICT (session_id) DO UPDATE
                        SET guncellenme_zamani = NOW()
                    RETURNING session_id, baslik, olusturulma_zamani, guncellenme_zamani;
                    """,
                    (sid, clean_title),
                )
                row = cur.fetchone()
            conn.commit()
            return {
                "session_id": row[0],
                "title": row[1],
                "message_count": 0,
                "turn_count": 0,
                "created_at": row[2].isoformat() if row[2] else None,
                "updated_at": row[3].isoformat() if row[3] else None,
            }
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def list_sessions(self, limit: int = 40) -> list[dict[str, Any]]:
        self.ensure_schema()
        safe_limit = max(1, min(int(limit), 200))
        conn = self._get_conn()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT
                        s.session_id,
                        s.baslik,
                        COUNT(m.mesaj_id) AS msg_cnt,
                        s.olusturulma_zamani,
                        s.guncellenme_zamani
                    FROM app_meta.sohbet_oturumlari s
                    LEFT JOIN app_meta.sohbet_mesajlari m ON m.session_id = s.session_id
                    GROUP BY s.session_id, s.baslik, s.olusturulma_zamani, s.guncellenme_zamani
                    ORDER BY s.guncellenme_zamani DESC
                    LIMIT %s;
                    """,
                    (safe_limit,),
                )
                rows = cur.fetchall()
            return [
                {
                    "session_id": r[0],
                    "title": r[1],
                    "message_count": int(r[2] or 0),
                    "turn_count": int(r[2] or 0) // 2,
                    "created_at": r[3].isoformat() if r[3] else None,
                    "updated_at": r[4].isoformat() if r[4] else None,
                }
                for r in rows
            ]
        finally:
            conn.close()

    def get_session(self, session_id: str) -> Optional[dict[str, Any]]:
        self.ensure_schema()
        sid = (session_id or "").strip()
        if not sid:
            return None
        conn = self._get_conn()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT session_id, baslik, olusturulma_zamani, guncellenme_zamani
                    FROM app_meta.sohbet_oturumlari
                    WHERE session_id = %s;
                    """,
                    (sid,),
                )
                s_row = cur.fetchone()
                if not s_row:
                    return None

                cur.execute(
                    """
                    SELECT mesaj_id, rol, icerik, metadata_json, olusturulma_zamani
                    FROM app_meta.sohbet_mesajlari
                    WHERE session_id = %s
                    ORDER BY mesaj_id ASC;
                    """,
                    (sid,),
                )
                m_rows = cur.fetchall()

            messages: list[dict[str, Any]] = []
            chat_history: list[dict[str, str]] = []
            last_ask_data: Optional[dict[str, Any]] = None

            for m_id, rol, icerik, meta_obj, m_ts in m_rows:
                parsed_meta = (
                    json.loads(meta_obj)
                    if isinstance(meta_obj, str)
                    else (meta_obj if isinstance(meta_obj, dict) else None)
                )
                messages.append(
                    {
                        "message_id": int(m_id),
                        "role": rol,
                        "content": icerik,
                        "metadata": parsed_meta,
                        "created_at": m_ts.isoformat() if m_ts else None,
                    }
                )
                chat_history.append({"role": rol, "content": icerik})
                if rol == "assistant" and parsed_meta:
                    last_ask_data = dict(parsed_meta)
                    last_ask_data.setdefault("answer", icerik)

            return {
                "session_id": s_row[0],
                "title": s_row[1],
                "message_count": len(messages),
                "turn_count": len(messages) // 2,
                "created_at": s_row[2].isoformat() if s_row[2] else None,
                "updated_at": s_row[3].isoformat() if s_row[3] else None,
                "messages": messages,
                "chat_history": chat_history,
                "last_ask_data": last_ask_data,
            }
        finally:
            conn.close()

    def append_turn(
        self,
        session_id: str,
        question: str,
        answer: str,
        metadata: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Kullanıcı sorusunu ve asistan yanıtını (tüm RAG/SQL/grafik meta verisiyle) kalıcı olarak kaydeder."""
        self.ensure_schema()
        sid = (session_id or "").strip() or uuid.uuid4().hex[:16]
        q_txt = (question or "").strip()
        a_txt = (answer or "").strip()
        if not q_txt or not a_txt:
            raise ValueError("Kaydedilecek soru ve yanıt boş olamaz.")

        auto_title = _auto_title_from_question(q_txt)
        meta_json_str = json.dumps(metadata, ensure_ascii=False, default=str) if metadata is not None else None

        conn = self._get_conn()
        try:
            conn.autocommit = False
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO app_meta.sohbet_oturumlari (session_id, baslik)
                    VALUES (%s, %s)
                    ON CONFLICT (session_id) DO UPDATE
                        SET baslik = CASE
                                WHEN app_meta.sohbet_oturumlari.baslik = 'Yeni Sohbet' THEN EXCLUDED.baslik
                                ELSE app_meta.sohbet_oturumlari.baslik
                            END,
                            guncellenme_zamani = NOW();
                    """,
                    (sid, auto_title),
                )
                cur.execute(
                    """
                    INSERT INTO app_meta.sohbet_mesajlari (session_id, rol, icerik, metadata_json)
                    VALUES (%s, 'user', %s, NULL);
                    """,
                    (sid, q_txt),
                )
                cur.execute(
                    """
                    INSERT INTO app_meta.sohbet_mesajlari (session_id, rol, icerik, metadata_json)
                    VALUES (%s, 'assistant', %s, %s::jsonb);
                    """,
                    (sid, a_txt, meta_json_str),
                )
            conn.commit()
            return {"session_id": sid, "saved": True}
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def rename_session(self, session_id: str, title: str) -> bool:
        self.ensure_schema()
        sid = (session_id or "").strip()
        clean_t = (title or "").strip()[:180]
        if not sid or not clean_t:
            return False
        conn = self._get_conn()
        try:
            conn.autocommit = False
            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE app_meta.sohbet_oturumlari
                    SET baslik = %s, guncellenme_zamani = NOW()
                    WHERE session_id = %s;
                    """,
                    (clean_t, sid),
                )
                updated = cur.rowcount > 0
            conn.commit()
            return updated
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def delete_session(self, session_id: str) -> bool:
        self.ensure_schema()
        sid = (session_id or "").strip()
        if not sid:
            return False
        conn = self._get_conn()
        try:
            conn.autocommit = False
            with conn.cursor() as cur:
                cur.execute("DELETE FROM app_meta.sohbet_oturumlari WHERE session_id = %s;", (sid,))
                deleted = cur.rowcount > 0
            conn.commit()
            return deleted
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()


chat_store = PersistentChatStore()
