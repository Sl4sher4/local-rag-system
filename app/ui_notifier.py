from typing import Optional
import requests
import streamlit as st
import streamlit.components.v1 as components


def _ensure_job_state() -> None:
    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []
    if "synced_job_ids" not in st.session_state:
        st.session_state["synced_job_ids"] = set()
    if "active_job_id" not in st.session_state:
        st.session_state["active_job_id"] = None


def ack_job(api_url: str, job_id: str) -> None:
    try:
        requests.post(f"{api_url}/ask/job/{job_id}/ack", timeout=3)
    except requests.RequestException:
        pass


def play_chime_html() -> None:
    """Tarayıcıda harici ses dosyası gerektirmeden WebAudio ile hoş bir bildirim zili çalar."""
    components.html(
        """
        <script>
        (function() {
          try {
            const AudioCtx = window.AudioContext || window.webkitAudioContext;
            if (!AudioCtx) return;
            const ctx = new AudioCtx();
            const notes = [523.25, 659.25, 783.99];
            notes.forEach((freq, i) => {
              const osc = ctx.createOscillator();
              const gain = ctx.createGain();
              osc.type = 'sine';
              osc.frequency.value = freq;
              gain.gain.setValueAtTime(0.14, ctx.currentTime + i * 0.11);
              gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + i * 0.11 + 0.35);
              osc.connect(gain);
              gain.connect(ctx.destination);
              osc.start(ctx.currentTime + i * 0.11);
              osc.stop(ctx.currentTime + i * 0.11 + 0.36);
            });
          } catch (e) {}
        })();
        </script>
        """,
        height=0,
    )


def apply_completed_job_to_session(api_url: str, job: dict) -> None:
    """Tamamlanmış arka plan işini ask_data ve chat_history içine yalnızca bir kez işler."""
    _ensure_job_state()
    job_id = job.get("job_id")
    if not job_id or job_id in st.session_state["synced_job_ids"]:
        return

    meta = dict(job.get("metadata") or {})
    meta["answer"] = job.get("answer", "")
    meta.setdefault("question", job.get("question", ""))
    st.session_state["ask_data"] = meta
    st.session_state["synced_job_ids"].add(job_id)

    if job.get("use_memory", True) and meta["answer"]:
        st.session_state["chat_history"].append({"role": "user", "content": meta["question"]})
        st.session_state["chat_history"].append({"role": "assistant", "content": meta["answer"]})

    if st.session_state.get("active_job_id") == job_id:
        st.session_state["active_job_id"] = None
    ack_job(api_url, job_id)


def sync_latest_job_into_session(api_url: str) -> Optional[dict]:
    """
    Kullanıcı Mayın Tarlası veya Veritabanı sayfasından Ana Sayfa'ya döndüğünde
    arka planda çalışan veya yeni tamamlanmış sorguyu otomatik yakalayıp ekrana yükler.
    """
    _ensure_job_state()
    try:
        res = requests.get(f"{api_url}/ask/jobs/latest", timeout=3)
        if res.status_code != 200:
            return None
        job = res.json()
    except requests.RequestException:
        return None

    job_id = job.get("job_id")
    status = job.get("status")
    if not job_id or status == "idle":
        return None

    if status == "running":
        if job_id not in st.session_state["synced_job_ids"]:
            st.session_state["active_job_id"] = job_id
        return job

    if status == "done" and job_id not in st.session_state["synced_job_ids"]:
        was_unnotified = not job.get("notified", False)
        apply_completed_job_to_session(api_url, job)
        if was_unnotified:
            st.toast("✅ Arka plandaki sorgunuz tamamlandı ve ekrana yüklendi!", icon="🔔")
        return job

    return job


def render_cross_page_job_watcher(api_url: str) -> None:
    """
    Diğer Streamlit sayfalarında (ör. Şirket Veritabanı) arka planda çalışan sorguyu
    2 saniyede bir kontrol edip tamamlandığında bildirim ve 'Yanıta Git' butonu gösteren parça.
    """
    _ensure_job_state()

    @st.fragment(run_every=2.0)
    def _watcher():
        try:
            res = requests.get(f"{api_url}/ask/jobs/latest", timeout=2)
            if res.status_code != 200:
                return
            job = res.json()
        except requests.RequestException:
            return

        job_id = job.get("job_id")
        status = job.get("status")
        if not job_id or status == "idle":
            return

        if status == "running":
            pct = max(1, min(99, int(job.get("percent", 5))))
            msg = job.get("message", "İşleniyor...")
            q_short = (job.get("question") or "")[:90]
            with st.container(border=True):
                st.progress(pct, text=f"⏳ Arka Plan Sorgusu Çalışıyor (%{pct}) — {msg}")
                st.caption(f"Soru: *{q_short}{'...' if len(job.get('question') or '') > 90 else ''}*")
        elif status == "done" and job_id not in st.session_state["synced_job_ids"]:
            if not job.get("notified", False):
                st.toast("🎉 Arka plandaki sorgunuz tamamlandı! Yanıtınız hazır.", icon="🔔")
                play_chime_html()
                ack_job(api_url, job_id)

            with st.container(border=True):
                c1, c2 = st.columns([4, 1])
                with c1:
                    st.success("🔔 **Arka plandaki sorgunuz tamamlandı!** Yanıtınız ve analiz tabloları hazır.")
                with c2:
                    if st.button("🔍 Yanıta Git", type="primary", use_container_width=True, key=f"goto_ans_{job_id}"):
                        apply_completed_job_to_session(api_url, job)
                        st.switch_page("ui.py")
        elif status == "error" and not job.get("notified", False):
            st.toast(f"⚠️ Arka plan sorgusunda hata: {job.get('error')}", icon="⚠️")
            ack_job(api_url, job_id)

    _watcher()
