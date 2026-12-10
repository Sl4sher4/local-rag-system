"""
FastAPI (Uvicorn) ve Streamlit arayüzünü tek terminalden sırayla başlatan,
modeller hazır olana kadar bekleyen ve tek Ctrl+C ile ikisini birden güvenli kapatan başlatıcı.

Kullanım:
    python run.py
"""

import importlib.util
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
API_HOST = "127.0.0.1"
API_PORT = 8000
UI_PORT = 8501


def resolve_python_executable() -> str:
    """
    PyTorch'u belleğe yüklemeden 1 milisaniyede (find_spec ile) paket kontrolü yapar.
    Mevcut yorumlayıcıda paketler eksikse sanal ortam veya sistem Python 3.12 yorumlayıcısını seçer.
    """
    has_pkgs = (
        importlib.util.find_spec("FlagEmbedding") is not None
        and importlib.util.find_spec("pymupdf4llm") is not None
    )
    if has_pkgs:
        return sys.executable

    candidates = [
        str(PROJECT_DIR / ".venv" / "Scripts" / "python.exe"),
        str(PROJECT_DIR / "venv" / "Scripts" / "python.exe"),
        os.path.expandvars(r"%LOCALAPPDATA%\Programs\Python\Python312\python.exe"),
        shutil.which("python") or "",
    ]
    for cand in candidates:
        if cand and os.path.isfile(cand) and os.path.normcase(cand) != os.path.normcase(sys.executable):
            return cand
    return sys.executable


def is_port_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) == 0


def wait_for_api_ready(proc: subprocess.Popen, timeout_sec: int = 300) -> bool:
    url = f"http://{API_HOST}:{API_PORT}/documents"
    start = time.monotonic()
    tick = 0
    while (time.monotonic() - start) < timeout_sec:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    return True
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        tick += 1
        if tick % 5 == 0:
            elapsed = int(time.monotonic() - start)
            print(f"   ⏳ Modeller hazırlanıyor, lütfen bekleyin... ({elapsed} sn)", flush=True)
        time.sleep(1.0)
    return False


def terminate_process(proc: subprocess.Popen | None, name: str) -> None:
    if proc is None or proc.poll() is not None:
        return
    print(f"\n[Kapatılıyor] {name} durduruluyor...", flush=True)
    proc.terminate()
    try:
        proc.wait(timeout=6)
    except subprocess.TimeoutExpired:
        proc.kill()


def main() -> int:
    print("=" * 68, flush=True)
    print("🚀 LOKAL HİBRİT RAG SİSTEMİ — TEK KOMUT BAŞLATICI", flush=True)
    print("=" * 68, flush=True)

    os.chdir(PROJECT_DIR)
    py_exe = resolve_python_executable()
    print(f"🐍 Seçilen Python: {py_exe}", flush=True)
    print(f"📂 Çalışma Dizini: {PROJECT_DIR}", flush=True)

    if "--check" in sys.argv:
        print("✅ Başlatıcı kontrolü başarılı!", flush=True)
        return 0

    clean_env = os.environ.copy()
    clean_env.pop("VIRTUAL_ENV", None)
    clean_env["PYTHONUNBUFFERED"] = "1"
    clean_env["PYTHONIOENCODING"] = "utf-8"

    api_proc: subprocess.Popen | None = None
    ui_proc: subprocess.Popen | None = None

    try:
        if is_port_open(API_HOST, API_PORT):
            print(
                f"\nℹ️  Port {API_PORT} üzerinde zaten açık bir FastAPI sunucusu bulundu; mevcut sunucu kullanılacak.",
                flush=True,
            )
        else:
            print(
                f"\n[1/2] FastAPI (Uvicorn) başlatılıyor ({API_HOST}:{API_PORT}) — Qdrant ve BGE modelleri yükleniyor...",
                flush=True,
            )
            api_proc = subprocess.Popen(
                [
                    py_exe,
                    "-u",
                    "-m",
                    "uvicorn",
                    "app.main:app",
                    "--host",
                    API_HOST,
                    "--port",
                    str(API_PORT),
                ],
                cwd=str(PROJECT_DIR),
                env=clean_env,
            )

            if not wait_for_api_ready(api_proc, timeout_sec=300):
                print("\n❌ FastAPI sunucusu başlatılamadı. Yukarıdaki hata çıktısını kontrol edin.", flush=True)
                return 1

        print(f"\n✅ FastAPI hazır! [2/2] Streamlit arayüzü açılıyor (http://localhost:{UI_PORT})...", flush=True)
        print("💡 Kapatmak için bu pencerede tek bir kez Ctrl + C yapmanız yeterlidir.\n", flush=True)

        ui_proc = subprocess.Popen(
            [
                py_exe,
                "-u",
                "-m",
                "streamlit",
                "run",
                "ui.py",
                "--server.port",
                str(UI_PORT),
            ],
            cwd=str(PROJECT_DIR),
            env=clean_env,
        )

        while True:
            if ui_proc.poll() is not None:
                break
            if api_proc is not None and api_proc.poll() is not None:
                print("\n⚠️ FastAPI süreci kapandı; arayüz durduruluyor.", flush=True)
                break
            time.sleep(1.0)

        return 0
    except KeyboardInterrupt:
        print("\n\n🛑 Kullanıcı durdurma isteği (Ctrl + C) alındı...", flush=True)
        return 0
    finally:
        terminate_process(ui_proc, "Streamlit Arayüzü")
        terminate_process(api_proc, "FastAPI (Uvicorn) ve Qdrant Kilidi")
        print("👋 Tüm servisler güvenli biçimde kapatıldı.", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
