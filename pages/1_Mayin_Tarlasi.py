import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(page_title="Mayın Tarlası — Mola Sayfası", page_icon="💣", layout="wide")

st.page_link("ui.py", label="⬅️ RAG Boru Hattı Ana Sayfasına Dön", icon="🔍")
st.title("💣 Mayın Tarlası — Mola & Odak Sayfası")
st.caption(
    "Büyük PDF/OCR yüklemeleri sırasında veya ders çalışırken kısa bir zihin molası! "
    "Sol tık: Hücre aç | Sağ tık (veya 🚩 Bayrak Modu): Bayrak koy | Açık sayıya tıkla: Çevresini hızlı aç."
)

MINESWEEPER_HTML = """
<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8" />
<style>
  :root {
    --bg: #0e1117;
    --panel: #1a1f2b;
    --border: #2d3648;
    --cell-closed: #263042;
    --cell-hover: #33415c;
    --cell-open: #141923;
    --accent: #ff4b4b;
    --text: #e6edf3;
  }
  * { box-sizing: border-box; user-select: none; font-family: 'Segoe UI', system-ui, sans-serif; }
  body {
    margin: 0; padding: 14px; background: var(--bg); color: var(--text);
    display: flex; flex-direction: column; align-items: center;
  }
  .toolbar {
    display: flex; flex-wrap: wrap; gap: 10px; align-items: center; justify-content: center;
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 10px 16px; margin-bottom: 14px; box-shadow: 0 6px 20px rgba(0,0,0,0.35);
  }
  select, button {
    background: #252d3d; color: var(--text); border: 1px solid #3b465e;
    border-radius: 8px; padding: 7px 13px; font-size: 14px; font-weight: 600;
    cursor: pointer; transition: all 0.15s ease;
  }
  select:hover, button:hover { background: #323d52; border-color: #566687; }
  button.active-flag { background: #7c2d12; border-color: #f97316; color: #ffedd5; }
  button.primary { background: #2563eb; border-color: #3b82f6; }
  button.primary:hover { background: #1d4ed8; }
  .stat {
    background: #111620; border: 1px solid var(--border); border-radius: 8px;
    padding: 6px 12px; font-size: 14px; font-weight: 700; min-width: 92px; text-align: center;
  }
  .status-banner {
    margin-bottom: 10px; font-size: 15px; font-weight: 600; min-height: 24px;
  }
  .board-wrap {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 12px; overflow: auto; max-width: 100%;
    box-shadow: 0 8px 26px rgba(0,0,0,0.4);
  }
  .job-monitor {
    display: none; width: 100%; max-width: 780px; margin-bottom: 14px;
    background: #172033; border: 1px solid #3b82f6; border-radius: 12px;
    padding: 12px 16px; box-shadow: 0 6px 20px rgba(37, 99, 235, 0.25);
    transition: all 0.25s ease;
  }
  .job-monitor.done {
    background: #0f291e; border-color: #22c55e;
    box-shadow: 0 0 24px rgba(34, 197, 94, 0.35);
    animation: pulseDone 1.4s ease-in-out 2;
  }
  .job-monitor.error {
    background: #2c1519; border-color: #ef4444;
  }
  @keyframes pulseDone {
    0%, 100% { transform: scale(1); }
    50% { transform: scale(1.015); }
  }
  .job-top {
    display: flex; justify-content: space-between; align-items: center; gap: 10px;
    font-size: 14px; font-weight: 700; margin-bottom: 8px;
  }
  .job-bar-bg {
    width: 100%; height: 9px; background: #0d1320; border-radius: 99px; overflow: hidden;
  }
  .job-bar-fill {
    height: 100%; width: 5%; background: linear-gradient(90deg, #3b82f6, #38bdf8);
    border-radius: 99px; transition: width 0.4s ease;
  }
  .job-monitor.done .job-bar-fill {
    background: linear-gradient(90deg, #16a34a, #4ade80); width: 100% !important;
  }
  .job-sub {
    margin-top: 7px; font-size: 12.5px; color: #94a3b8; line-height: 1.4;
  }
  .board {
    display: grid; gap: 3px; margin: 0 auto;
  }
  .cell {
    width: 30px; height: 30px; border-radius: 5px;
    display: flex; align-items: center; justify-content: center;
    font-weight: 800; font-size: 15px; cursor: pointer;
    background: var(--cell-closed); border: 1px solid #364359;
    transition: transform 0.06s ease, background 0.1s ease;
  }
  .cell:hover:not(.open) { background: var(--cell-hover); transform: scale(1.04); }
  .cell.open {
    background: var(--cell-open); border-color: #1f2735; cursor: default;
  }
  .cell.flagged { background: #3b2316; border-color: #c2410c; }
  .cell.mine-hit { background: #991b1b !important; border-color: #ef4444 !important; }
  .cell.mine-reveal { background: #3f1d28; }
  .n1 { color: #60a5fa; } .n2 { color: #4ade80; } .n3 { color: #f87171; }
  .n4 { color: #c084fc; } .n5 { color: #fb923c; } .n6 { color: #2dd4bf; }
  .n7 { color: #f472b6; } .n8 { color: #94a3b8; }
</style>
</head>
<body>
  <div id="bgJobCard" class="job-monitor">
    <div class="job-top">
      <span id="bgJobTitle">⏳ Arka Plan Sorgusu Çalışıyor...</span>
      <span id="bgJobPct">%0</span>
    </div>
    <div class="job-bar-bg"><div id="bgJobFill" class="job-bar-fill"></div></div>
    <div id="bgJobSub" class="job-sub"></div>
  </div>

  <div class="toolbar">
    <select id="difficulty" onchange="initGame()">
      <option value="easy">🟢 Kolay (9×9 — 10 Mayın)</option>
      <option value="medium" selected>🟡 Orta (16×16 — 40 Mayın)</option>
      <option value="hard">🔴 Zor (16×26 — 75 Mayın)</option>
    </select>
    <button class="primary" onclick="initGame()">🔄 Yeni Oyun</button>
    <button id="flagBtn" onclick="toggleFlagMode()">🚩 Bayrak Modu: Kapalı</button>
    <button id="notifBtn" onclick="requestDesktopNotif()" style="display:none;">🔔 Bildirim İzni Ver</button>
    <div class="stat">💣 <span id="minesLeft">40</span></div>
    <div class="stat">⏱️ <span id="timer">0</span> sn</div>
    <div class="stat">🏆 En İyi: <span id="bestTime">-</span></div>
  </div>

  <div class="status-banner" id="statusText">İlk tıklama her zaman güvenlidir. Bol şans!</div>
  <div class="board-wrap">
    <div class="board" id="board" oncontextmenu="return false;"></div>
  </div>

<script>
const CONFIGS = {
  easy:   { rows: 9,  cols: 9,  mines: 10 },
  medium: { rows: 16, cols: 16, mines: 40 },
  hard:   { rows: 16, cols: 26, mines: 75 }
};

let rows = 16, cols = 16, totalMines = 40;
let grid = [];
let firstClick = true;
let gameOver = false;
let flagMode = false;
let flagsPlaced = 0;
let revealedCount = 0;
let seconds = 0;
let timerId = null;
let currentLevel = 'medium';

function toggleFlagMode() {
  flagMode = !flagMode;
  const btn = document.getElementById('flagBtn');
  btn.textContent = flagMode ? '🚩 Bayrak Modu: AÇIK' : '🚩 Bayrak Modu: Kapalı';
  btn.classList.toggle('active-flag', flagMode);
}

function updateBestDisplay() {
  const best = localStorage.getItem('agy_mines_best_' + currentLevel);
  document.getElementById('bestTime').textContent = best ? (best + ' sn') : '-';
}

function initGame() {
  currentLevel = document.getElementById('difficulty').value;
  const cfg = CONFIGS[currentLevel];
  rows = cfg.rows; cols = cfg.cols; totalMines = cfg.mines;
  firstClick = true; gameOver = false; flagsPlaced = 0; revealedCount = 0;
  clearInterval(timerId); timerId = null; seconds = 0;

  document.getElementById('minesLeft').textContent = totalMines;
  document.getElementById('timer').textContent = '0';
  document.getElementById('statusText').textContent = 'İlk tıklama her zaman güvenlidir. Bol şans!';
  updateBestDisplay();

  grid = [];
  const boardEl = document.getElementById('board');
  boardEl.style.gridTemplateColumns = `repeat(${cols}, 30px)`;
  boardEl.innerHTML = '';

  for (let r = 0; r < rows; r++) {
    const rowArr = [];
    for (let c = 0; c < cols; c++) {
      const el = document.createElement('div');
      el.className = 'cell';
      el.addEventListener('click', () => onCellLeftClick(r, c));
      el.addEventListener('contextmenu', (e) => { e.preventDefault(); onCellRightClick(r, c); });
      boardEl.appendChild(el);
      rowArr.push({ r, c, mine: false, open: false, flag: false, adj: 0, el });
    }
    grid.push(rowArr);
  }
}

function neighbors(r, c) {
  const list = [];
  for (let dr = -1; dr <= 1; dr++) {
    for (let dc = -1; dc <= 1; dc++) {
      if (dr === 0 && dc === 0) continue;
      const nr = r + dr, nc = c + dc;
      if (nr >= 0 && nr < rows && nc >= 0 && nc < cols) list.push(grid[nr][nc]);
    }
  }
  return list;
}

function placeMinesSafe(safeR, safeC) {
  const forbidden = new Set();
  for (let dr = -1; dr <= 1; dr++) {
    for (let dc = -1; dc <= 1; dc++) {
      forbidden.add(`${safeR + dr},${safeC + dc}`);
    }
  }
  let placed = 0;
  while (placed < totalMines) {
    const rr = Math.floor(Math.random() * rows);
    const cc = Math.floor(Math.random() * cols);
    if (forbidden.has(`${rr},${cc}`) || grid[rr][cc].mine) continue;
    grid[rr][cc].mine = true;
    placed++;
  }
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      if (!grid[r][c].mine) {
        grid[r][c].adj = neighbors(r, c).filter(n => n.mine).length;
      }
    }
  }
}

function startTimer() {
  if (timerId) return;
  timerId = setInterval(() => {
    seconds++;
    document.getElementById('timer').textContent = seconds;
  }, 1000);
}

function onCellRightClick(r, c) {
  if (gameOver) return;
  const cell = grid[r][c];
  if (cell.open) return;
  cell.flag = !cell.flag;
  flagsPlaced += cell.flag ? 1 : -1;
  cell.el.classList.toggle('flagged', cell.flag);
  cell.el.textContent = cell.flag ? '🚩' : '';
  document.getElementById('minesLeft').textContent = totalMines - flagsPlaced;
}

function onCellLeftClick(r, c) {
  if (gameOver) return;
  const cell = grid[r][c];

  if (flagMode && !cell.open) {
    onCellRightClick(r, c);
    return;
  }
  if (cell.flag) return;

  if (firstClick) {
    firstClick = false;
    placeMinesSafe(r, c);
    startTimer();
  }

  // Açık bir sayıya tıklandığında çevresindeki bayrak sayısı eşitse komşuları otomatik aç (Chord)
  if (cell.open && cell.adj > 0) {
    const nbs = neighbors(r, c);
    const flaggedCount = nbs.filter(n => n.flag).length;
    if (flaggedCount === cell.adj) {
      nbs.forEach(n => { if (!n.open && !n.flag) revealCell(n.r, n.c); });
      checkWin();
    }
    return;
  }

  revealCell(r, c);
  checkWin();
}

function revealCell(r, c) {
  const start = grid[r][c];
  if (start.open || start.flag) return;

  if (start.mine) {
    start.open = true;
    start.el.classList.add('open', 'mine-hit');
    start.el.textContent = '💥';
    endGame(false);
    return;
  }

  const stack = [start];
  while (stack.length > 0) {
    const curr = stack.pop();
    if (curr.open || curr.flag || curr.mine) continue;
    curr.open = true;
    revealedCount++;
    curr.el.classList.add('open');
    if (curr.adj > 0) {
      curr.el.textContent = curr.adj;
      curr.el.classList.add('n' + curr.adj);
    } else {
      neighbors(curr.r, curr.c).forEach(n => {
        if (!n.open && !n.flag && !n.mine) stack.push(n);
      });
    }
  }
}

function checkWin() {
  if (gameOver) return;
  if (revealedCount === rows * cols - totalMines) {
    endGame(true);
  }
}

function endGame(won) {
  gameOver = true;
  clearInterval(timerId);
  if (won) {
    document.getElementById('statusText').textContent = `🎉 Tebrikler! Tüm mayınları ${seconds} saniyede temizledin!`;
    const key = 'agy_mines_best_' + currentLevel;
    const prev = localStorage.getItem(key);
    if (!prev || seconds < parseInt(prev, 10)) {
      localStorage.setItem(key, String(seconds));
      updateBestDisplay();
    }
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        if (grid[r][c].mine && !grid[r][c].flag) {
          grid[r][c].el.textContent = '🚩';
          grid[r][c].el.classList.add('flagged');
        }
      }
    }
    document.getElementById('minesLeft').textContent = '0';
  } else {
    document.getElementById('statusText').textContent = '💥 Mayına bastın! "Yeni Oyun" ile tekrar dene.';
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const cell = grid[r][c];
        if (cell.mine && !cell.open) {
          cell.el.classList.add('open', 'mine-reveal');
          cell.el.textContent = '💣';
        }
      }
    }
  }
}

initGame();

// --- OYUNU SIFIRLAMADAN ARKA PLAN SORGUSUNU İZLEYEN CANLI BİLDİRİM MOTORU ---
const API_BASE = 'http://127.0.0.1:8000';
let alertedJobIds = new Set();

if ('Notification' in window && Notification.permission === 'default') {
  document.getElementById('notifBtn').style.display = 'inline-block';
}

function requestDesktopNotif() {
  if (!('Notification' in window)) return;
  Notification.requestPermission().then(perm => {
    if (perm !== 'default') {
      document.getElementById('notifBtn').style.display = 'none';
    }
  });
}

function playSuccessChime() {
  try {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return;
    const ctx = new AudioCtx();
    [523.25, 659.25, 783.99, 1046.5].forEach((freq, idx) => {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = 'sine';
      osc.frequency.value = freq;
      gain.gain.setValueAtTime(0.16, ctx.currentTime + idx * 0.11);
      gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + idx * 0.11 + 0.38);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(ctx.currentTime + idx * 0.11);
      osc.stop(ctx.currentTime + idx * 0.11 + 0.40);
    });
  } catch (e) {}
}

async function pollBackgroundQuery() {
  try {
    const res = await fetch(API_BASE + '/ask/jobs/latest', { cache: 'no-store' });
    if (!res.ok) return;
    const job = await res.json();
    const card = document.getElementById('bgJobCard');
    if (!job || !job.job_id || job.status === 'idle') {
      return;
    }

    const titleEl = document.getElementById('bgJobTitle');
    const pctEl = document.getElementById('bgJobPct');
    const fillEl = document.getElementById('bgJobFill');
    const subEl = document.getElementById('bgJobSub');

    if (job.status === 'running') {
      card.style.display = 'block';
      card.className = 'job-monitor';
      const pct = Math.max(3, Math.min(99, job.percent || 5));
      titleEl.textContent = '⏳ Arka Planda Sorgunuz Çalışıyor: ' + (job.message || 'İşleniyor...');
      pctEl.textContent = '%' + pct;
      fillEl.style.width = pct + '%';
      const qPreview = (job.question || '').slice(0, 110);
      subEl.textContent = 'Soru: ' + qPreview + ((job.question || '').length > 110 ? '...' : '');
    } else if (job.status === 'done') {
      if (!job.notified || !alertedJobIds.has(job.job_id)) {
        card.style.display = 'block';
        card.className = 'job-monitor done';
        titleEl.textContent = '🎉🔔 SORGUNUZ TAMAMLANDI! Yanıtınız Hazır.';
        pctEl.textContent = '%100';
        fillEl.style.width = '100%';
        const ansPreview = (job.answer || '').replace(/\\s+/g, ' ').slice(0, 165);
        subEl.innerHTML = '<strong>Özet:</strong> ' + ansPreview +
          '... <br/>👉 Sol üstteki <strong>"⬅️ RAG Boru Hattı Ana Sayfasına Dön"</strong> bağlantısına tıkladığınızda tam yanıt ve tablolar otomatik açılır!';
      }
      if (!job.notified && !alertedJobIds.has(job.job_id)) {
        alertedJobIds.add(job.job_id);
        playSuccessChime();
        if ('Notification' in window && Notification.permission === 'granted') {
          new Notification('✅ RAG & PostgreSQL Sorgunuz Tamamlandı!', {
            body: (job.answer || 'Yanıtınız hazır, ana sekmeye dönebilirsiniz.').slice(0, 140)
          });
        }
        fetch(API_BASE + '/ask/job/' + job.job_id + '/ack', { method: 'POST' }).catch(() => {});
      }
    } else if (job.status === 'error' && !job.notified) {
      card.style.display = 'block';
      card.className = 'job-monitor error';
      titleEl.textContent = '⚠️ Arka Plan Sorgusunda Hata Oluştu';
      pctEl.textContent = 'Hata';
      subEl.textContent = job.error || 'Bilinmeyen hata';
      fetch(API_BASE + '/ask/job/' + job.job_id + '/ack', { method: 'POST' }).catch(() => {});
    }
  } catch (e) {}
}

pollBackgroundQuery();
setInterval(pollBackgroundQuery, 1500);
</script>
</body>
</html>
"""

components.html(MINESWEEPER_HTML, height=760, scrolling=True)
