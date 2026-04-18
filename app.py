from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from transformers import AutoTokenizer
import os

app = FastAPI()
tokenizer_cache: dict = {}


class TokenizeRequest(BaseModel):
    models: list[str]
    text: str


def get_tokenizer(model_name: str):
    if model_name not in tokenizer_cache:
        path = os.path.join(os.path.dirname(__file__), model_name)
        if os.path.isdir(path):
            tokenizer_cache[model_name] = AutoTokenizer.from_pretrained(path)
        else:
            tokenizer_cache[model_name] = AutoTokenizer.from_pretrained(model_name)
    return tokenizer_cache[model_name]


@app.post("/tokenize")
async def tokenize(req: TokenizeRequest):
    results = []
    for model in req.models:
        try:
            tok = get_tokenizer(model)
            enc = tok.encode(req.text)
            tokens = tok.convert_ids_to_tokens(enc)
            unique = set(tokens)

            token_lens = [len(t.replace("▁", "").replace("Ġ", "")) for t in tokens]
            avg_token_len = round(sum(token_lens) / len(token_lens), 2) if token_lens else 0
            max_token_len = max(token_lens) if token_lens else 0
            vocab_size = tok.vocab_size
            added_tokens = len(tok.added_tokens_encoder)

            results.append({
                "model": model,
                "token_count": len(enc),
                "char_count": len(req.text),
                "chars_per_token": round(len(req.text) / len(enc), 2) if enc else 0,
                "unique_tokens": len(unique),
                "unique_ratio": round(len(unique) / len(enc), 3) if enc else 0,
                "avg_token_len": avg_token_len,
                "max_token_len": max_token_len,
                "vocab_size": vocab_size,
                "added_tokens": added_tokens,
                "tokens": [{"token": t, "id": i} for t, i in zip(tokens[:300], enc[:300])],
            })
        except Exception as e:
            results.append({"model": model, "error": str(e)})
    return {"results": results}


@app.get("/", response_class=HTMLResponse)
async def index():
    return HTML


HTML = r"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Tokenizer Compare</title>
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

  :root {
    --glass-bg: rgba(255,255,255,0.12);
    --glass-border: rgba(255,255,255,0.22);
    --glass-shadow: 0 8px 32px rgba(0,0,0,0.12);
    --glass-inset: inset 0 1px 0 rgba(255,255,255,0.4);
    --blur: blur(40px) saturate(180%);
    --radius: 24px;
    --radius-sm: 16px;
  }

  * { margin:0; padding:0; box-sizing:border-box; }

  body {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    min-height: 100vh;
    color: #fff;
    overflow-x: hidden;
    background: #0a0a1a;
  }

  .bg-mesh {
    position: fixed; inset: 0; z-index: 0; overflow: hidden;
  }
  .bg-mesh .orb {
    position: absolute;
    border-radius: 50%;
    filter: blur(80px);
    opacity: 0.6;
    animation: orbFloat 20s ease-in-out infinite;
  }
  .bg-mesh .orb:nth-child(1) {
    width: 600px; height: 600px;
    background: radial-gradient(circle, #6e56cf, transparent 70%);
    top: -10%; left: -5%;
    animation-duration: 25s;
  }
  .bg-mesh .orb:nth-child(2) {
    width: 500px; height: 500px;
    background: radial-gradient(circle, #e84393, transparent 70%);
    top: 50%; right: -10%;
    animation-duration: 20s;
    animation-delay: -5s;
  }
  .bg-mesh .orb:nth-child(3) {
    width: 450px; height: 450px;
    background: radial-gradient(circle, #00b894, transparent 70%);
    bottom: -5%; left: 30%;
    animation-duration: 22s;
    animation-delay: -10s;
  }
  .bg-mesh .orb:nth-child(4) {
    width: 350px; height: 350px;
    background: radial-gradient(circle, #0984e3, transparent 70%);
    top: 20%; left: 50%;
    animation-duration: 18s;
    animation-delay: -7s;
  }

  @keyframes orbFloat {
    0%, 100% { transform: translate(0, 0) scale(1); }
    25% { transform: translate(60px, -40px) scale(1.1); }
    50% { transform: translate(-30px, 60px) scale(0.95); }
    75% { transform: translate(40px, 30px) scale(1.05); }
  }

  .container {
    position: relative; z-index: 1;
    max-width: 920px;
    margin: 0 auto;
    padding: 48px 20px 80px;
  }

  .header { text-align: center; margin-bottom: 44px; }
  .header h1 {
    font-size: 3rem;
    font-weight: 800;
    letter-spacing: -0.03em;
    background: linear-gradient(135deg, #fff 0%, rgba(255,255,255,0.7) 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 8px;
  }
  .header .subtitle {
    font-size: 1.05rem;
    font-weight: 400;
    color: rgba(255,255,255,0.55);
    letter-spacing: 0.01em;
  }

  .glass {
    background: rgba(255,255,255,0.08);
    backdrop-filter: var(--blur);
    -webkit-backdrop-filter: var(--blur);
    border: 1px solid var(--glass-border);
    border-radius: var(--radius);
    box-shadow: var(--glass-shadow), var(--glass-inset);
    position: relative;
    overflow: hidden;
  }
  .glass::before {
    content: '';
    position: absolute; inset: 0;
    background: linear-gradient(135deg, rgba(255,255,255,0.1) 0%, transparent 50%);
    pointer-events: none;
  }

  .input-panel { padding: 32px; margin-bottom: 28px; }

  .field-label {
    font-size: 0.78rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: rgba(255,255,255,0.5);
    margin-bottom: 10px;
    display: block;
  }

  .model-row { display: flex; gap: 10px; margin-bottom: 12px; }

  .glass-input {
    flex: 1;
    padding: 14px 18px;
    border: 1px solid rgba(255,255,255,0.15);
    border-radius: 14px;
    background: rgba(255,255,255,0.07);
    backdrop-filter: blur(10px);
    font-family: inherit;
    font-size: 0.95rem;
    color: #fff;
    outline: none;
    transition: all 0.3s ease;
  }
  .glass-input::placeholder { color: rgba(255,255,255,0.35); }
  .glass-input:focus {
    border-color: rgba(255,255,255,0.35);
    background: rgba(255,255,255,0.1);
    box-shadow: 0 0 0 4px rgba(255,255,255,0.08);
  }

  .btn {
    padding: 14px 22px;
    border: 1px solid rgba(255,255,255,0.15);
    border-radius: 14px;
    background: rgba(255,255,255,0.1);
    color: #fff;
    font-family: inherit;
    font-weight: 600;
    font-size: 0.9rem;
    cursor: pointer;
    transition: all 0.25s ease;
    white-space: nowrap;
    backdrop-filter: blur(10px);
  }
  .btn:hover {
    background: rgba(255,255,255,0.2);
    border-color: rgba(255,255,255,0.3);
    transform: translateY(-1px);
  }
  .btn:active { transform: translateY(0); }

  .tags { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 24px; min-height: 34px; }

  .tag {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 7px 14px;
    background: rgba(255,255,255,0.1);
    border: 1px solid rgba(255,255,255,0.18);
    border-radius: 100px;
    font-size: 0.82rem;
    font-weight: 500;
    color: rgba(255,255,255,0.9);
    animation: tagIn 0.3s cubic-bezier(0.34,1.56,0.64,1);
    backdrop-filter: blur(10px);
  }
  @keyframes tagIn {
    from { opacity:0; transform:scale(0.7); }
    to { opacity:1; transform:scale(1); }
  }
  .tag .x {
    cursor: pointer;
    width: 20px; height: 20px;
    border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    background: rgba(255,255,255,0.08);
    font-size: 0.7rem;
    transition: all 0.2s;
    color: rgba(255,255,255,0.6);
    line-height: 1;
  }
  .tag .x:hover { background: rgba(255,60,60,0.35); color:#fff; }

  textarea.glass-input { width: 100%; min-height: 130px; resize: vertical; line-height: 1.6; }

  .btn-run {
    margin-top: 22px;
    width: 100%;
    padding: 16px;
    border-radius: 16px;
    font-size: 1rem;
    font-weight: 700;
    letter-spacing: 0.01em;
    background: rgba(255,255,255,0.12);
    border: 1px solid rgba(255,255,255,0.2);
  }
  .btn-run:hover { background: rgba(255,255,255,0.22); }
  .btn-run:disabled { opacity: 0.4; cursor: not-allowed; transform: none !important; }

  .results { display: flex; flex-direction: column; gap: 20px; }

  .result-card {
    padding: 28px 30px;
    animation: cardIn 0.5s cubic-bezier(0.16,1,0.3,1) both;
  }
  @keyframes cardIn {
    from { opacity:0; transform:translateY(30px) scale(0.97); }
    to { opacity:1; transform:translateY(0) scale(1); }
  }

  .result-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 20px;
  }
  .model-name {
    font-size: 1.05rem;
    font-weight: 700;
    color: #fff;
    word-break: break-all;
    display: flex; align-items: center; gap: 10px;
  }
  .model-name .badge {
    font-size: 0.68rem;
    font-weight: 600;
    padding: 3px 10px;
    border-radius: 100px;
    background: rgba(255,255,255,0.12);
    border: 1px solid rgba(255,255,255,0.15);
    color: rgba(255,255,255,0.7);
    text-transform: uppercase;
    letter-spacing: 0.05em;
  }

  .stats-row {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(110px, 1fr));
    gap: 10px;
    margin-bottom: 10px;
  }

  .stat-pill {
    text-align: center;
    padding: 16px 8px 14px;
    background: rgba(255,255,255,0.06);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 18px;
    transition: all 0.25s;
  }
  .stat-pill:hover { background: rgba(255,255,255,0.1); border-color: rgba(255,255,255,0.2); }
  .stat-pill .val {
    font-size: 1.6rem;
    font-weight: 800;
    color: #fff;
    line-height: 1.1;
    letter-spacing: -0.02em;
  }
  .stat-pill .lbl {
    font-size: 0.68rem;
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: rgba(255,255,255,0.45);
    margin-top: 5px;
  }

  .bar-wrap {
    margin-top: 16px;
    height: 6px;
    background: rgba(255,255,255,0.06);
    border-radius: 3px;
    overflow: hidden;
  }
  .bar-fill {
    height: 100%;
    border-radius: 3px;
    background: linear-gradient(90deg, rgba(255,255,255,0.3), rgba(255,255,255,0.6));
    transition: width 0.8s cubic-bezier(0.16,1,0.3,1);
  }

  .toggle-tokens {
    background: none;
    border: 1px solid rgba(255,255,255,0.12);
    color: rgba(255,255,255,0.6);
    padding: 8px 16px;
    border-radius: 10px;
    font-family: inherit;
    font-size: 0.78rem;
    font-weight: 500;
    cursor: pointer;
    transition: all 0.2s;
    margin-top: 14px;
  }
  .toggle-tokens:hover { background: rgba(255,255,255,0.08); color: rgba(255,255,255,0.85); }

  .token-table {
    margin-top: 12px;
    max-height: 300px;
    overflow-y: auto;
    border-radius: 14px;
    display: none;
    background: rgba(0,0,0,0.15);
    border: 1px solid rgba(255,255,255,0.06);
  }
  .token-table.visible { display: block; }
  .token-table table { width:100%; border-collapse:collapse; font-size:0.8rem; }
  .token-table th {
    position: sticky; top:0;
    background: rgba(0,0,0,0.3);
    color: rgba(255,255,255,0.55);
    padding: 10px 14px;
    text-align: left;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    font-size: 0.68rem;
    backdrop-filter: blur(10px);
  }
  .token-table td {
    padding: 6px 14px;
    color: rgba(255,255,255,0.8);
    border-top: 1px solid rgba(255,255,255,0.04);
    font-family: 'SF Mono', 'Fira Code', 'Cascadia Code', monospace;
  }
  .token-table tr:hover td { background: rgba(255,255,255,0.04); }

  .error-card { border-color: rgba(255,80,80,0.3); background: rgba(255,50,50,0.08); }
  .error-card .model-name { color: #ff8a8a; }
  .error-msg { color: rgba(255,255,255,0.6); font-size:0.88rem; margin-top:6px; }

  .loading { text-align: center; padding: 48px; color: rgba(255,255,255,0.5); font-size: 0.95rem; }
  .spinner {
    width: 32px; height: 32px;
    border: 3px solid rgba(255,255,255,0.15);
    border-top-color: rgba(255,255,255,0.7);
    border-radius: 50%;
    animation: spin 0.8s linear infinite;
    margin: 0 auto 14px;
  }
  @keyframes spin { to { transform:rotate(360deg); } }

  .compare-section { margin-top: 28px; }
  .compare-table { width: 100%; border-collapse: separate; border-spacing: 0; font-size: 0.82rem; }
  .compare-table th {
    padding: 12px 16px;
    text-align: left;
    font-weight: 600;
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: rgba(255,255,255,0.5);
    border-bottom: 1px solid rgba(255,255,255,0.1);
  }
  .compare-table td {
    padding: 10px 16px;
    color: rgba(255,255,255,0.85);
    border-bottom: 1px solid rgba(255,255,255,0.05);
  }
  .compare-table tr:last-child td { border-bottom: none; }
  .compare-table .best { color: #55efc4; font-weight: 700; }
  .compare-table .worst { color: rgba(255,255,255,0.4); }

  ::-webkit-scrollbar { width: 5px; }
  ::-webkit-scrollbar-track { background: transparent; }
  ::-webkit-scrollbar-thumb { background: rgba(255,255,255,0.15); border-radius: 3px; }

  @media (max-width: 600px) {
    .header h1 { font-size: 2rem; }
    .container { padding: 28px 14px 60px; }
    .input-panel { padding: 22px; }
    .result-card { padding: 20px; }
    .stats-row { grid-template-columns: repeat(2, 1fr); }
  }
</style>
</head>
<body>

<div class="bg-mesh">
  <div class="orb"></div>
  <div class="orb"></div>
  <div class="orb"></div>
  <div class="orb"></div>
</div>

<div class="container">
  <div class="header">
    <h1>Tokenizer Compare</h1>
    <p class="subtitle">Сравни токенизаторы любых моделей с Hugging Face</p>
  </div>

  <div class="glass input-panel">
    <label class="field-label">Модели (Hugging Face ID)</label>
    <div class="model-row">
      <input class="glass-input" id="modelInput" type="text"
             placeholder="meta-llama/Llama-3.1-8B или Qwen/Qwen2.5-7B"
             autocomplete="off" />
      <button class="btn" onclick="addModel()">+ Добавить</button>
    </div>
    <div class="tags" id="tags"></div>

    <label class="field-label">Текст для токенизации</label>
    <textarea class="glass-input" id="textInput"
              placeholder="Вставьте или введите текст здесь..."></textarea>

    <button class="btn btn-run" id="btnRun" onclick="run()">Токенизировать</button>
  </div>

  <div id="results" class="results"></div>
</div>

<script>
const models = [];

document.getElementById('modelInput').addEventListener('keydown', e => {
  if (e.key === 'Enter') { e.preventDefault(); addModel(); }
});

function addModel() {
  const inp = document.getElementById('modelInput');
  const v = inp.value.trim();
  if (!v || models.includes(v)) return;
  models.push(v);
  inp.value = '';
  renderTags();
}

function removeModel(i) {
  models.splice(i, 1);
  renderTags();
}

function renderTags() {
  document.getElementById('tags').innerHTML = models.map((m, i) =>
    `<span class="tag">${esc(m)}<span class="x" onclick="removeModel(${i})">&times;</span></span>`
  ).join('');
}

function esc(s) {
  const d = document.createElement('div');
  d.textContent = s;
  return d.innerHTML;
}

async function run() {
  const text = document.getElementById('textInput').value;
  if (!models.length || !text) return;

  const btn = document.getElementById('btnRun');
  btn.disabled = true;
  const resEl = document.getElementById('results');
  resEl.innerHTML = '<div class="glass loading"><div class="spinner"></div>Загружаем токенизаторы...</div>';

  try {
    const resp = await fetch('/tokenize', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({models, text}),
    });
    const data = await resp.json();
    renderResults(data.results);
  } catch (e) {
    resEl.innerHTML = `<div class="glass error-card result-card"><div class="model-name">Ошибка</div><div class="error-msg">${esc(e.message)}</div></div>`;
  } finally {
    btn.disabled = false;
  }
}

function renderResults(results) {
  const ok = results.filter(r => !r.error);
  const errs = results.filter(r => r.error);

  const metrics = ['token_count', 'chars_per_token', 'unique_tokens', 'unique_ratio', 'avg_token_len', 'vocab_size'];
  const labels = {
    token_count: 'Токенов',
    chars_per_token: 'Chars/Token',
    unique_tokens: 'Уникальных',
    unique_ratio: 'Уникальность',
    avg_token_len: 'Ср. длина токена',
    vocab_size: 'Размер словаря',
  };
  const lowerBetter = new Set(['token_count', 'avg_token_len']);

  let bestWorst = {};
  if (ok.length > 1) {
    metrics.forEach(m => {
      const vals = ok.map(r => r[m]);
      const best = lowerBetter.has(m) ? Math.min(...vals) : Math.max(...vals);
      const worst = lowerBetter.has(m) ? Math.max(...vals) : Math.min(...vals);
      bestWorst[m] = {best, worst};
    });
  }

  let html = '';

  ok.forEach((r, i) => {
    const tokens = r.tokens || [];
    const rows = tokens.map(t =>
      `<tr><td>${esc(t.token)}</td><td>${t.id}</td></tr>`
    ).join('');

    html += `<div class="glass result-card" style="animation-delay:${i*0.08}s">
      <div class="result-header">
        <div class="model-name">${esc(r.model)}</div>
        <span class="badge">${r.vocab_size?.toLocaleString() || '?'} vocab</span>
      </div>
      <div class="stats-row">
        <div class="stat-pill"><div class="val">${r.token_count}</div><div class="lbl">Токенов</div></div>
        <div class="stat-pill"><div class="val">${r.char_count}</div><div class="lbl">Символов</div></div>
        <div class="stat-pill"><div class="val">${r.chars_per_token}</div><div class="lbl">Chars/Token</div></div>
        <div class="stat-pill"><div class="val">${r.unique_tokens}</div><div class="lbl">Уникальных</div></div>
        <div class="stat-pill"><div class="val">${(r.unique_ratio * 100).toFixed(1)}%</div><div class="lbl">Уникальность</div></div>
        <div class="stat-pill"><div class="val">${r.avg_token_len}</div><div class="lbl">Ср. длина</div></div>
      </div>
      <div class="bar-wrap"><div class="bar-fill" style="width:${Math.min(100, r.chars_per_token * 20)}%"></div></div>
      <button class="toggle-tokens" onclick="this.nextElementSibling.classList.toggle('visible')">
        Токены ▾
      </button>
      <div class="token-table">
        <table><thead><tr><th>Токен</th><th>ID</th></tr></thead><tbody>${rows}</tbody></table>
      </div>
    </div>`;
  });

  if (ok.length > 1) {
    html += `<div class="glass result-card compare-section" style="animation-delay:${ok.length*0.08}s">
      <div class="model-name" style="margin-bottom:16px">Сравнение</div>
      <table class="compare-table">
        <thead><tr><th>Метрика</th>`;
    ok.forEach(r => { html += `<th>${esc(r.model.split('/').pop())}</th>`; });
    html += '</tr></thead><tbody>';

    metrics.forEach(m => {
      if (ok.some(r => r[m] !== undefined)) {
        html += `<tr><td>${labels[m]}</td>`;
        ok.forEach(r => {
          const v = r[m];
          let cls = '';
          if (bestWorst[m]) {
            if (v === bestWorst[m].best) cls = 'best';
            else if (v === bestWorst[m].worst && ok.length > 1) cls = 'worst';
          }
          const display = m === 'unique_ratio' ? (v * 100).toFixed(1) + '%' :
                          typeof v === 'number' ? v.toLocaleString() : v;
          html += `<td class="${cls}">${display}</td>`;
        });
        html += '</tr>';
      }
    });
    html += '</tbody></table></div>';
  }

  errs.forEach((r, i) => {
    html += `<div class="glass error-card result-card" style="animation-delay:${(ok.length+i)*0.08}s">
      <div class="model-name">${esc(r.model)}</div>
      <div class="error-msg">${esc(r.error)}</div>
    </div>`;
  });

  document.getElementById('results').innerHTML = html;
}
</script>
</body>
</html>"""
