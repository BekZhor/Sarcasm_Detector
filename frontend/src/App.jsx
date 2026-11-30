import { useEffect, useState } from "react";

// Put these 4 files into your project's /public folder
const IMG = {
  logo: "/logo.png",
  idle: "/panda-idle.png",
  happy: "/panda-happy.png",
  angry: "/panda-angry.png",
};

const MAX_LEN = 400;

// The backend may return "sarcastic" / "not sarcastic" / true / 1 ... — handle the common cases.
// If your /api/predict returns something else, adjust this function.
function isSarcastic(result) {
  if (typeof result === "boolean") return result;
  if (typeof result === "number") return result === 1;
  const s = String(result).toLowerCase().trim();
  if (/\b(not|non|no)\b|не\s|^0$|false/.test(s)) return false;
  return /sarcas|^1$|true|сарказм/.test(s);
}

const css = `
  @import url("https://fonts.googleapis.com/css2?family=Jersey+10&display=swap");

  html, body, #root { margin: 0; min-height: 100%; }
  * { box-sizing: border-box; }

  :root {
    --bg: #14101f;
    --panel: #221a38;
    --panel-2: #2d2350;
    --line: #5b46a0;
    --violet: #8b5cf6;
    --violet-dark: #5b2fc9;
    --violet-light: #c4b5fd;
    --cream: #f3ecff;
  }

  .sd-page {
    min-height: 100vh;
    width: 100%;
    background-color: var(--bg);
    background-image: url("/logo-pattern.png");
    background-size: 170px 170px;
    color: var(--cream);
    font-family: "Jersey 10", sans-serif;
    display: flex;
    justify-content: center;
    padding: 28px 24px 48px;
  }
  .sd-wrap { width: 100%; max-width: 1100px; }

  /* ---------- header ---------- */
  .sd-header {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 22px;
    margin-bottom: 28px;
  }
  .sd-logo { height: 84px; image-rendering: pixelated; }
  .sd-title {
    margin: 0;
    font-weight: 400;
    font-size: 84px;
    line-height: 0.95;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: var(--cream);
    text-shadow: 4px 4px 0 var(--violet), 8px 8px 0 var(--violet-dark);
  }

  /* ---------- main screen ---------- */
  .sd-main {
    display: grid;
    grid-template-columns: 1fr 300px;
    gap: 40px;
    align-items: start;
  }
  .sd-label {
    font-size: 26px;
    letter-spacing: 3px;
    color: var(--violet-light);
    text-transform: uppercase;
    margin: 0 0 10px;
  }
  .sd-field + .sd-field { margin-top: 24px; }

  .sd-select-wrap { position: relative; max-width: 560px; }
  .sd-select {
    width: 100%;
    appearance: none;
    -webkit-appearance: none;
    background: var(--panel);
    color: var(--cream);
    border: 4px solid var(--line);
    border-radius: 0;
    padding: 10px 48px 10px 16px;
    font-family: inherit;
    font-size: 28px;
    cursor: pointer;
    box-shadow: 4px 4px 0 #0c0916;
  }
  .sd-select:focus { outline: none; border-color: var(--violet-light); }
  .sd-select option { background: var(--panel); color: var(--cream); }
  .sd-select-wrap::after {
    content: "";
    position: absolute;
    right: 18px;
    top: 50%;
    width: 12px; height: 12px;
    margin-top: -9px;
    border-right: 4px solid var(--violet-light);
    border-bottom: 4px solid var(--violet-light);
    transform: rotate(45deg);
    pointer-events: none;
  }

  .sd-hint {
    margin-top: 10px;
    font-size: 22px;
    color: #9a8cc4;
    min-height: 22px;
  }

  .sd-textbox {
    position: relative;
    background: var(--panel);
    border: 4px solid var(--cream);
    box-shadow: 4px 4px 0 #0c0916;
  }
  .sd-textarea {
    display: block;
    width: 100%;
    height: 280px;
    resize: none;
    background: transparent;
    border: none;
    outline: none;
    color: var(--cream);
    font-family: inherit;
    font-size: 30px;
    line-height: 1.2;
    padding: 18px 20px 52px;
  }
  .sd-textarea::placeholder { color: #8b7bb8; }
  .sd-textbox-foot {
    position: absolute;
    left: 20px; right: 20px; bottom: 12px;
    display: flex;
    justify-content: space-between;
    font-size: 22px;
    color: #9a8cc4;
    pointer-events: none;
  }

  .sd-btn {
    display: block;
    margin: 28px auto 0;
    min-width: 260px;
    padding: 12px 40px 8px;
    border: none;
    border-radius: 0;
    background: var(--violet);
    color: #fff;
    font-family: inherit;
    font-size: 40px;
    letter-spacing: 4px;
    text-transform: uppercase;
    cursor: pointer;
    box-shadow: 0 8px 0 var(--violet-dark);
    transition: transform 0.05s, box-shadow 0.05s;
  }
  .sd-btn:hover:not(:disabled) { background: #9d75f8; }
  .sd-btn:active:not(:disabled) { transform: translateY(6px); box-shadow: 0 2px 0 var(--violet-dark); }
  .sd-btn:disabled { background: #4a3d72; color: #8d80b5; box-shadow: 0 8px 0 #2d2350; cursor: not-allowed; }

  .sd-error {
    margin-top: 26px;
    text-align: center;
    font-size: 26px;
    color: #ff9aa8;
  }

  /* ---------- mascot + speech bubble ---------- */
  .sd-mascot-col {
    display: flex;
    flex-direction: column;
    align-items: center;
    padding-top: 4px;
  }
  .sd-bubble {
    position: relative;
    background: var(--cream);
    color: #1b1230;
    border: 4px solid #1b1230;
    box-shadow: 4px 4px 0 #0c0916;
    padding: 14px 18px 10px;
    text-align: center;
    font-size: 30px;
    line-height: 1.05;
    max-width: 300px;
  }
  .sd-bubble::after {
    content: "";
    position: absolute;
    left: 50%; bottom: -20px;
    width: 16px; height: 16px;
    margin-left: -8px;
    background: var(--cream);
    border-right: 4px solid #1b1230;
    border-bottom: 4px solid #1b1230;
  }
  .sd-panda {
    display: block;
    width: 220px;
    margin-top: 32px;
    image-rendering: pixelated;
  }
  .sd-shadow {
    width: 170px; height: 14px;
    margin-top: 4px;
    background: rgba(0, 0, 0, 0.35);
  }

  /* ---------- bouncing dots (loading) ---------- */
  .sd-dots {
    display: inline-flex;
    align-items: center;
    gap: 9px;
    height: 1em;
    vertical-align: middle;
  }
  .sd-dots i {
    display: block;
    width: 10px;
    height: 10px;
    background: currentColor;
    animation: sd-dot 0.8s steps(4) infinite;
  }
  .sd-dots i:nth-child(2) { animation-delay: 0.15s; }
  .sd-dots i:nth-child(3) { animation-delay: 0.3s; }
  @keyframes sd-dot {
    0%, 100% { transform: translateY(8px); }
    50% { transform: translateY(-8px); }
  }

  /* ---------- result window (modal) ---------- */
  .sd-overlay {
    position: fixed;
    inset: 0;
    z-index: 50;
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 20px;
    background: rgba(10, 7, 20, 0.74);
    animation: sd-fade 0.15s steps(3);
  }
  .sd-modal {
    position: relative;
    width: min(460px, 100%);
    max-height: 90vh;
    overflow-y: auto;
    padding: 30px 24px 28px;
    display: flex;
    flex-direction: column;
    align-items: center;
    background: var(--panel);
    border: 4px solid var(--cream);
    box-shadow: 8px 8px 0 #0c0916;
    animation: sd-pop 0.2s steps(4);
  }
  .sd-close {
    position: absolute;
    top: 6px;
    right: 14px;
    background: none;
    border: none;
    padding: 0;
    color: var(--violet-light);
    font-family: inherit;
    font-size: 44px;
    line-height: 1;
    cursor: pointer;
  }
  .sd-close:hover { color: #fff; }
  .sd-modal .sd-bubble { font-size: 34px; max-width: 100%; padding: 14px 22px 10px; }
  .sd-modal .sd-panda { width: 190px; margin-top: 30px; }
  .sd-modal .sd-shadow { width: 140px; }
  .sd-modal .sd-btn { margin-top: 22px; min-width: 200px; font-size: 34px; }
  .sd-quote {
    margin-top: 22px;
    max-width: 100%;
    max-height: 120px;
    overflow-y: auto;
    text-align: center;
    font-size: 25px;
    line-height: 1.15;
    color: var(--violet-light);
    word-break: break-word;
  }
  .sd-score {
    margin-top: 8px;
    text-align: center;
    font-size: 22px;
    letter-spacing: 1px;
    color: #9a8cc4;
    text-transform: uppercase;
  }
  @keyframes sd-fade { from { opacity: 0; } to { opacity: 1; } }
  @keyframes sd-pop  { from { transform: scale(0.85); } to { transform: scale(1); } }

  @keyframes sd-bounce { 0%,100% { transform: translateY(0); } 50% { transform: translateY(-12px); } }
  @keyframes sd-shake  { 0%,100% { transform: translateX(0); } 20% { transform: translateX(-8px); } 40% { transform: translateX(8px); } 60% { transform: translateX(-6px); } 80% { transform: translateX(6px); } }
  .sd-anim-happy { animation: sd-bounce 0.9s steps(4) infinite; }
  .sd-anim-angry { animation: sd-shake 0.5s steps(5) 2; }

  @media (max-width: 820px) {
    .sd-header { flex-direction: column; gap: 12px; }
    .sd-title { font-size: 56px; text-align: center; }
    .sd-logo { height: 64px; }
    .sd-main { grid-template-columns: 1fr; }
    .sd-mascot-col { order: -1; }
    .sd-panda { width: 160px; margin-top: 28px; }
    .sd-textarea { height: 220px; }
  }
`;

export default function App() {
  const [text, setText] = useState("");
  const [models, setModels] = useState([]);
  const [model, setModel] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null); // null = window closed, object = result window

  useEffect(() => {
    fetch("/api/models")
      .then((r) => r.json())
      .then((data) => {
        setModels(data);
        const preferred = data.find((m) => m.id === "xlm_roberta_mixed");
        if (data.length) setModel((preferred || data[0]).id);
      })
      .catch(() => setError("Failed to load the model list"));
  }, []);

  // close the result window with Escape
  useEffect(() => {
    if (!result) return;
    const onKey = (e) => e.key === "Escape" && setResult(null);
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [result]);

  const currentModel = models.find((m) => m.id === model);

  async function send() {
    setLoading(true);
    setError("");
    const t0 = Date.now();
    // keep the dots visible for at least 0.8s even if the model answers instantly
    const minDelay = () =>
      new Promise((res) => setTimeout(res, Math.max(0, 800 - (Date.now() - t0))));
    try {
      const r = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text, model }),
      });
      const data = await r.json();
      await minDelay();
      if (!r.ok) {
        setError(data.detail || "Error");
      } else {
        const score =
          data.score_type === "probability"
            ? `confidence ${Math.round(data.confidence * 100)}%`
            : `margin ${data.confidence}`;
        setResult({
          sarcastic: isSarcastic(data.result),
          raw: String(data.result),
          score,
          text,
          modelTitle: currentModel ? currentModel.title : model,
        });
      }
    } catch {
      await minDelay();
      setError("Server is unavailable");
    }
    setLoading(false);
  }

  const Dots = () => (
    <span className="sd-dots" aria-label="Loading">
      <i />
      <i />
      <i />
    </span>
  );

  return (
    <div className="sd-page">
      <style>{css}</style>

      <div className="sd-wrap">
        <div className="sd-header">
          <img className="sd-logo" src={IMG.logo} alt="" />
          <h1 className="sd-title">Sarcasm Detector</h1>
        </div>

        <div className="sd-main">
          <div>
            <div className="sd-field">
              <div className="sd-label">Choose model</div>
              <div className="sd-select-wrap">
                <select
                  className="sd-select"
                  value={model}
                  onChange={(e) => setModel(e.target.value)}
                >
                  {models.length === 0 && <option value="">No models loaded</option>}
                  {models.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.title}
                    </option>
                  ))}
                </select>
              </div>
              <div className="sd-hint">
                {currentModel && currentModel.description ? currentModel.description : ""}
              </div>
            </div>

            <div className="sd-field">
              <div className="sd-label">Your text</div>
              <div className="sd-textbox">
                <textarea
                  className="sd-textarea"
                  placeholder="e.g. Oh great, another meeting that could have been an email... (EN / RU / KZ)"
                  maxLength={MAX_LEN}
                  value={text}
                  onChange={(e) => setText(e.target.value)}
                />
                <div className="sd-textbox-foot">
                  <span>model: {currentModel ? currentModel.title : "—"}</span>
                  <span>
                    {text.length}/{MAX_LEN}
                  </span>
                </div>
              </div>
            </div>
          </div>

          <div className="sd-mascot-col">
            <div className="sd-bubble">{loading ? <Dots /> : "Let's check your sentence"}</div>
            <img className="sd-panda" src={IMG.idle} alt="Red panda" />
            <div className="sd-shadow" />
          </div>
        </div>

        <button className="sd-btn" onClick={send} disabled={loading || !text.trim()}>
          {loading ? <Dots /> : "Check"}
        </button>
        {error && <div className="sd-error">{error}</div>}
      </div>

      {result && (
        <div className="sd-overlay" onClick={() => setResult(null)}>
          <div
            className="sd-modal"
            role="dialog"
            aria-modal="true"
            onClick={(e) => e.stopPropagation()}
          >
            <button className="sd-close" onClick={() => setResult(null)} aria-label="Close">
              ×
            </button>
            <div className="sd-bubble">
              {result.sarcastic ? "Sarcasm detected!" : "No sarcasm here :)"}
            </div>
            <img
              key={result.sarcastic ? "angry" : "happy"}
              className={`sd-panda ${result.sarcastic ? "sd-anim-angry" : "sd-anim-happy"}`}
              src={result.sarcastic ? IMG.angry : IMG.happy}
              alt={result.sarcastic ? "Angry red panda" : "Happy red panda"}
            />
            <div className="sd-shadow" />
            <div className="sd-quote">“{result.text}”</div>
            <div className="sd-score">
              {result.modelTitle} · {result.raw} · {result.score}
            </div>
            <button className="sd-btn" onClick={() => setResult(null)}>
              OK
            </button>
          </div>
        </div>
      )}
    </div>
  );
}