import React, { useEffect, useRef, useState } from "react";
import SearchTab from "./Search.jsx";
import { useStored } from "./store.js";

const MODE_TEXT = {
  live: "LIVE: LLaVA-Med connected",
  standin: "STAND-IN: development placeholder, not LLaVA-Med",
  unverified: "LLaVA-Med reachable but NOT the frozen configuration",
  disconnected: "LLaVA-Med disconnected",
};
const ACCEPT = "image/jpeg,image/png,image/tiff,image/bmp,image/webp";

function ImageIcon() {
  return (
    <svg width="40" height="40" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <rect x="3" y="3" width="18" height="18" rx="3" /><circle cx="9" cy="9" r="2" /><path d="M21 15l-5-5L5 21" />
    </svg>
  );
}

async function api(path, body) {
  const r = await fetch(path, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {});
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.detail || data.error || `HTTP ${r.status}`);
  return data;
}

function readBase64(file) {
  return new Promise((resolve, reject) => {
    const fr = new FileReader();
    fr.onload = () => resolve(String(fr.result).split(",")[1]);
    fr.onerror = () => reject(fr.error);
    fr.readAsDataURL(file);
  });
}

const STRENGTH = {
  high: ["High", "Strong library match"],
  medium: ["Medium", "Moderate library match"],
  low: ["Low", "Weak library match; treat this description with caution"],
};

// match strength: mean similarity band, with the judged rate measured on held-out test images
function Strength({ c }) {
  const [label, text] = STRENGTH[c.band];
  const pct = (x) => `${Math.round(x * 100)}%`;
  return (
    <div className={`strength ${c.band}`}>
      <div className="strength-head">
        <span className="strength-badge">Match strength: {label}</span>
        <span className="muted">average similarity {c.mean_similarity.toFixed(3)}</span>
      </div>
      <p>
        {text}. On held-out test images with a match like this, about <strong>{pct(c.test_hit)}</strong> of answers drawn from
        the description were judged correct ({pct(c.ci95[0])} to {pct(c.ci95[1])}).
      </p>
      <p className="muted small-note">A guide, not a guarantee.</p>
    </div>
  );
}

function Pill({ ok, label }) {
  return <span className={`pill ${ok === true ? "ok" : ok === false ? "bad" : "wait"}`}>{label}</span>;
}

export default function App() {
  const [status, setStatus] = useState(null);
  const [tab, setTab] = useStored("tab", "describe");
  const [connectMsg, setConnectMsg] = useState("");
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useStored("error", "");
  const [result, setResult] = useStored("result", null);
  const [drag, setDrag] = useState(false);
  const timer = useRef(null);

  const refresh = () => api("/api/status").then(setStatus).catch((e) => setStatus({ error: e.message }));
  useEffect(() => {
    refresh();
    timer.current = setInterval(refresh, 15000);
    return () => clearInterval(timer.current);
  }, []);

  // after a refresh, put the last run's saved upload back in the picker so Describe stays usable
  useEffect(() => {
    if (!result?.run_id || file) return;
    fetch(`/api/upload-image/${result.run_id}`)
      .then((r) => (r.ok ? r.blob() : null))
      .then((b) => {
        if (!b) return;
        const f = new File([b], result.input?.filename || "upload", { type: b.type });
        setFile(f);
        setPreview(URL.createObjectURL(f));
      })
      .catch(() => {});
  }, []);

  const connect = async () => {
    setConnectMsg("Checking...");
    try {
      const r = await api("/api/g1/connect", { url: server });
      setConnectMsg(r.mode === "disconnected" ? `Not reachable yet: ${r.g1.error || r.g1.status}` : "");
      refresh();
    } catch (e) {
      setConnectMsg(e.message);
    }
  };

  const choose = (f) => {
    if (f && !ACCEPT.split(",").includes(f.type)) {
      setError("Please choose a JPEG, PNG, TIFF, BMP or WEBP image.");
      return;
    }
    setFile(f || null);
    setResult(null);
    setError("");
    if (preview) URL.revokeObjectURL(preview);
    setPreview(f ? URL.createObjectURL(f) : null);
  };

  const describe = async () => {
    if (!file) return;
    setBusy(true);
    setError("");
    setResult(null);
    try {
      const image_b64 = await readBase64(file);
      setResult(await api("/api/describe", { filename: file.name, image_b64 }));
      refresh();
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  };

  const mode = status?.mode || "disconnected";
  const server = status?.g1?.origin || status?.g1?.approved_origin || "";
  const ready = status?.library === "ready" && status?.encoders === "ready";
  const g = result?.g1;
  const ret = result?.retrieved;

  return (
    <div className="page">
      <header>
        <h1>{tab === "describe" ? "Describe a pathology image" : "Find images by keyword"}</h1>
        <div className="pills">
          <Pill ok={status?.library === "ready" ? true : status?.library === "failed" ? false : undefined} label={`Library ${status?.library || "..."}`} />
          <Pill ok={status?.encoders === "ready" ? true : status?.encoders === "failed" ? false : undefined} label={`Encoders ${status?.encoders || "..."}`} />
          <Pill ok={status?.search?.startsWith("ready") ? true : status?.search === "failed" ? false : undefined} label={`Search ${status?.search || "..."}`} />
          <Pill ok={mode === "live" ? true : mode === "disconnected" ? false : undefined} label={MODE_TEXT[mode]} />
        </div>
      </header>

      <nav className="tabs" role="tablist">
        <button role="tab" aria-selected={tab === "describe"} className={tab === "describe" ? "active" : ""} onClick={() => setTab("describe")}>Describe</button>
        <button role="tab" aria-selected={tab === "search"} className={tab === "search" ? "active" : ""} onClick={() => setTab("search")}>Find by keyword</button>
      </nav>

      {tab === "search" && <SearchTab ready={status?.search?.startsWith("ready")} />}

      {tab === "describe" && (<>
      {mode === "standin" && <div className="banner standin">Development stand-in is connected. Descriptions are placeholders, not LLaVA-Med output. This is not the live demo.</div>}
      {mode === "disconnected" && <div className="banner off">LLaVA-Med is not connected. Retrieval still works; start the GPU server, then press Reconnect below.</div>}
      {mode === "unverified" && <div className="banner off">The LLaVA-Med server answers but does not report the complete frozen configuration; no image will be sent. {(status?.g1?.config_problems || []).join("; ")}</div>}
      {status?.error && <div className="banner off">Backend: {status.error}</div>}

      <section className="card connect">
        <span className="server-label">LLaVA-Med server</span>
        <span className="mono server-url">{server || "none set (start the backend with --approve-g1-origin)"}</span>
        <span className={`server-state ${mode === "live" ? "on" : "off"}`}>{mode === "live" ? "connected" : mode === "standin" ? "stand-in" : "not connected"}</span>
        {server && mode !== "live" && <button onClick={connect}>Reconnect</button>}
        {connectMsg && <span className="muted full">{connectMsg}</span>}
      </section>

      <section className="card upload">
        <label
          htmlFor="file"
          className={`drop${drag ? " over" : ""}${file ? " has" : ""}`}
          onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
          onDragLeave={() => setDrag(false)}
          onDrop={(e) => { e.preventDefault(); setDrag(false); choose(e.dataTransfer.files[0]); }}
        >
          {preview ? <img className="drop-thumb" src={preview} alt="Selected image preview" /> : <span className="drop-icon"><ImageIcon /></span>}
          <span className="drop-text">
            <strong>{file ? file.name : "Choose an image"}</strong>
            <span className="muted">{file ? `${Math.max(1, Math.round(file.size / 1024))} KB. Click or drop another image to change it.` : "Click to browse, or drag an image here. JPEG, PNG, TIFF, BMP or WEBP."}</span>
          </span>
        </label>
        <input id="file" type="file" accept={ACCEPT} hidden onChange={(e) => { choose(e.target.files[0]); e.target.value = ""; }} />
        <div className="upload-actions">
          <button className="big secondary" onClick={() => document.getElementById("file").click()} disabled={busy}>
            {file ? "Change image" : "Upload image"}
          </button>
          <button className="primary big" onClick={describe} disabled={!file || busy || !ready}>{busy ? "Describing..." : "Describe"}</button>
          {!ready && <span className="muted">Waiting for retrieval to load</span>}
        </div>
      </section>

      {error && <div className="banner off">{error}</div>}

      {result && (
        <div className="grid">
          <section className="card">
            <h2>Your image</h2>
            <img className="shown" src={preview || `/api/upload-image/${result.run_id}`} alt="Uploaded image" />
            <h2>LLaVA-Med description {g?.mode === "standin" && <span className="tag standin">STAND-IN</span>}{g?.mode === "live" && <span className="tag live">LIVE</span>}</h2>
            {g?.status === "ok" && g?.verified ? (
              <p className="desc">{g.description}</p>
            ) : (
              <div className="desc missing">
                <p>
                  {g?.status === "rejected" ? "Description withheld: the LLaVA-Med reply failed verification." :
                    g?.status === "preflight_failed" ? "Not sent: the LLaVA-Med server failed the preflight check, so no image left this computer." :
                    g?.status === "disconnected" ? "Not sent: LLaVA-Med is not connected." : "No description."}
                </p>
                <ul>{(g?.reasons || []).map((r, i) => <li key={i}>{r}</li>)}</ul>
              </div>
            )}
            {g?.status === "ok" && g?.verified && ret?.confidence && <Strength c={ret.confidence} />}
            {g?.status === "ok" && g?.verified && (
              <p className="muted">
                {g.tokens} tokens, stop {g.stop}, {g.seconds} s on the GPU
                {g.mode === "live" && "; config, request ID, image hash and prompt hash verified"}
              </p>
            )}
          </section>
          <section className="card">
            <h2>Retrieved from Library</h2>
            <img className="shown" src={ret.image_url} alt={`Library image ${ret.row_id}`} />
            <h3>Original caption</h3>
            <p>{ret.caption}</p>
            <h3>Source ID</h3>
            <p className="mono">{ret.row_id}</p>
            <p className="muted">
              {ret.source === "arch" ? "ARCH" : "PathVQA train"}; fused position {ret.fused_position}; similarity PLIP {ret.similarity.plip.toFixed(3)},
              CONCH {ret.similarity.conch.toFixed(3)}, Qwen {ret.similarity.qwen3vl.toFixed(3)}
              {ret.self_match && "; this looks like the same image as your upload"}
            </p>
            {ret.note !== ret.caption && <p className="muted">LLaVA-Med saw the first 60 words of this caption as its note.</p>}
          </section>
        </div>
      )}
      </>)}

      {tab === "describe" && result && (
        <footer><p className="mono">Run {result.run_id} | total {result.metrics.total_seconds} s</p></footer>
      )}
    </div>
  );
}
