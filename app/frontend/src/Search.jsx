import React, { useEffect, useRef, useState } from "react";
import { useStored } from "./store.js";

const PAGE = 20;
const SOURCE = { pathvqa: "PathVQA train", arch: "ARCH" };

// highlighted supporting phrase around the first mention
function Phrase({ p }) {
  return (
    <span>
      {p.cut_before && "..."}{p.before}<mark>{p.match}</mark>{p.after}{p.cut_after && "..."}
    </span>
  );
}

function FullCaption({ item }) {
  const { caption, match } = item;
  return (
    <p>
      {caption.slice(0, match.start)}<mark>{caption.slice(match.start, match.end)}</mark>{caption.slice(match.end)}
    </p>
  );
}

// popup over the page: opens where the user is; Esc, Close or a click outside closes it
function Detail({ item, onClose }) {
  const closeRef = useRef(null);
  useEffect(() => {
    const key = (e) => e.key === "Escape" && onClose();
    document.addEventListener("keydown", key);
    document.body.style.overflow = "hidden";
    closeRef.current?.focus();
    return () => {
      document.removeEventListener("keydown", key);
      document.body.style.overflow = "";
    };
  }, [onClose]);
  return (
    <div className="backdrop" onClick={onClose}>
      <section className="card modal" role="dialog" aria-modal="true" aria-label={`Library image ${item.row_id}`} onClick={(e) => e.stopPropagation()}>
        <button ref={closeRef} className="close" onClick={onClose}>Close</button>
        <img className="shown" src={item.image_url} alt={`Library image ${item.row_id}`} />
        <h3>Caption (mentions the keyword)</h3>
        <FullCaption item={item} />
        <h3>Source ID</h3>
        <p className="mono">{item.row_id} ({SOURCE[item.source]})</p>
      </section>
    </div>
  );
}

export default function SearchTab({ ready }) {
  const [q, setQ] = useStored("q", "");
  const [res, setRes] = useStored("res", null);
  const [items, setItems] = useStored("items", []);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [open, setOpen] = useState(null);

  const fetchPage = async (term, offset) => {
    const r = await fetch(`/api/search?q=${encodeURIComponent(term)}&offset=${offset}&limit=${PAGE}`);
    const data = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(data.detail || `HTTP ${r.status}`);
    return data;
  };

  const run = async (e) => {
    e?.preventDefault();
    if (!q.trim()) return;
    setBusy(true);
    setError("");
    setOpen(null);
    try {
      const data = await fetchPage(q.trim(), 0);
      setRes(data);
      setItems(data.results);
    } catch (err) {
      setError(err.message);
      setRes(null);
      setItems([]);
    } finally {
      setBusy(false);
    }
  };

  const more = async () => {
    setBusy(true);
    try {
      const data = await fetchPage(res.term, items.length);
      setItems([...items, ...data.results]);
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <>
      <form className="card connect" onSubmit={run}>
        <label htmlFor="q">Keyword</label>
        <input id="q" value={q} onChange={(e) => setQ(e.target.value)} placeholder="e.g. adenocarcinoma" spellCheck={false} maxLength={60} />
        <button className="primary" type="submit" disabled={!q.trim() || busy || !ready}>{busy && !items.length ? "Searching..." : "Search"}</button>
      </form>

      {error && <div className="banner off">{error}</div>}

      {res && (
        <p className="count">
          <strong>{res.total.toLocaleString()}</strong> of {res.library_rows.toLocaleString()} library captions mention
          "{res.term}" (PathVQA train {res.by_source.pathvqa}, ARCH {res.by_source.arch}).
          {res.total > 0 && ` Showing ${items.length}.`}
          <span className="muted"> Search {res.search_ms} ms; {res.search_id}</span>
        </p>
      )}
      {res && res.total === 0 && (
        <div className="card">No caption mentions "{res.term}". That does not mean no image shows it: unmentioned is unknown.</div>
      )}

      {open && <Detail item={open} onClose={() => setOpen(null)} />}

      <div className="thumbs">
        {items.map((it) => (
          <button key={it.row_id} className="tcard" onClick={() => setOpen(it)} aria-label={`Open ${it.row_id}`}>
            <img src={it.thumb_url} alt="" loading="lazy" />
            <span className="phrase"><Phrase p={it.phrase} /></span>
            <span className="mono small">{it.row_id.slice(0, 22)}{it.row_id.length > 22 ? "..." : ""}</span>
          </button>
        ))}
      </div>

      {res && items.length < res.total && (
        <div className="more"><button onClick={more} disabled={busy}>{busy ? "Loading..." : `Show more (${res.total - items.length} left)`}</button></div>
      )}
    </>
  );
}
