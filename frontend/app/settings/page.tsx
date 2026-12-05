"use client";

import PasswordInput from "../password-input";
import { FormEvent, useEffect, useState } from "react";
import { clearSession, DEMO_MODE, demoToken, saveSession, useSession } from "../session";

const API = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";
type Role = "student" | "teacher";

export default function Settings() {
  const [token, setToken] = useState("");
  const [code, setCode] = useState("");
  const [role, setRole] = useState<Role>("teacher");
  const [data, setData] = useState<any>();
  const [err, setErr] = useState("");
  const [busy, setBusy] = useState(false);
  const session = useSession();

  async function loadStatus(tok: string) {
    const response = await fetch(`${API}/models/status`, { headers: { Authorization: `Bearer ${tok}` } });
    const info = await response.json();
    if (response.status === 401) {
      clearSession();
      throw Error("Your local session expired. Reopen the workspace.");
    }
    if (!response.ok) throw Error(info.detail);
    setToken(tok);
    setData(info);
  }

  useEffect(() => {
    if (token) return;
    const selectedToken = session?.token || (DEMO_MODE ? demoToken("teacher") : "");
    if (!selectedToken) return;
    setBusy(true);
    void loadStatus(selectedToken)
      .catch((error) => setErr(String(error).replace("Error: ", "")))
      .finally(() => setBusy(false));
  }, [session, token]);

  async function access(event: FormEvent) {
    event.preventDefault();
    setBusy(true);
    setErr("");
    try {
      const response = await fetch(`${API}/auth/session`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ role, access_code: code }),
      });
      const result = await response.json();
      if (!response.ok) throw Error(result.detail);
      setToken(result.access_token);
      saveSession({ token: result.access_token, role });
      await loadStatus(result.access_token);
    } catch (error) {
      setErr(String(error).replace("Error: ", ""));
    } finally {
      setBusy(false);
    }
  }

  const rows = data ? [
    ["Bloom classifier", data.bloom.loaded ? "Loaded" : "Ready", data.bloom.selected_model],
    ["Generator", data.generator.loaded ? "Loaded" : data.generator.configured ? "Ready" : "Unavailable", "Qwen2.5-1.5B GGUF"],
    ["Retrieval", "Ready", `FAISS + ${data.retrieval.encoder}`],
    ["Runtime", data.runtime.offline_mode ? "Offline" : "Network enabled", `CPU · ${data.runtime.rss_mb} MB process memory`],
  ] : [];

  return (
    <main className="page-wrap fade-in">
      <header className="max-w-2xl">
        <p className="eyebrow">Local deployment</p>
        <h1 className="display mt-3 text-4xl font-extrabold">System status</h1>
        <p className="section-copy">A concise readiness view for local models and services. Paths, tokens, and internal security details remain private.</p>
      </header>
      {!token && DEMO_MODE && <section className="glass-card mt-8 max-w-md rounded-[26px] p-6"><p className="section-copy">{busy ? "Checking local resources…" : err || "Opening demo status…"}</p></section>}
      {!token && !DEMO_MODE && <section className="glass-card mt-8 max-w-md rounded-[26px] p-6">
        <h2 className="section-title">Check this device</h2>
        <p className="section-copy">Use a local workspace code to retrieve the current status.</p>
        <form className="mt-6 grid gap-4" onSubmit={access}>
          <label>Role<select value={role} onChange={(event) => setRole(event.target.value as Role)}><option value="teacher">Teacher</option><option value="student">Student</option></select></label>
          <label htmlFor="status-access-code">Local access code<PasswordInput id="status-access-code" value={code} onChange={setCode} /></label>
          <button className="btn-primary" disabled={busy}>{busy ? "Checking local resources…" : "Check system status →"}</button>
        </form>
        {err && <p role="alert" className="mt-4 rounded-xl bg-red-50/70 p-3 text-sm text-[#9f3e48]">{err}</p>}
      </section>}
      {token && <section className="mt-8 grid gap-4 sm:grid-cols-2">
        {rows.map(([name, state, detail]) => <article key={name} className="glass-card lift rounded-[22px] p-6"><span className={`status ${state === "Unavailable" ? "error" : ""}`}>{state}</span><h2 className="section-title mt-5 text-lg">{name}</h2><p className="section-copy">{detail}</p></article>)}
        <article className="glass-card rounded-[22px] p-6 sm:col-span-2"><span className="status">OCR</span><h2 className="section-title mt-5 text-lg">Document processing</h2><p className="section-copy">{data.ocr.available ? `${data.ocr.engine} is available for local image text extraction.` : `OCR unavailable: ${data.ocr.reason}`}</p></article>
      </section>}
    </main>
  );
}
