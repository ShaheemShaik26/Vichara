import { useEffect, useState } from "react";
import { NavLink, Route, Routes, useNavigate, useParams } from "react-router-dom";
import { Scale, LayoutDashboard, Upload, History as HistoryIcon, ChevronRight } from "lucide-react";
import { api } from "./services/api";

type CaseRow = { id: string; case_title: string; court?: string; processing_status: string; created_at: string; predicted_outcome?: string };

function Layout({ children }: { children: React.ReactNode }) {
  return <div className="app-shell">
    <aside className="sidebar">
      <div className="brand"><Scale size={22} /><span>VICHARA</span></div>
      <nav>
        <NavLink to="/" end><LayoutDashboard size={18} />Dashboard</NavLink>
        <NavLink to="/new"><Upload size={18} />New Analysis</NavLink>
        <NavLink to="/history"><HistoryIcon size={18} />Case History</NavLink>
      </nav>
      <div className="disclaimer">Research decision support. Human legal review required.</div>
    </aside>
    <main>{children}</main>
  </div>;
}

function Dashboard() {
  const [cases, setCases] = useState<CaseRow[]>([]);
  const [health, setHealth] = useState<any>(null);
  useEffect(() => {
    api.get("/cases").then(r => setCases(r.data.cases)).catch(() => setCases([]));
    fetch("/health").then(r => r.json()).then(setHealth).catch(() => setHealth(null));
  }, []);
  const completed = cases.filter(c => c.processing_status === "completed").length;
  return <Layout>
    <header className="page-header"><div><p className="eyebrow">LEGAL AI RESEARCH</p><h1>Dashboard</h1></div></header>
    <section className="stats">
      <article><span>Total cases</span><strong>{cases.length}</strong></article>
      <article><span>Completed</span><strong>{completed}</strong></article>
      <article><span>Pending</span><strong>{cases.length - completed}</strong></article>
      <article><span>Knowledge base</span><strong>{health?.retrieval_index === "not_built" ? "Empty" : health?.retrieval_index ? "Available" : "—"}</strong></article>
    </section>
    <section className="panel"><div className="panel-heading"><h2>Recent analyses</h2></div>
      {cases.length === 0 ? <div className="empty">No cases have been uploaded yet.</div> :
        <div className="case-list">{cases.map(c => <NavLink className="case-row" key={c.id} to={`/cases/${c.id}`}>
          <div><strong>{c.case_title}</strong><span>{c.court || "Court not specified"} · {new Date(c.created_at).toLocaleDateString()}</span></div>
          <div className="row-status"><span>{c.processing_status}</span><ChevronRight size={18} /></div>
        </NavLink>)}</div>}
    </section>
  </Layout>;
}

function NewCase() {
  const navigate = useNavigate();
  const [mode, setMode] = useState<"pdf" | "text">("text");
  const [file, setFile] = useState<File | null>(null);
  const [form, setForm] = useState({ case_title: "", court: "", case_number: "", judgment_date: "", text: "" });
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  async function submitForm(e: React.FormEvent) {
    e.preventDefault();
    setBusy(true); setError("");
    try {
      let response;
      if (mode === "text") response = await api.post("/documents/text", form);
      else {
        if (!file) throw new Error("Select a PDF or TXT file.");
        const data = new FormData();
        data.append("file", file);
        data.append("case_title", form.case_title);
        data.append("court", form.court);
        data.append("case_number", form.case_number);
        if (form.judgment_date) data.append("judgment_date", form.judgment_date);
        response = await api.post("/documents/upload", data);
      }
      await api.post(`/documents/${response.data.document_id}/process`);
      navigate(`/cases/${response.data.case_id}`);
    } catch (err: any) {
      setError(err?.response?.data?.detail || err.message || "Unable to create the analysis.");
    } finally { setBusy(false); }
  }
  const set = (key: keyof typeof form) => (e: React.ChangeEvent<HTMLInputElement | HTMLTextAreaElement>) => setForm(v => ({ ...v, [key]: e.target.value }));
  return <Layout>
    <header className="page-header"><div><p className="eyebrow">DOCUMENT INTAKE</p><h1>New case analysis</h1></div></header>
    <form className="panel form-grid" onSubmit={submitForm}>
      <div className="mode-tabs"><button type="button" className={mode === "text" ? "active" : ""} onClick={() => setMode("text")}>Paste text</button><button type="button" className={mode === "pdf" ? "active" : ""} onClick={() => setMode("pdf")}>Upload PDF/TXT</button></div>
      <label>Case title<input value={form.case_title} onChange={set("case_title")} placeholder="Case name" /></label>
      <div className="split"><label>Court<input value={form.court} onChange={set("court")} placeholder="Supreme Court of India" /></label><label>Case number<input value={form.case_number} onChange={set("case_number")} /></label></div>
      <label>Judgment date<input type="date" value={form.judgment_date} onChange={set("judgment_date")} /></label>
      {mode === "text" ? <label>Judgment text or case facts<textarea rows={12} value={form.text} onChange={set("text")} placeholder="Paste the judgment or appellate case facts…" /></label> :
        <label className="upload-box"><input type="file" accept=".pdf,.txt,application/pdf,text/plain" onChange={e => setFile(e.target.files?.[0] || null)} /><Upload size={24} /><span>{file?.name || "Choose a PDF or TXT document"}</span></label>}
      {error && <div className="error">{error}</div>}
      <button className="primary" disabled={busy}>{busy ? "Processing…" : "Process case"}</button>
    </form>
  </Layout>;
}

function CaseAnalysis() {
  const { caseId } = useParams();
  const [data, setData] = useState<any>(null);
  const [predicting, setPredicting] = useState(false);
  const [predictionError, setPredictionError] = useState("");
  useEffect(() => { if (caseId) api.get(`/cases/${caseId}/analysis`).then(r => setData(r.data)).catch(() => setData(null)); }, [caseId]);
  if (!data) return <Layout><div className="empty">Loading analysis…</div></Layout>;
  async function runPrediction() {
    if (!caseId) return;
    setPredicting(true);
    setPredictionError("");
    try {
      await api.post(`/cases/${caseId}/predict`, { model: "cjpe_tfidf" });
      const response = await api.get(`/cases/${caseId}/analysis`);
      setData(response.data);
    } catch (error: any) {
      setPredictionError(error?.response?.data?.detail || error.message || "Prediction failed.");
    } finally {
      setPredicting(false);
    }
  }
  const prediction = data.prediction;
  return <Layout>
    <header className="page-header"><div><p className="eyebrow">CASE ANALYSIS</p><h1>{data.case.case_title}</h1><p>{data.case.court || "Court not specified"} · {data.case.case_number || "No case number"}</p></div>
      {!prediction.predicted_outcome && <button className="primary" onClick={runPrediction} disabled={predicting}>{predicting ? "Predicting…" : "Run prediction"}</button>}
    </header>
    {predictionError && <div className="error">{predictionError}</div>}
    <div className="analysis-grid">
      <section className="panel outcome">
        <p className="label">PREDICTED OUTCOME</p>
        <h2>{prediction.predicted_outcome || "Unavailable"}</h2>
        {prediction.predicted_outcome ? <div className="probabilities"><span>Allowed {prediction.probabilities.ALLOWED}</span><span>Dismissed {prediction.probabilities.DISMISSED}</span></div> :
          <p className="warning">No trained checkpoint is configured. This is not a predicted result.</p>}
        <small>Model: {prediction.model_name || "Not configured"} · {prediction.model_version || "N/A"}</small>
        {prediction.warnings?.map((warning: string) => <p className="warning" key={warning}>{warning}</p>)}
      </section>
      <section className="panel">
        <h2>Case overview</h2>
        {data.facts.slice(0, 3).map((f: any) => <p key={f.chunk_id}>{f.text}</p>)}
      </section>
      <section className="panel span-2"><h2>Influential passages</h2>
        {data.influential_passages.map((p: any) => <article className="evidence-row" key={p.passage_id}><div><span>{p.section} · Page {p.page}</span><p>{p.text}</p></div><em>{p.interpretation}</em></article>)}
      </section>
      <section className="panel"><h2>Retrieved evidence</h2>
        {data.retrieved_evidence.length === 0 ? <p className="muted">No genuine external legal corpus is indexed.</p> :
          data.retrieved_evidence.map((r: any) => <article className="evidence-row" key={r.evidence_id}><div><strong>{r.title}</strong><span>{r.citation || r.source_type}</span><p>{r.passage}</p></div></article>)}
      </section>
      <section className="panel"><h2>Generated explanation</h2><p>{data.generated_explanation.overall_explanation}</p><ul>{data.generated_explanation.limitations.map((x: string) => <li key={x}>{x}</li>)}</ul></section>
      <section className="panel span-2"><h2>Citation verification</h2>
        {data.citation_verifications.map((c: any, i: number) => <div className="verification" key={i}><span className={`status ${c.status.toLowerCase().replace("_", "-")}`}>{c.status}</span><p>{c.details}</p></div>)}
      </section>
    </div>
  </Layout>;
}

function History() {
  const [cases, setCases] = useState<CaseRow[]>([]);
  useEffect(() => { api.get("/cases").then(r => setCases(r.data.cases)).catch(() => setCases([])); }, []);
  return <Layout><header className="page-header"><div><p className="eyebrow">ARCHIVE</p><h1>Case history</h1></div></header><section className="panel">
    {cases.length === 0 ? <div className="empty">No previous cases.</div> : <div className="case-list">{cases.map(c => <NavLink className="case-row" key={c.id} to={`/cases/${c.id}`}><div><strong>{c.case_title}</strong><span>{c.processing_status} · {new Date(c.created_at).toLocaleString()}</span></div><ChevronRight size={18} /></NavLink>)}</div>}
  </section></Layout>;
}

export default function App() {
  return <Routes>
    <Route path="/" element={<Dashboard />} />
    <Route path="/new" element={<NewCase />} />
    <Route path="/history" element={<History />} />
    <Route path="/cases/:caseId" element={<CaseAnalysis />} />
  </Routes>;
}
