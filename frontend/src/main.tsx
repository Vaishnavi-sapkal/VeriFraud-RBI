import React, { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import "./styles.css";

const API = import.meta.env.VITE_API_URL || "http://localhost:8000/api";
type Tx = {
  id: number;
  type: string;
  amount: number;
  nameOrig: string;
  nameDest: string;
  step: number;
  oldbalanceOrg: number;
  newbalanceOrig: number;
  oldbalanceDest: number;
  newbalanceDest: number;
  detection: {
    suspicious: boolean;
    fraud_category: string;
    confidence: number;
  };
};
const get = (path: string) =>
  fetch(`${API}${path}`).then(async (r) => {
    const data = await r.json();
    if (!r.ok) throw new Error(data.detail || "Request failed");
    return data;
  });
const post = (path: string, body?: unknown) =>
  fetch(`${API}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: body ? JSON.stringify(body) : undefined,
  }).then(async (r) => {
    const data = await r.json();
    if (!r.ok) throw new Error(data.detail || "Request failed");
    return data;
  });
const money = (n: number) =>
  new Intl.NumberFormat("en-IN", {
    style: "currency",
    currency: "INR",
    maximumFractionDigits: 0,
  }).format(n);
const statusStyle: Record<string, string> = {
  Supported: "ok",
  Uncertain: "warn",
  Unsupported: "bad",
};

function ErrorBox({ error }: { error: string }) {
  return (
    <div className="error">
      <b>Unable to load data.</b> {error}
      <br />
      <small>
        Check that the backend is running at {API}, GEMINI_API_KEY is configured
        for analysis, and the Chroma index has been built.
      </small>
    </div>
  );
}
function Dashboard({ go }: { go: (p: string) => void }) {
  const [data, setData] = useState<any>();
  const [error, setError] = useState("");
  useEffect(() => {
    Promise.all([get("/transactions?size=100"), get("/experiment/results")])
      .then(([t, e]) => setData({ t, e }))
      .catch((e) => setError(e.message));
  }, []);
  if (error) return <ErrorBox error={error} />;
  if (!data) return <div className="loading">Loading dashboard…</div>;
  const summary = data.e.summary.by_error_type;
  return (
    <>
      <h1>Fraud investigation command centre</h1>
      <p className="muted">
        Masked transaction intelligence, RBI retrieval and verification in one
        review queue.
      </p>
      <div className="cards">
        <Card label="Flagged cases" value={data.t.total} />
        <Card
          label="High confidence"
          value={
            data.t.items.filter((x: Tx) => x.detection.confidence >= 0.9).length
          }
        />
        <Card
          label="Verifier catch rate"
          value={`${Math.round(((Object.values(summary) as any[]).reduce((a, x) => a + x.rate, 0) / 3) * 100)}%`}
        />
        <Card
          label="Clean false positives"
          value={`${(data.e.summary.false_positive_rate * 100).toFixed(1)}%`}
        />
      </div>
      <section>
        <div className="section-head">
          <h2>Injection catch rates</h2>
          <button onClick={() => go("experiments")}>View results</button>
        </div>
        {Object.entries(summary).map(([k, v]: any) => (
          <div className="barrow" key={k}>
            <span>{k.replace("_", " ")}</span>
            <div className="bar">
              <i style={{ width: `${v.rate * 100}%` }} />
            </div>
            <b>{Math.round(v.rate * 100)}%</b>
          </div>
        ))}
      </section>
      <button className="primary" onClick={() => go("transactions")}>
        Review transactions
      </button>
    </>
  );
}
function Card({ label, value }: { label: string; value: string | number }) {
  return (
    <div className="card">
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}
function Transactions({ open }: { open: (x: Tx) => void }) {
  const [data, setData] = useState<any>();
  const [error, setError] = useState("");
  useEffect(() => {
    get("/transactions?size=100")
      .then(setData)
      .catch((e) => setError(e.message));
  }, []);
  if (error) return <ErrorBox error={error} />;
  if (!data) return <div className="loading">Loading cases…</div>;
  return (
    <>
      <h1>Transaction queue</h1>
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Case</th>
              <th>Type</th>
              <th>Amount</th>
              <th>Origin → destination</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {data.items.map((x: Tx) => (
              <tr key={x.id}>
                <td>#{x.id}</td>
                <td>{x.type}</td>
                <td>{money(x.amount)}</td>
                <td className="mono">
                  {x.nameOrig} → {x.nameDest}
                </td>
                <td>
                  <button onClick={() => open(x)}>Investigate</button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}
function Detail({ tx, back }: { tx: Tx; back: () => void }) {
  const [data, setData] = useState<any>();
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const suspicious = tx.detection.suspicious;
  const analyze = () => {
    setBusy(true);
    setError("");
    post(`/analyze/${tx.id}`)
      .then(setData)
      .catch((e) => setError(e.message))
      .finally(() => setBusy(false));
  };
  return (
    <>
      <button onClick={back}>← Queue</button>
      <h1>Case #{tx.id}</h1>
      <section>
        <h2>Masked transaction details</h2>
        <p className="muted">Account identifiers are masked by the API before being sent to this page.</p>
        <dl className="transaction-details">
          <div><dt>Step</dt><dd>{tx.step}</dd></div>
          <div><dt>Transaction type</dt><dd>{tx.type}</dd></div>
          <div><dt>Amount</dt><dd>{money(tx.amount)}</dd></div>
          <div><dt>Masked origin account</dt><dd className="mono">{tx.nameOrig}</dd></div>
          <div><dt>Origin balance (before)</dt><dd>{money(tx.oldbalanceOrg)}</dd></div>
          <div><dt>Origin balance (after)</dt><dd>{money(tx.newbalanceOrig)}</dd></div>
          <div><dt>Masked destination account</dt><dd className="mono">{tx.nameDest}</dd></div>
          <div><dt>Destination balance (before)</dt><dd>{money(tx.oldbalanceDest)}</dd></div>
          <div><dt>Destination balance (after)</dt><dd>{money(tx.newbalanceDest)}</dd></div>
        </dl>
      </section>
      <section>
        <h2>Pipeline</h2>
        <div className="steps">
          <span>1 Detect</span>
          <span>2 Retrieve</span>
          <span>3 Mask PII</span>
          <span>4 Draft</span>
          <span>5 Verify</span>
        </div>
        {!suspicious ? (
          <div className="notice">
            <b>Investigation not required.</b> Detection found no suspicious
            behavioural pattern for this transaction, so retrieval, Gemini
            drafting, and verification are deliberately skipped. Choose a case
            with a fraud category other than <code>none</code>.
          </div>
        ) : (
          <button className="primary" disabled={busy} onClick={analyze}>
            {busy ? "Analyzing (cached after first run)…" : "Run investigation"}
          </button>
        )}
        {error && <ErrorBox error={error} />}
      </section>
      {data && suspicious && (
        <>
          <section>
            <h2>Retrieved RBI provisions</h2>
            {data.provisions.map((p: any, i: number) => (
              <article key={i}>
                <b>{p.citation}</b>
                <p>{p.text}</p>
              </article>
            ))}
          </section>
          <section>
            <h2>Generated report</h2>
            <Report report={data.report} />
          </section>
          <section>
            <h2>Verification claims</h2>
            {data.claims.map((c: any, i: number) => (
              <div
                className={`claim ${statusStyle[c.verification_status] || "warn"}`}
                key={i}
              >
                <b>{c.verification_status}</b>
                <span>{c.claim_text}</span>
                <small>{c.failure_type || "No failure found"}</small>
              </div>
            ))}
          </section>
        </>
      )}
    </>
  );
}
function Report({ report }: { report: any }) {
  if (!report) return null;
  return (
    <article>
      {Object.entries(report).map(([k, v]) => (
        <div key={k}>
          <b>{k.replaceAll("_", " ")}</b>
          <p>{Array.isArray(v) ? v.join(" · ") : String(v)}</p>
        </div>
      ))}
    </article>
  );
}
function Lab() {
  const [id, setId] = useState("");
  const [injection, setInjection] = useState("wrong_amount");
  const [data, setData] = useState<any>();
  const [cases, setCases] = useState<number[]>([]);
  const [error, setError] = useState("");
  useEffect(() => {
    get("/experiment/results")
      .then((result) => {
        const ids = result.per_transaction.map(
          (item: any) => item.transaction_index,
        );
        setCases(ids);
        if (ids.length) setId(String(ids[0]));
      })
      .catch((e) => setError(e.message));
  }, []);
  const run = () =>
    post("/lab/inject", { transaction_id: Number(id), injection })
      .then(setData)
      .catch((e) => setError(e.message));
  return (
    <>
      <h1>Error injection lab</h1>
      <p className="muted">
        Uses precomputed experiment cases to avoid consuming the Gemini
        free-tier quota.
      </p>
      <div className="controls">
        <select
          aria-label="Experiment case"
          value={id}
          onChange={(e) => setId(e.target.value)}
          disabled={!cases.length}
        >
          <option value="">Select a precomputed case</option>
          {cases.map((caseId) => (
            <option key={caseId} value={caseId}>
              Case #{caseId}
            </option>
          ))}
        </select>
        <select
          value={injection}
          onChange={(e) => setInjection(e.target.value)}
        >
          <option value="wrong_amount">Wrong amount</option>
          <option value="fake_relationship">Fake relationship</option>
          <option value="bad_citation">Bad citation</option>
        </select>
        <button className="primary" disabled={!id} onClick={run}>
          Inject & verify
        </button>
      </div>
      {cases.length > 0 && (
        <p className="muted">
          {cases.length} precomputed cases are available in the case selector.
        </p>
      )}
      {error && <ErrorBox error={error} />}{" "}
      {data && (
        <>
          <div className="compare">
            <section>
              <h2>Clean report</h2>
              <Report report={data.clean_report} />
            </section>
            <section>
              <h2>Corrupted report</h2>
              <Report report={data.corrupted_report} />
            </section>
          </div>
          <section>
            <h2>Verifier result</h2>
            <pre>{JSON.stringify(data.verifier_result, null, 2)}</pre>
          </section>
        </>
      )}
    </>
  );
}
function Experiments() {
  const [data, setData] = useState<any>();
  const [error, setError] = useState("");
  useEffect(() => {
    get("/experiment/results")
      .then(setData)
      .catch((e) => setError(e.message));
  }, []);
  if (error) return <ErrorBox error={error} />;
  if (!data) return <div className="loading">Loading results…</div>;
  return (
    <>
      <h1>Experiment results</h1>
      <p className="muted">
        Precomputed verification experiment across {data.per_transaction.length}{" "}
        cases.
      </p>
      <section>
        {Object.entries(data.summary.by_error_type).map(([k, v]: any) => (
          <div className="result" key={k}>
            <div>
              <h2>{k.replace("_", " ")}</h2>
              <p>
                {v.caught} of {v.injected} injected errors caught
              </p>
            </div>
            <strong>{Math.round(v.rate * 100)}%</strong>
          </div>
        ))}
      </section>
      <section>
        <h2>False positives on clean reports</h2>
        <div className="metric">
          {(data.summary.false_positive_rate * 100).toFixed(1)}%
        </div>
      </section>
    </>
  );
}
function App() {
  const [page, setPage] = useState("dashboard");
  const [selected, setSelected] = useState<Tx | null>(null);
  const nav = (p: string) => {
    setPage(p);
    setSelected(null);
  };
  return (
    <div className="app">
      <aside>
        <div className="brand">
          VERI<span>FRAUD</span>
          <small>RBI INVESTIGATION</small>
        </div>
        {[
          ["dashboard", "Dashboard"],
          ["transactions", "Transactions"],
          ["lab", "Error Injection Lab"],
          ["experiments", "Experiment Results"],
        ].map(([id, label]) => (
          <button
            className={page === id ? "active" : ""}
            onClick={() => nav(id)}
            key={id}
          >
            {label}
          </button>
        ))}
      </aside>
      <main>
        {selected ? (
          <Detail tx={selected} back={() => setSelected(null)} />
        ) : page === "dashboard" ? (
          <Dashboard go={nav} />
        ) : page === "transactions" ? (
          <Transactions open={setSelected} />
        ) : page === "lab" ? (
          <Lab />
        ) : (
          <Experiments />
        )}
      </main>
    </div>
  );
}
createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>,
);
