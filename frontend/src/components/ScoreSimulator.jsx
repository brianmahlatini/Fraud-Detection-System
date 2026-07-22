import { useState } from "react";
import { api } from "../api";

const PRESETS = {
  Legitimate: {
    customer_id: "10432", amount: 84.5, merchant_category: "grocery",
    device_type: "pos", country: "ZA", card_present: 1, is_foreign: 0,
    distance_from_home_km: 4.2, amount_to_avg_ratio: 0.9, txn_count_1h: 0,
    txn_count_24h: 4, seconds_since_last_txn: 7200, hour: 13, day_of_week: 2,
  },
  Suspicious: {
    customer_id: "88213", amount: 9450.0, merchant_category: "cash_advance",
    device_type: "web", country: "RU", card_present: 0, is_foreign: 1,
    distance_from_home_km: 9200.0, amount_to_avg_ratio: 14.0, txn_count_1h: 6,
    txn_count_24h: 9, seconds_since_last_txn: 120, hour: 3, day_of_week: 6,
  },
};

const CATEGORIES = ["grocery", "restaurant", "fuel", "retail", "electronics",
  "travel", "entertainment", "healthcare", "online_services", "cash_advance"];
const DEVICES = ["mobile", "web", "pos", "atm"];

export default function ScoreSimulator({ onScored }) {
  const [txn, setTxn] = useState(PRESETS.Legitimate);
  const [result, setResult] = useState(null);
  const [shap, setShap] = useState(null);
  const [error, setError] = useState(null);
  const [busy, setBusy] = useState(false);

  const set = (k, v) => setTxn((t) => ({ ...t, [k]: v }));
  const num = (k, v) => set(k, v === "" ? "" : Number(v));

  async function submit(e) {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      const payload = { ...txn, is_foreign: txn.country === "ZA" ? 0 : 1 };
      const [scored, explanation] = await Promise.all([
        api.score(payload),
        api.explain(payload),
      ]);
      setResult(scored);
      setShap(explanation);
      onScored?.();
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  const maxAbs = shap
    ? Math.max(...shap.contributions.map((c) => Math.abs(c.shap_value)), 1e-6)
    : 1;

  return (
    <div className="card">
      <div className="toolbar">
        <h3 style={{ margin: 0, flex: 1 }}>Score a transaction</h3>
        {Object.keys(PRESETS).map((p) => (
          <button key={p} className="ghost" onClick={() => setTxn(PRESETS[p])}>
            {p}
          </button>
        ))}
      </div>

      <form className="score" onSubmit={submit}>
        <div className="form-row">
          <div>
            <label>Amount (R)</label>
            <input type="number" step="0.01" value={txn.amount}
              onChange={(e) => num("amount", e.target.value)} />
          </div>
          <div>
            <label>Amount / avg ratio</label>
            <input type="number" step="0.1" value={txn.amount_to_avg_ratio}
              onChange={(e) => num("amount_to_avg_ratio", e.target.value)} />
          </div>
        </div>
        <div className="form-row">
          <div>
            <label>Merchant category</label>
            <select value={txn.merchant_category}
              onChange={(e) => set("merchant_category", e.target.value)}>
              {CATEGORIES.map((c) => <option key={c}>{c}</option>)}
            </select>
          </div>
          <div>
            <label>Device</label>
            <select value={txn.device_type}
              onChange={(e) => set("device_type", e.target.value)}>
              {DEVICES.map((d) => <option key={d}>{d}</option>)}
            </select>
          </div>
        </div>
        <div className="form-row">
          <div>
            <label>Country</label>
            <input value={txn.country}
              onChange={(e) => set("country", e.target.value.toUpperCase())} />
          </div>
          <div>
            <label>Distance from home (km)</label>
            <input type="number" value={txn.distance_from_home_km}
              onChange={(e) => num("distance_from_home_km", e.target.value)} />
          </div>
        </div>
        <div className="form-row">
          <div>
            <label>Hour (0-23)</label>
            <input type="number" min="0" max="23" value={txn.hour}
              onChange={(e) => num("hour", e.target.value)} />
          </div>
          <div>
            <label>Txns last 1h</label>
            <input type="number" min="0" value={txn.txn_count_1h}
              onChange={(e) => num("txn_count_1h", e.target.value)} />
          </div>
        </div>
        <div className="form-row">
          <div>
            <label>Card present</label>
            <select value={txn.card_present}
              onChange={(e) => num("card_present", e.target.value)}>
              <option value={1}>Yes</option>
              <option value={0}>No</option>
            </select>
          </div>
          <div>
            <label>Customer ID</label>
            <input value={txn.customer_id}
              onChange={(e) => set("customer_id", e.target.value)} />
          </div>
        </div>
        <button className="primary" disabled={busy}>
          {busy ? "Scoring…" : "Score transaction"}
        </button>
      </form>

      {error && <div className="error">{error}</div>}

      {result && (
        <div className="result">
          <div style={{ display: "flex", alignItems: "baseline", gap: 12 }}>
            <div
              className="score"
              style={{
                color:
                  result.risk_band === "HIGH"
                    ? "var(--high)"
                    : result.risk_band === "MEDIUM"
                    ? "var(--medium)"
                    : "var(--low)",
              }}
            >
              {(result.risk_score * 100).toFixed(1)}%
            </div>
            <span className={`pill ${result.risk_band}`}>{result.risk_band}</span>
            <span className="muted">
              {result.is_fraud_prediction ? "FLAGGED" : "cleared"} · thr{" "}
              {(result.threshold * 100).toFixed(1)}% · {result.model_name}
            </span>
          </div>

          {shap && (
            <div style={{ marginTop: 14 }}>
              <div className="muted" style={{ fontSize: 12, marginBottom: 6 }}>
                Why (SHAP contributions)
              </div>
              {shap.contributions.map((c) => {
                const pct = (Math.abs(c.shap_value) / maxAbs) * 100;
                const pos = c.direction === "increases_risk";
                return (
                  <div className="shap-row" key={c.feature}>
                    <span className="shap-name" title={c.feature}>
                      {c.feature.replace(/^(num__|cat__)/, "")}
                    </span>
                    <div
                      className={`shap-bar ${pos ? "pos" : "neg"}`}
                      style={{ width: `${Math.max(pct, 3)}%` }}
                    />
                    <span className="muted">{c.shap_value.toFixed(3)}</span>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
