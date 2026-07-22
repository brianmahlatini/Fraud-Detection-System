import { useCallback, useEffect, useState } from "react";
import { api } from "./api";
import StatCards from "./components/StatCards";
import {
  HourlyVolumeChart,
  RiskBandChart,
  TopCategoriesChart,
} from "./components/Charts";
import TransactionsTable from "./components/TransactionsTable";
import ScoreSimulator from "./components/ScoreSimulator";

const REFRESH_MS = 5000;

export default function App() {
  const [health, setHealth] = useState(null);
  const [stats, setStats] = useState(null);
  const [txns, setTxns] = useState([]);
  const [error, setError] = useState(null);
  const [explanation, setExplanation] = useState(null);

  const refresh = useCallback(async () => {
    try {
      const [h, s, t] = await Promise.all([
        api.health(),
        api.stats(),
        api.transactions({ limit: 100 }),
      ]);
      setHealth(h);
      setStats(s);
      setTxns(t.items);
      setError(null);
    } catch (err) {
      setError(err.message);
    }
  }, []);

  useEffect(() => {
    refresh();
    const id = setInterval(refresh, REFRESH_MS);
    return () => clearInterval(id);
  }, [refresh]);

  async function showExplanation(id) {
    try {
      setExplanation(await api.explainById(id));
    } catch (err) {
      setError(err.message);
    }
  }

  const modelOk = health?.model_loaded;

  return (
    <div className="app">
      <header className="top">
        <div>
          <h1>Fraud Detection · Monitoring</h1>
          <div className="sub">
            Real-time transaction risk scoring
            {health?.model_name ? ` · model: ${health.model_name}` : ""}
          </div>
        </div>
        <span className="badge">
          <span className={`dot ${modelOk ? "ok" : "bad"}`} />
          {modelOk ? "Model online" : "Model offline"}
        </span>
      </header>

      {error && <div className="error">API error: {error}</div>}

      {stats && <StatCards stats={stats} />}

      <div className="grid main">
        <TransactionsTable items={txns} onExplain={showExplanation} />
        <ScoreSimulator onScored={refresh} />
      </div>

      {stats && (
        <div className="grid charts">
          <RiskBandChart bandCounts={stats.band_counts} />
          <HourlyVolumeChart hourly={stats.hourly_volume} />
        </div>
      )}

      {stats && stats.top_merchant_categories.length > 0 && (
        <div style={{ marginTop: 16 }}>
          <TopCategoriesChart categories={stats.top_merchant_categories} />
        </div>
      )}

      {explanation && (
        <div
          onClick={() => setExplanation(null)}
          style={{
            position: "fixed", inset: 0, background: "rgba(0,0,0,0.6)",
            display: "flex", alignItems: "center", justifyContent: "center",
            zIndex: 50,
          }}
        >
          <div className="card" style={{ maxWidth: 520, width: "90%" }}
            onClick={(e) => e.stopPropagation()}>
            <div className="toolbar">
              <h3 style={{ margin: 0, flex: 1 }}>
                Explanation · {(explanation.risk_score * 100).toFixed(1)}% risk
              </h3>
              <button className="ghost" onClick={() => setExplanation(null)}>
                Close
              </button>
            </div>
            <div className="muted" style={{ fontSize: 12, marginBottom: 6 }}>
              txn {explanation.transaction_id.slice(0, 8)}… · base{" "}
              {explanation.base_value.toFixed(3)}
            </div>
            {explanation.contributions.map((c) => (
              <div className="shap-row" key={c.feature}>
                <span className="shap-name" title={c.feature}>
                  {c.feature.replace(/^(num__|cat__)/, "")}
                </span>
                <div
                  className={`shap-bar ${
                    c.direction === "increases_risk" ? "pos" : "neg"
                  }`}
                  style={{
                    width: `${Math.min(
                      Math.abs(c.shap_value) * 120 + 4,
                      100
                    )}%`,
                  }}
                />
                <span className="muted">{c.shap_value.toFixed(3)}</span>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
