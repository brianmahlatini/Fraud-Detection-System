import { useState } from "react";

export default function TransactionsTable({ items, onExplain }) {
  const [filter, setFilter] = useState("ALL");
  const rows =
    filter === "ALL" ? items : items.filter((i) => i.risk_band === filter);

  return (
    <div className="card">
      <div className="toolbar">
        <h3 style={{ margin: 0, flex: 1 }}>Recent transactions</h3>
        {["ALL", "HIGH", "MEDIUM", "LOW"].map((b) => (
          <button
            key={b}
            className="ghost"
            style={{
              borderColor: filter === b ? "#4f8cff" : undefined,
              color: filter === b ? "#4f8cff" : undefined,
            }}
            onClick={() => setFilter(b)}
          >
            {b}
          </button>
        ))}
      </div>
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Time</th>
              <th>Customer</th>
              <th>Amount</th>
              <th>Category</th>
              <th>Country</th>
              <th>Risk</th>
              <th>Band</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((t) => (
              <tr key={t.id} onClick={() => onExplain(t.transaction_id)}>
                <td className="muted">
                  {new Date(t.scored_at).toLocaleTimeString()}
                </td>
                <td>{t.customer_id}</td>
                <td>R {t.amount.toLocaleString()}</td>
                <td>{t.merchant_category}</td>
                <td>{t.country}</td>
                <td>{(t.risk_score * 100).toFixed(1)}%</td>
                <td>
                  <span className={`pill ${t.risk_band}`}>{t.risk_band}</span>
                </td>
              </tr>
            ))}
            {rows.length === 0 && (
              <tr>
                <td colSpan={7} className="muted" style={{ textAlign: "center" }}>
                  No transactions yet — score one on the right, or run the seeder.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}
