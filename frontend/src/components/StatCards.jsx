export default function StatCards({ stats }) {
  const cards = [
    { label: "Transactions scored", value: stats.total_scored.toLocaleString() },
    {
      label: "Flagged as fraud",
      value: stats.flagged_fraud.toLocaleString(),
      high: true,
    },
    { label: "Fraud rate", value: `${(stats.fraud_rate * 100).toFixed(2)}%` },
    {
      label: "Amount flagged",
      value: `R ${stats.total_amount_flagged.toLocaleString(undefined, {
        maximumFractionDigits: 0,
      })}`,
    },
  ];
  return (
    <div className="grid stats">
      {cards.map((c) => (
        <div className="card stat" key={c.label}>
          <div className={`value ${c.high ? "high" : ""}`}>{c.value}</div>
          <div className="label">{c.label}</div>
        </div>
      ))}
    </div>
  );
}
