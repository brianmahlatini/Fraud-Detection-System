import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  Cell,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

const BAND_COLORS = { LOW: "#34d399", MEDIUM: "#fbbf24", HIGH: "#f87171" };
const axis = { stroke: "#8a93b2", fontSize: 11 };
const tooltipStyle = {
  background: "#1b2340",
  border: "1px solid #263056",
  borderRadius: 8,
  color: "#e8ecf7",
};

export function RiskBandChart({ bandCounts }) {
  const data = Object.entries(bandCounts).map(([name, value]) => ({ name, value }));
  const total = data.reduce((s, d) => s + d.value, 0);
  return (
    <div className="card">
      <h3>Risk band distribution</h3>
      <ResponsiveContainer width="100%" height={220}>
        <PieChart>
          <Pie
            data={data}
            dataKey="value"
            nameKey="name"
            innerRadius={55}
            outerRadius={85}
            paddingAngle={3}
          >
            {data.map((d) => (
              <Cell key={d.name} fill={BAND_COLORS[d.name]} />
            ))}
          </Pie>
          <Tooltip contentStyle={tooltipStyle} />
        </PieChart>
      </ResponsiveContainer>
      <div className="toolbar" style={{ justifyContent: "center" }}>
        {data.map((d) => (
          <span key={d.name} className={`pill ${d.name}`}>
            {d.name} {total ? Math.round((d.value / total) * 100) : 0}%
          </span>
        ))}
      </div>
    </div>
  );
}

export function HourlyVolumeChart({ hourly }) {
  const data = hourly.map((h) => ({ ...h, hour: h.hour.slice(5) }));
  return (
    <div className="card">
      <h3>Hourly volume vs. flagged fraud</h3>
      <ResponsiveContainer width="100%" height={220}>
        <AreaChart data={data}>
          <defs>
            <linearGradient id="g1" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#4f8cff" stopOpacity={0.6} />
              <stop offset="100%" stopColor="#4f8cff" stopOpacity={0.05} />
            </linearGradient>
          </defs>
          <XAxis dataKey="hour" tick={axis} />
          <YAxis tick={axis} allowDecimals={false} />
          <Tooltip contentStyle={tooltipStyle} />
          <Area
            type="monotone"
            dataKey="total"
            stroke="#4f8cff"
            fill="url(#g1)"
            name="Total"
          />
          <Area
            type="monotone"
            dataKey="fraud"
            stroke="#f87171"
            fill="#f8717133"
            name="Fraud"
          />
        </AreaChart>
      </ResponsiveContainer>
    </div>
  );
}

export function TopCategoriesChart({ categories }) {
  return (
    <div className="card">
      <h3>Top flagged merchant categories</h3>
      <ResponsiveContainer width="100%" height={220}>
        <BarChart data={categories} layout="vertical">
          <XAxis type="number" tick={axis} allowDecimals={false} />
          <YAxis type="category" dataKey="category" tick={axis} width={110} />
          <Tooltip contentStyle={tooltipStyle} cursor={{ fill: "#ffffff08" }} />
          <Bar dataKey="count" fill="#f87171" radius={[0, 6, 6, 0]} />
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}
