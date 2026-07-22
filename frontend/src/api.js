// Thin API client. In dev, Vite proxies /api + /health to the backend.
// In production, VITE_API_BASE_URL points at the deployed API.
const BASE = import.meta.env.VITE_API_BASE_URL || "";

async function request(path, options) {
  const res = await fetch(`${BASE}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!res.ok) {
    const detail = await res.text();
    throw new Error(`${res.status} ${res.statusText}: ${detail}`);
  }
  return res.json();
}

export const api = {
  health: () => request("/health"),
  stats: () => request("/api/v1/stats"),
  transactions: (params = {}) => {
    const q = new URLSearchParams(params).toString();
    return request(`/api/v1/transactions${q ? `?${q}` : ""}`);
  },
  score: (txn) =>
    request("/api/v1/score", { method: "POST", body: JSON.stringify(txn) }),
  explain: (txn) =>
    request("/api/v1/explain", { method: "POST", body: JSON.stringify(txn) }),
  explainById: (id) => request(`/api/v1/explain/${id}`),
};
