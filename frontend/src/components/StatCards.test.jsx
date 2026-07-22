import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import StatCards from "./StatCards";

describe("StatCards", () => {
  it("renders the key fraud metrics", () => {
    render(
      <StatCards
        stats={{
          total_scored: 1200,
          flagged_fraud: 37,
          fraud_rate: 0.0308,
          avg_risk_score: 0.12,
          total_amount_flagged: 45210,
        }}
      />
    );
    // Number grouping is locale-dependent (e.g. "1,200" vs "1 200" with a
    // non-breaking space), so match on the digits alone.
    const digits = (n) => (_, el) =>
      el?.className?.includes("value") &&
      el.textContent.replace(/\D/g, "") === String(n);
    expect(screen.getByText(digits(1200))).toBeDefined();
    expect(screen.getByText("37")).toBeDefined();
    expect(screen.getByText("3.08%")).toBeDefined();
    expect(screen.getByText("Fraud rate")).toBeDefined();
    expect(screen.getByText("Transactions scored")).toBeDefined();
  });
});
