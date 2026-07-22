/**
 * Capture dashboard screenshots for the README.
 *
 * Prerequisites (see README "Screenshots" section): backend running on :8000
 * with a trained model and seeded data, and the frontend dev server on :5173.
 *
 *   node scripts/capture-screenshots.mjs [outputDir]
 *
 * Defaults to ../docs/screenshots relative to the frontend folder.
 */
import { chromium } from "playwright";

const OUT = process.argv[2] || "../docs/screenshots";
const FE = process.env.FE_URL || "http://127.0.0.1:5173";
const API = process.env.API_URL || "http://127.0.0.1:8000";

const browser = await chromium.launch();
const ctx = await browser.newContext({
  viewport: { width: 1480, height: 940 },
  deviceScaleFactor: 2,
});
const page = await ctx.newPage();

// 1) Full dashboard
await page.goto(FE, { waitUntil: "networkidle" });
await page.waitForSelector(".stat .value");
await page.waitForSelector("table tbody tr");
await page.waitForTimeout(2500); // let recharts animate in
await page.screenshot({ path: `${OUT}/dashboard.png`, fullPage: true });
console.log("saved dashboard.png");

// 2) Score simulator with a suspicious transaction + SHAP
await page.getByRole("button", { name: "Suspicious" }).click();
await page.getByRole("button", { name: /Score transaction/i }).click();
await page.waitForSelector(".result .score");
await page.waitForTimeout(800);
const simCard = page.locator(".card", { hasText: "Score a transaction" });
await simCard.screenshot({ path: `${OUT}/score-simulator.png` });
console.log("saved score-simulator.png");

// 3) Explanation modal (click a high-risk row if present, else first row)
const highRow = page.locator("tbody tr", { hasText: "HIGH" }).first();
const target = (await highRow.count()) ? highRow : page.locator("tbody tr").first();
await target.click();
await page.waitForTimeout(1200);
const modal = page.locator("div").filter({ hasText: /Explanation ·/ }).last();
if (await page.locator(".shap-bar").count()) {
  await page.screenshot({ path: `${OUT}/explanation.png` });
  console.log("saved explanation.png");
}

// 4) API docs (Swagger UI)
const docs = await ctx.newPage();
await docs.goto(`${API}/docs`, { waitUntil: "networkidle" });
await docs.waitForSelector(".swagger-ui .opblock");
await docs.waitForTimeout(1000);
await docs.screenshot({ path: `${OUT}/api-docs.png`, fullPage: true });
console.log("saved api-docs.png");

await browser.close();
console.log("done");
