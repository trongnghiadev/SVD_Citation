// Mở demo bằng trình duyệt headless bị chặn mọi tên miền trừ localhost, bấm ba truy vấn trình diễn và ghi mọi yêu cầu mạng
// của trang (checklist ngày 19). In một dòng JSON.
//
//   node results/demo/_kiem_tat_mang.mjs
import { spawn } from "node:child_process";
import { existsSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const GOC = [process.env.ProgramFiles, process.env["ProgramFiles(x86)"]].filter(Boolean);
const trinhDuyet = process.env.TRINH_DUYET ?? GOC.flatMap(g => [join(g, "Google/Chrome/Application/chrome.exe"),
  join(g, "Microsoft/Edge/Application/msedge.exe")]).find(existsSync);
const ngu = ms => new Promise(r => setTimeout(r, ms));
const hoSo = mkdtempSync(join(tmpdir(), "tat_mang_"));
const td = spawn(trinhDuyet, ["--headless=new", "--remote-debugging-port=0", `--user-data-dir=${hoSo}`, "--no-first-run",
  "--disable-extensions", "--disable-background-networking", "--host-resolver-rules=MAP * ~NOTFOUND , EXCLUDE localhost",
  "about:blank"], { stdio: ["ignore", "ignore", "pipe"] });
const wsUrl = await new Promise(ok => { let s = ""; td.stderr.on("data", d => { s += d;
  const m = s.match(/DevTools listening on (ws:\S+)/); if (m) ok(m[1]); }); });
const ws = new WebSocket(wsUrl);
await new Promise(r => ws.addEventListener("open", r, { once: true }));
let so = 0; const cho = new Map(), yeuCau = [], hong = [], loiConsole = [];
ws.addEventListener("message", e => {
  const m = JSON.parse(e.data);
  if (m.id) { cho.get(m.id)?.(m); cho.delete(m.id); return; }
  if (m.method === "Network.requestWillBeSent") yeuCau.push(m.params.request.url);
  if (m.method === "Network.webSocketCreated") yeuCau.push(m.params.url);
  if (m.method === "Network.loadingFailed" && !m.params.canceled) hong.push(m.params.errorText);
  if (m.method === "Runtime.exceptionThrown") loiConsole.push(m.params.exceptionDetails.text);
});
const goi = (method, params = {}, sessionId) => new Promise(r => {
  const id = ++so; cho.set(id, r); ws.send(JSON.stringify({ id, method, params, sessionId })); });
const { result: { targetId } } = await goi("Target.createTarget", { url: "about:blank" });
const { result: { sessionId } } = await goi("Target.attachToTarget", { targetId, flatten: true });
for (const x of ["Page.enable", "Network.enable", "Runtime.enable"]) await goi(x, {}, sessionId);
const js = async bt => (await goi("Runtime.evaluate", { expression: bt, returnByValue: true, awaitPromise: true }, sessionId))
  .result?.result?.value;
const doi = async (bt, ms) => { const h = Date.now() + ms; while (Date.now() < h) { if (await js(bt)) return true; await ngu(50); }
  return false; };

await goi("Page.navigate", { url: "http://localhost:8501" }, sessionId);
const coTrang = await doi(`document.body && document.body.innerText.includes("Nạp dữ liệu")`, 60000);
await ngu(700);
const truyVan = [];
for (const cau of ["heart attack treatment", "superconductivity in copper oxides", "malaria vaccine"]) {
  const bam = await js(`(() => { const b = [...document.querySelectorAll("button")].find(b => b.innerText.trim() === ${JSON.stringify(cau)});
    if (!b) return false; b.click(); return true; })()`);
  const xong = await doi(`document.querySelector('input[type="text"]').value === ${JSON.stringify(cau)} &&
    document.querySelectorAll('a[href^="https://doi.org/"]').length === 40 &&
    !document.querySelector('[data-testid="stStatusWidget"]')`, 20000);
  truyVan.push({ cau, bam_duoc: bam, du_40_ket_qua: xong,
    so_dong_tu_trung: await js(`(document.body.innerText.match(/Từ trùng: |Không có từ trùng/g) || []).length`) });
  await ngu(500);
}
const thuNgoai = await js(`fetch("https://doi.org/", { mode: "no-cors" }).then(() => "được", e => "không được")`);
const cuaTrang = yeuCau.filter(u => !/^(data|blob|about):/.test(u) && u !== "https://doi.org/");
console.log(JSON.stringify({ co_trang: coTrang, truy_van: truyVan, so_yeu_cau: cuaTrang.length,
  may_chu_duoc_goi: [...new Set(cuaTrang.map(u => new URL(u).host))], yeu_cau_hong: [...new Set(hong)],
  loi_javascript: loiConsole, trinh_duyet_ra_ngoai: thuNgoai }));
await goi("Browser.close"); ws.close();
await new Promise(r => td.exitCode !== null ? r() : td.on("exit", r));
await ngu(300);
try { rmSync(hoSo, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 }); } catch { /* thư mục tạm */ }
process.exit(coTrang && truyVan.every(x => x.du_40_ket_qua) ? 0 : 1);
