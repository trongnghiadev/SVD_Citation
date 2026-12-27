// Đo thời gian mở demo, tính cả trang trong trình duyệt (checklist ngày 19). Chạy trên máy chủ, cần Node >= 22 và
// Chrome hoặc Edge; không cần gói npm nào.
//
//   node results/demo/_do_trang.mjs <lần> "<ghi chú máy>" <cu|moi|moi_khong_mang>     (đủ ba tham số)
//
// 1. Mở sẵn một trình duyệt headless với hồ sơ tạm (không có bộ nhớ đệm trang), chưa vào trang demo.
// 2. Chạy `sh results/demo/_do_mo_demo.sh <lần> "<ghi chú>" <cách>`: script đó dựng container và in HEALTH_MS khi
//    /_stcore/health trả lời.
// 3. Ngay khi thấy HEALTH_MS thì mở http://localhost:8501. Một đoạn mã gắn vào trang xem mỗi 20 ms và ghi
//    performance.now() (gốc: lúc trình duyệt bắt đầu mở trang) khi trang hiện dòng "Nạp dữ liệu" và khi có nút "Tìm"
//    bấm được.
// 4. Nhập một câu, nhấn Enter, đo tới khi trang hiện đủ 40 kết quả (ket_qua_dau_ms). Bản mới chỉ đọc hàng của U lúc
//    tìm, nên phần này cho thấy việc đọc có bị dời sang lần tìm đầu hay không.
// 5. Ghi một dòng JSON vào results/demo/mo_demo_trinh_duyet.jsonl. tong_ms = health_ms + thời gian từ lúc nhận
//    HEALTH_MS tới lúc trang có cả hai dấu hiệu trên (đồng hồ của máy chủ).
//    tong_toi_ket_qua_ms = tong_ms + ket_qua_dau_ms (không tính thời gian gõ câu).
//
// Biến môi trường: DEMO_URL, DEMO_SCRIPT, DEMO_RA (để thử công cụ này với server giả), TRINH_DUYET (đường dẫn chrome).
import { spawn } from "node:child_process";
import { appendFileSync, existsSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const [lan, ghiChu, cach] = process.argv.slice(2);
if (!/^\d+$/.test(lan ?? "") || !["cu", "moi", "moi_khong_mang"].includes(cach)) {
  console.error('thiếu hoặc sai tham số\ncách dùng: node results/demo/_do_trang.mjs <lần, số nguyên> "<ghi chú máy>" <cu|moi|moi_khong_mang>');
  process.exit(2);
}
const URL_DEMO = process.env.DEMO_URL ?? "http://localhost:8501";
const SCRIPT = process.env.DEMO_SCRIPT ?? "results/demo/_do_mo_demo.sh";
const RA = process.env.DEMO_RA ?? "results/demo/mo_demo_trinh_duyet.jsonl";
const GOC = [process.env.ProgramFiles, process.env["ProgramFiles(x86)"]].filter(Boolean);
const trinhDuyet = process.env.TRINH_DUYET ?? GOC.flatMap(g => [join(g, "Google/Chrome/Application/chrome.exe"),
  join(g, "Microsoft/Edge/Application/msedge.exe")]).find(existsSync);
const CAU = "superconductivity in copper oxides";
const ngu = ms => new Promise(r => setTimeout(r, ms));

const hoSo = mkdtempSync(join(tmpdir(), "do_demo_"));
const td = spawn(trinhDuyet, ["--headless=new", "--remote-debugging-port=0", `--user-data-dir=${hoSo}`, "--no-first-run",
  "--disable-extensions", "--disable-background-networking", "about:blank"], { stdio: ["ignore", "ignore", "pipe"] });
const wsUrl = await new Promise((ok, loi) => {
  let s = "";
  td.stderr.on("data", d => { s += d; const m = s.match(/DevTools listening on (ws:\S+)/); if (m) ok(m[1]); });
  setTimeout(() => loi(new Error("trình duyệt không mở được")), 20000);
});
const ws = new WebSocket(wsUrl);
await new Promise(r => ws.addEventListener("open", r, { once: true }));
let so = 0; const cho = new Map();
ws.addEventListener("message", e => {
  const m = JSON.parse(e.data);
  if (m.id && cho.has(m.id)) { cho.get(m.id)(m); cho.delete(m.id); }
});
const goi = (method, params = {}, sessionId) => new Promise(r => {
  const id = ++so; cho.set(id, r); ws.send(JSON.stringify({ id, method, params, sessionId }));
});
const { result: { targetId } } = await goi("Target.createTarget", { url: "about:blank" });
const { result: { sessionId } } = await goi("Target.attachToTarget", { targetId, flatten: true });
await goi("Page.enable", {}, sessionId);
await goi("Page.addScriptToEvaluateOnNewDocument", { source: `
  window.__do = {};
  const iv = setInterval(() => {
    const d = window.__do, t = document.body ? document.body.innerText : "";
    if (d.dau_tien === undefined && t.trim()) d.dau_tien = performance.now();
    if (d.nap === undefined && t.includes("Nạp dữ liệu")) d.nap = performance.now();
    if (d.tim === undefined && [...document.querySelectorAll("button")].some(b => b.innerText.trim() === "Tìm" && !b.disabled))
      d.tim = performance.now();
    if (d.nap !== undefined && d.tim !== undefined) { d.xong_luc = Date.now(); clearInterval(iv); }
  }, 20);` }, sessionId);

const danhGia = async bt => (await goi("Runtime.evaluate", { expression: bt, returnByValue: true }, sessionId))
  .result?.result?.value;
async function timDau() {
  if (process.env.DEMO_URL) return null;            // server giả không có ô nhập
  await ngu(700);                                   // trang vẽ xong mới gõ được; không tính vào số đo
  await danhGia(`document.querySelector('input[type="text"]').focus()`);
  await goi("Input.insertText", { text: CAU }, sessionId);
  await danhGia(`addEventListener("keydown", e => { if (e.key === "Enter") window.__do.enter = performance.now(); },
    { capture: true, once: true });
    window.__iv2 = setInterval(() => {
      const d = window.__do;
      if (d.enter && document.querySelectorAll('a[href^="https://doi.org/"]').length >= 40) {
        d.kq = performance.now() - d.enter; clearInterval(window.__iv2); }
    }, 20); 0`);
  for (const type of ["keyDown", "keyUp"])
    await goi("Input.dispatchKeyEvent", { type, key: "Enter", code: "Enter", windowsVirtualKeyCode: 13, text: type === "keyDown" ? "\r" : undefined }, sessionId);
  const han = Date.now() + 30000;
  while (Date.now() < han) {
    const x = await danhGia("window.__do.kq ?? null");
    if (x !== null && x !== undefined) return x;
    await ngu(20);
  }
  return null;
}

let tHealth = null, healthMs = null, ra = "";
const p = spawn("sh", [SCRIPT, lan, ghiChu, cach], { stdio: ["ignore", "pipe", "inherit"] });
const doXong = new Promise((ok, loi) => {
  p.stdout.on("data", async d => {
    ra += d; process.stdout.write(d);
    const m = ra.match(/HEALTH_MS (\S+)/);
    if (!m || tHealth !== null) return;
    tHealth = Date.now(); healthMs = m[1] === "null" ? null : Number(m[1]);
    if (healthMs === null) return loi(new Error("server không trả lời"));
    await goi("Page.navigate", { url: URL_DEMO }, sessionId);
    const han = Date.now() + 180000;
    while (Date.now() < han) {
      const r = await goi("Runtime.evaluate", { expression: "JSON.stringify(window.__do||{})", returnByValue: true }, sessionId);
      const v = JSON.parse(r.result?.result?.value ?? "{}");
      if (v.xong_luc) {
        v.tim_dau = await timDau();
        return ok(v);
      }
      await ngu(20);
    }
    loi(new Error("trang không có dữ liệu sau 180 s"));
  });
});
let v = null, loiDo = null;
try { v = await doXong; } catch (e) { loiDo = e.message; }
const maSh = await new Promise(r => p.exitCode !== null ? r(p.exitCode) : p.on("exit", r));
const lam = x => x === undefined ? null : Math.round(x);
const dong = { lan: Number(lan), cach, thoi_diem: new Date().toISOString(), health_ms: healthMs,
  trang_co_du_lieu_ms: v && lam(v.nap), trang_co_nut_tim_ms: v && lam(v.tim), trang_chu_dau_tien_ms: v && lam(v.dau_tien),
  tong_ms: v && healthMs + (v.xong_luc - tHealth), ket_qua_dau_ms: v?.tim_dau ? lam(v.tim_dau) : null, cach_do: "performance.now() trong trình duyệt headless, tự động",
  loi: loiDo, ma_thoat_script: maSh };
appendFileSync(RA, JSON.stringify(dong) + "\n");
console.log(JSON.stringify(dong));
await goi("Browser.close"); ws.close();
await new Promise(r => td.exitCode !== null ? r() : td.on("exit", r));
await ngu(300);
try { rmSync(hoSo, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 }); } catch { /* thư mục tạm */ }
process.exit(loiDo ? 1 : 0);
