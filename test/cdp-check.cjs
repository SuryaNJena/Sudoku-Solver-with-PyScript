/*
 * Deterministic end-to-end check of the real page through the Chrome DevTools
 * Protocol.  No virtual time, no automation framework: Node's built-in
 * WebSocket talks to a headless Chrome that was started with
 * --remote-debugging-port=9222.
 *
 *   node test/cdp-check.cjs <url> <screenshot.png> [expected-solution]
 */
"use strict";

const fs = require("fs");

const url = process.argv[2];
const shotPath = process.argv[3];
const expected = process.argv[4] || null;
const CDP = "http://127.0.0.1:9222";

function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms));
}

async function main() {
  let targets = [];
  for (let i = 0; i < 40; i++) {
    try {
      targets = await (await fetch(CDP + "/json/list")).json();
      if (targets.length) break;
    } catch (err) {
      /* chrome still starting */
    }
    await sleep(250);
  }
  const page = targets.find((t) => t.type === "page");
  if (!page) throw new Error("no page target reached CDP");

  const ws = new WebSocket(page.webSocketDebuggerUrl);
  await new Promise((resolve, reject) => {
    ws.onopen = resolve;
    ws.onerror = () => reject(new Error("websocket failed"));
  });

  let nextId = 0;
  const pending = new Map();
  ws.onmessage = (event) => {
    const message = JSON.parse(event.data);
    const entry = pending.get(message.id);
    if (!entry) return;
    pending.delete(message.id);
    if (message.error) entry.reject(new Error(message.error.message));
    else entry.resolve(message.result);
  };

  function send(method, params) {
    const id = ++nextId;
    return new Promise((resolve, reject) => {
      pending.set(id, { resolve, reject });
      ws.send(JSON.stringify({ id, method, params: params || {} }));
    });
  }

  async function evaluate(expression, awaitPromise) {
    const result = await send("Runtime.evaluate", {
      expression,
      awaitPromise: Boolean(awaitPromise),
      returnByValue: true,
    });
    if (result.exceptionDetails) {
      throw new Error(
        (result.exceptionDetails.exception && result.exceptionDetails.exception.description) ||
          result.exceptionDetails.text
      );
    }
    return result.result.value;
  }

  await send("Page.enable");
  await send("Runtime.enable");
  if (url) await send("Page.navigate", { url });

  const report = {};

  // 1. wait for the page + the Python engine (real time, up to 120 s)
  report.boot = await evaluate(
    `(async () => {
       const t0 = Date.now();
       while (!document.getElementById('board') && Date.now() - t0 < 30000) {
         await new Promise(r => setTimeout(r, 100));
       }
       const bootMs = Date.now() - t0;
       while (!window.sudokuPyReady && Date.now() - t0 < 120000) {
         await new Promise(r => setTimeout(r, 200));
       }
       return {
         boardBuilt: !!document.getElementById('board'),
         cells: document.querySelectorAll('#board input').length,
         pythonReady: !!window.sudokuPyReady,
         bootMs,
         waitMs: Date.now() - t0,
         badge: (document.getElementById('engine-label') || {}).textContent || '',
       };
     })()`,
    true
  );

  // 2. solve by clicking the real button
  report.solve = await evaluate(
    `(async () => {
       document.getElementById('solve-btn').click();
       await new Promise(r => setTimeout(r, 400));
       return {
         status: document.getElementById('status').textContent,
         board: Array.from(document.querySelectorAll('#board input')).map(el => el.value || '0').join(''),
         solvedCells: document.querySelectorAll('#board .solved').length,
       };
     })()`,
    true
  );
  if (expected) report.solve.matchesExpected = report.solve.board === expected;

  var shotAfterSolve = shotPath ? shotPath.replace(/\.png$/, "-solved.png") : null;
  if (shotAfterSolve) {
    const shot = await send("Page.captureScreenshot", { format: "png", captureBeyondViewport: true });
    fs.writeFileSync(shotAfterSolve, Buffer.from(shot.data, "base64"));
    report.screenshotSolved = shotAfterSolve;
  }

  // 3. scan the bundled demo photo through the real UI path
  report.scan = await evaluate(
    `(async () => {
       window.SudokuScan.loadDemo();
       const t0 = Date.now();
       while (!document.getElementById('scan-stats').textContent && Date.now() - t0 < 30000) {
         await new Promise(r => setTimeout(r, 100));
       }
       await new Promise(r => setTimeout(r, 150));
       const stats = document.getElementById('scan-stats').textContent;
       document.getElementById('scan-apply').click();
       await new Promise(r => setTimeout(r, 300));
       return {
         stats,
         board: Array.from(document.querySelectorAll('#board input')).map(el => el.value || '0').join(''),
         uncertain: document.querySelectorAll('#board .uncertain').length,
         conflicts: document.querySelectorAll('#board .conflict').length,
         status: document.getElementById('status').textContent,
       };
     })()`,
    true
  );

  // 4. screenshot of the current state
  if (shotPath) {
    const shot = await send("Page.captureScreenshot", { format: "png", captureBeyondViewport: true });
    fs.writeFileSync(shotPath, Buffer.from(shot.data, "base64"));
    report.screenshot = shotPath;
  }

  console.log(JSON.stringify(report, null, 2));
  ws.close();
}

main().catch((err) => {
  console.error("CDP check failed:", err.message);
  process.exit(1);
});
