// Records diagonal_blind.gif from the real app: Leela BT4 without its 24 diagonal heads (the diagonal-blind demo).
// Normal Leela would take the e3 bishop with check; the blind one grabs a knight the d3 bishop defends and loses its queen.
//
//     node Screenshots/record_diagonal_blind.mjs     (from the repo root)
//
// Needs Node 22+, Google Chrome, ffmpeg and the Leela BT4 weights. Written with Claude.
import { spawn, execFileSync } from 'node:child_process';
import { mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const REPO = dirname(dirname(fileURLToPath(import.meta.url)));
const CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const FEN = 'r1b1kb1r/pp2pppp/2n2n2/1Nq5/5P2/3BBN2/PPP3PP/R2Q1RK1 b kq - 7 10';
const WIDTH = 1500, HEIGHT = 880;      // the window; the gif is scaled to 1200 wide
const SPEED = 1.3;                     // playback speed of the gif against real time
const APP_PORT = 8797, CHROME_PORT = 9397;
const work = mkdtempSync(join(tmpdir(), 'demo-'));
const sleep = ms => new Promise(r => setTimeout(r, ms));

const app = spawn('python3', ['-m', 'chessformer_lens.app', 'bt4-diagonal-blind', '--web', '--no-browser', '--port', APP_PORT], { cwd: REPO, stdio: 'ignore' });
const chrome = spawn(CHROME, ['--headless=new', '--disable-gpu', '--no-first-run', '--hide-scrollbars', `--user-data-dir=${join(work, 'profile')}`,
  `--window-size=${WIDTH},${HEIGHT}`, `--remote-debugging-port=${CHROME_PORT}`, 'about:blank'], { stdio: 'ignore' });

// the DevTools connection: send(method, params) resolves with Chrome's reply
let target = null;
for (let i = 0; i < 100 && !target; i++) {
  await sleep(100);
  try { target = (await (await fetch(`http://127.0.0.1:${CHROME_PORT}/json`)).json()).find(t => t.type === 'page'); } catch (e) {}
}
const ws = new WebSocket(target.webSocketDebuggerUrl);
await new Promise(r => ws.addEventListener('open', r));
let nextId = 1;
const waiting = new Map();
ws.addEventListener('message', ev => { const m = JSON.parse(ev.data); if (waiting.has(m.id)) { waiting.get(m.id)(m); waiting.delete(m.id); } });
const send = (method, params = {}) => new Promise(r => { const id = nextId++; waiting.set(id, r); ws.send(JSON.stringify({ id, method, params })); });
const evaluate = async expression => (await send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true })).result.result.value;
const click = async (x, y) => {
  await send('Input.dispatchMouseEvent', { type: 'mouseMoved', x, y });
  await send('Input.dispatchMouseEvent', { type: 'mousePressed', x, y, button: 'left', clickCount: 1 });
  await send('Input.dispatchMouseEvent', { type: 'mouseReleased', x, y, button: 'left', clickCount: 1 });
};
const until = async (expr, tries = 300) => { for (let i = 0; i < tries && !(await evaluate(expr)); i++) await sleep(100); };

await send('Emulation.setDeviceMetricsOverride', { width: WIDTH, height: HEIGHT, deviceScaleFactor: 1, mobile: false });
for (let i = 0; i < 300; i++) {            // the server needs a few seconds to come up
  await send('Page.navigate', { url: `http://127.0.0.1:${APP_PORT}/` });
  await sleep(500);
  if (await evaluate(`typeof booted !== 'undefined'`)) break;
}
await until('booted', 900);
await sleep(2500);

// set the stage, off camera: the position, in set-up mode so nobody moves yet
await evaluate(`doSetFen('${FEN}')`);
await until('!busy && steerSet.length > 0 && !!ablPolicy()');
await sleep(1500);

// a pointer drawn on the page (a headless browser shows no cursor), with a ring that flashes on each click
await evaluate(`(() => {
  const c = document.createElement('div');
  c.innerHTML = '<svg width="22" height="22" viewBox="0 0 22 22"><path d="M3 2l14 8-6 1.6 3.4 6.4-2.6 1.4-3.4-6.4L4 17z" fill="#fff" stroke="#111" stroke-width="1.3"/></svg>';
  c.style.cssText = 'position:fixed;left:760px;top:470px;z-index:999;pointer-events:none';
  const ring = document.createElement('div');
  ring.style.cssText = 'position:fixed;z-index:998;pointer-events:none;width:26px;height:26px;margin:-11px 0 0 -11px;border-radius:50%;border:2px solid #6ea8fe;opacity:0';
  document.body.append(c, ring);
  window.cursorAt = [760, 470];
  window.moveCursor = (x, y, ms, easing) => { c.style.transition = 'left ' + ms + 'ms ' + easing + ', top ' + ms + 'ms ' + easing;
    c.style.left = x + 'px'; c.style.top = y + 'px'; window.cursorAt = [x, y]; };
  window.pulseCursor = () => { ring.style.left = cursorAt[0] + 'px'; ring.style.top = cursorAt[1] + 'px'; ring.style.transition = 'none'; ring.style.opacity = 1;
    setTimeout(() => { ring.style.transition = 'opacity .4s'; ring.style.opacity = 0; }, 80); };
})()`);
// the pointer glides with easing, slower over a longer distance
const glide = async (x, y) => {
  const [x0, y0] = JSON.parse(await evaluate('JSON.stringify(cursorAt)'));
  const ms = Math.round(Math.max(380, Math.min(950, 260 + 1.1 * Math.hypot(x - x0, y - y0))));
  await evaluate(`moveCursor(${x}, ${y}, ${ms}, 'cubic-bezier(.45,.05,.25,1)')`);
  await sleep(ms + 140);
  await send('Input.dispatchMouseEvent', { type: 'mouseMoved', x, y });      // the real mouse follows, so hover tooltips come and go
};
const centerOf = async js => JSON.parse(await evaluate(`(() => { const r = (${js}).getBoundingClientRect(); return JSON.stringify([r.left + r.width / 2, r.top + r.height / 2]); })()`));
const press = async js => { const [x, y] = await centerOf(js); await glide(x, y); await evaluate('pulseCursor()'); await click(x, y); };
const el = selector => `document.querySelector(${JSON.stringify(selector)})`;

// record: screenshots as fast as they come, each with its time
const frames = [];
let recording = true;
const t0 = Date.now();
const recorder = (async () => {
  while (recording) {
    const t = Date.now() - t0;
    const shot = await send('Page.captureScreenshot', { format: 'png' });
    const name = `f_${String(frames.length).padStart(5, '0')}.png`;
    writeFileSync(join(work, name), Buffer.from(shot.result.data, 'base64'));
    frames.push([name, t]);
  }
})();

await sleep(800);
// the steer set: hover its chip and the 24 heads are listed
let [x, y] = await centerOf(el('#steerchips .chip'));
await glide(x, y);
await sleep(2200);
// the policy: blue is normal Leela, red is diagonal-blind Leela
[x, y] = await centerOf(el('#policy .prow[data-uci="c5e3"]'));
await glide(x, y);
await sleep(1300);
[x, y] = await centerOf(el('#policy .prow[data-uci="c5b5"]'));
await glide(x, y);
await sleep(1500);
// play on as White: Leela moves for Black
[x, y] = await centerOf(el('#color'));
await glide(x, y);
await evaluate('pulseCursor()');
await evaluate(`(() => { const s = document.getElementById('color'); s.value = 'white'; s.dispatchEvent(new Event('change', {bubbles: true})); })()`);
await until('cur.san_history.length >= 1 && !busy');
await sleep(1800);
await press(el('#board .sq[data-sq="d3"]'));
await sleep(300);
await press(el('#board .sq[data-sq="b5"]'));                     // Bxb5 wins the queen
await until('cur.san_history.length >= 3 && !busy');
await sleep(3000);
recording = false;
await recorder;
console.log('played', await evaluate('cur.san_history.join(" ")'), '|', frames.length, 'frames over', (frames.at(-1)[1] / 1000).toFixed(1), 's');
chrome.kill();
app.kill();

// frames -> gif: each frame is shown until the next one's time
let list = '';
frames.forEach(([name, t], i) => {
  let next = t + 100;
  if (i + 1 < frames.length) next = frames[i + 1][1];
  list += `file '${name}'\nduration ${((next - t) / 1000).toFixed(3)}\n`;
});
writeFileSync(join(work, 'list.txt'), list);
const gif = process.env.OUT || join(REPO, 'Screenshots', 'diagonal_blind.gif');
execFileSync('ffmpeg', ['-v', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', join(work, 'list.txt'), '-vf',
  `setpts=PTS/${SPEED},fps=15,scale=1200:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle`,
  gif]);
console.log('wrote', gif);
process.exit(0);
