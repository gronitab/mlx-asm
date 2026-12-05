#!/usr/bin/env python3
"""
Record live 1080x1920 (9:16 Mobile Shorts) Chromium captures on a clean warm-white
Apple/Anthropic theme (Newsreader + Inter + JetBrains Mono, #F4EFE6 paper, #FCFAF6 cards,
#D97757 clay accent, zero purple) streaming live from mlx-asm (http://100.64.0.4:8080).

Tests EVERY preset paired one-by-one:
  1) No Thinking   (enable_thinking=false, reasoning_effort="off")
  2) Max Thinking  (enable_thinking=true,  reasoning_effort="xhigh")
"""

import argparse
import json
import pathlib
import shutil
import time
from playwright.sync_api import sync_playwright

FONTS_DIR = pathlib.Path("/home/vasanth/projects/personalbrand/video-style/theme/fonts")

PRESETS = [
    (
        "01-cyberpunk-tokyo",
        "Cyberpunk Tokyo",
        "svg",
        "A richly detailed cyberpunk Tokyo street at night with neon kanji signs, wet reflective rain puddles, glowing vending machine, and flying cars in the purple mist",
    ),
    (
        "02-tourbillon-watch",
        "Tourbillon Watch",
        "svg",
        "A detailed cutaway illustration of a luxury mechanical tourbillon watch movement with interlocking brass gears, ruby jewels, balance wheel, and brushed steel bridges",
    ),
    (
        "03-mac-studio",
        "Isometric Mac Studio",
        "svg",
        "An ornate isometric Apple Mac Studio desk setup with Studio Display showing glowing GPU shaders, coffee mug, succulent plant, and warm sunset window light",
    ),
    (
        "04-solar-system",
        "Solar System",
        "svg",
        "A vibrant vintage astronomy poster of the solar system with sun corona, ringed Saturn, asteroid belt, elliptical orbits, and starfield",
    ),
    (
        "05-origami-dragon",
        "Origami Dragon",
        "svg",
        "A geometric origami neon dragon breathing plasma fire over dark mountain peaks with dramatic gradients",
    ),
    (
        "06-html-clock",
        "Interactive World Clock",
        "html",
        "A full standalone HTML+CSS+JS interactive analog and digital world clock with smooth sweeping second hand, glowing dark dial, and timezone toggles",
    ),
]

MOBILE_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<style>
@font-face { font-family: 'Newsreader'; src: url('file:///home/vasanth/projects/personalbrand/video-style/theme/fonts/Newsreader.ttf') format('truetype'); font-weight: 100 900; font-style: normal; }
@font-face { font-family: 'Newsreader'; src: url('file:///home/vasanth/projects/personalbrand/video-style/theme/fonts/Newsreader-Italic.ttf') format('truetype'); font-weight: 100 900; font-style: italic; }
@font-face { font-family: 'Inter'; src: url('file:///home/vasanth/projects/personalbrand/video-style/theme/fonts/Inter.ttf') format('truetype'); font-weight: 100 900; }
@font-face { font-family: 'JetBrains Mono'; src: url('file:///home/vasanth/projects/personalbrand/video-style/theme/fonts/JetBrainsMono.ttf') format('truetype'); font-weight: 100 800; }

:root {
  --paper: #F4EFE6;
  --card: #FCFAF6;
  --ink: #1C1B19;
  --ink2: #4A463F;
  --muted: #7C766B;
  --clay: #D97757;
  --clay-deep: #B4532F;
  --clay-wash: #F6DED2;
  --stone: #EAE3D7;
  --line: rgba(28,27,25,0.10);
}
* { box-sizing: border-box; margin: 0; padding: 0; }
html, body {
  width: 1080px; height: 1920px; overflow: hidden;
  background: var(--paper); color: var(--ink);
  font-family: 'Inter', -apple-system, sans-serif;
  -webkit-font-smoothing: antialiased;
}
.shell {
  width: 1080px; height: 1920px;
  padding: 96px 52px 84px 52px;
  display: flex; flex-direction: column; gap: 32px;
}
.top-meta {
  display: flex; align-items: center; justify-content: space-between;
}
.eyebrow {
  font-size: 20px; font-weight: 600; letter-spacing: 0.14em; text-transform: uppercase;
  color: var(--muted);
}
.mode-pill {
  display: inline-flex; align-items: center; gap: 11px;
  padding: 13px 26px; border-radius: 999px;
  font-size: 24px; font-weight: 600; letter-spacing: -0.01em;
  background: var(--stone); color: var(--ink);
  border: 1px solid var(--line);
  box-shadow: 0 6px 18px rgba(70,50,30,0.08);
}
.mode-pill.is-max {
  background: var(--clay-wash); color: var(--clay-deep);
  border-color: rgba(180,83,47,0.28);
}
.mode-dot {
  width: 11px; height: 11px; border-radius: 50%;
  background: var(--ink);
}
.mode-pill.is-max .mode-dot { background: var(--clay-deep); }

.title {
  font-family: 'Newsreader', Georgia, serif;
  font-size: 80px; font-weight: 500; line-height: 0.98; letter-spacing: -0.024em;
  color: var(--ink);
}

/* Main Stage Card */
.stage-card {
  position: relative;
  flex: 1; min-height: 0;
  background: var(--card);
  border: 1px solid var(--line);
  border-radius: 32px;
  box-shadow: 0 22px 54px rgba(70,50,30,0.13), 0 3px 10px rgba(70,50,30,0.06);
  overflow: hidden;
  display: flex; flex-direction: column;
}
.think-drawer {
  display: none;
  background: #FBF6EF;
  border-bottom: 1px solid var(--line);
  padding: 24px 30px;
  transition: max-height 0.25s ease;
}
.think-drawer.active { display: block; }
.think-hdr {
  display: flex; align-items: center; justify-content: space-between;
  font-size: 22px; font-weight: 600; color: var(--clay-deep);
}
.think-dot {
  display: inline-block; width: 10px; height: 10px; border-radius: 50%;
  background: var(--clay); margin-right: 10px;
}
.think-stream {
  margin-top: 14px;
  font-family: 'JetBrains Mono', monospace;
  font-size: 18px; line-height: 1.5; color: var(--ink2);
  height: 220px; overflow: hidden; white-space: pre-wrap; word-break: break-word;
  mask-image: linear-gradient(to bottom, transparent 0%, #000 18%, #000 100%);
  -webkit-mask-image: linear-gradient(to bottom, transparent 0%, #000 18%, #000 100%);
}
.think-drawer.collapsed .think-stream { display: none; }

.canvas-area {
  position: relative; flex: 1; min-height: 0;
  background: #FFFFFF;
  display: flex; align-items: center; justify-content: center;
  padding: 28px;
}
#svg-live {
  width: 100%; height: 100%;
  display: flex; align-items: center; justify-content: center;
}
#svg-live svg {
  width: 100%; height: 100%; max-width: 100%; max-height: 100%;
  border-radius: 18px;
}
#html-live {
  display: none; width: 100%; height: 100%;
  border: none; border-radius: 18px; background: #0e1116;
}
.waiting-state {
  text-align: center;
  font-family: 'Newsreader', Georgia, serif;
  font-style: italic; font-size: 40px; color: var(--muted);
}

/* Minimal 3-stat strip */
.stats-row {
  display: grid; grid-template-columns: repeat(3, 1fr); gap: 20px;
}
.stat-card {
  background: var(--card);
  border: 1px solid var(--line);
  border-radius: 24px;
  padding: 24px 28px;
  box-shadow: 0 10px 26px rgba(70,50,30,0.07);
}
.stat-val {
  font-family: 'Newsreader', Georgia, serif;
  font-size: 54px; font-weight: 500; line-height: 1.02; letter-spacing: -0.02em;
  color: var(--ink);
}
.stat-val.clay { color: var(--clay-deep); }
.stat-lbl {
  margin-top: 6px;
  font-size: 19px; font-weight: 500; color: var(--muted);
}

.foot {
  display: flex; justify-content: space-between; align-items: center;
  font-size: 20px; color: var(--muted); font-weight: 500;
  padding: 0 6px;
}
.status-chip {
  font-weight: 600; color: var(--ink2);
}
</style>
</head>
<body>
<div class="shell">
  <div class="top-meta">
    <div class="eyebrow" id="eyebrow">01 / 06 &middot; LIVE ON M3 ULTRA</div>
    <div class="mode-pill" id="mode-pill"><span class="mode-dot"></span><span id="mode-lbl">No Thinking</span></div>
  </div>
  <div class="title" id="title">Cyberpunk Tokyo</div>

  <div class="stage-card">
    <div class="think-drawer" id="think-drawer">
      <div class="think-hdr">
        <span><span class="think-dot"></span><span id="think-title">Max Thinking...</span></span>
        <span id="think-count">0 tok</span>
      </div>
      <div class="think-stream" id="think-stream"></div>
    </div>
    <div class="canvas-area">
      <div id="svg-live"><div class="waiting-state" id="wait-msg">Drawing live&hellip;</div></div>
      <iframe id="html-live" sandbox="allow-scripts"></iframe>
    </div>
  </div>

  <div class="stats-row">
    <div class="stat-card">
      <div class="stat-val clay" id="s-tps">--</div>
      <div class="stat-lbl">tokens / sec</div>
    </div>
    <div class="stat-card">
      <div class="stat-val" id="s-tok">0</div>
      <div class="stat-lbl">tokens</div>
    </div>
    <div class="stat-card">
      <div class="stat-val" id="s-sec">0.0s</div>
      <div class="stat-lbl">elapsed</div>
    </div>
  </div>

  <div class="foot">
    <span>Qwen4-35B-A3B Pure Q8_0</span>
    <span class="status-chip" id="status-chip">Streaming</span>
  </div>
</div>

<script>
function extractProgressiveSvg(text){
  const m = text.match(/<svg\b[\s\S]*/i);
  if(!m) return null;
  let s = m[0];
  const endIdx = s.search(/<\/svg>/i);
  if(endIdx !== -1) return s.slice(0, endIdx + 6);
  const lastLt = s.lastIndexOf('<'), lastGt = s.lastIndexOf('>');
  if(lastLt > lastGt) s = s.slice(0, lastLt);
  const stack = [];
  const re = /<(\/?)([a-zA-Z][\w:-]*)([^>]*)>/g;
  let t;
  const voids = new Set(['path','circle','ellipse','rect','line','polygon','polyline','stop','use','image','feGaussianBlur','feOffset','feMergeNode','feDropShadow','feFlood','feComposite','feBlend','animate','animateTransform']);
  while((t = re.exec(s)) !== null){
    const closing = t[1] === '/', name = t[2], attrs = t[3];
    if(closing){ while(stack.length && stack[stack.length-1] !== name) stack.pop(); if(stack.length) stack.pop(); }
    else if(!attrs.trim().endsWith('/') && !voids.has(name)){ stack.push(name); }
  }
  for(let i = stack.length - 1; i >= 0; i--) s += '</' + stack[i] + '>';
  if(!/<\/svg>$/i.test(s)) s += '</svg>';
  return s;
}
function extractHtmlDoc(text){
  const fence = text.match(/```html\s*([\s\S]*?)(?:```|$)/i);
  if(fence && /<(!doctype|html|style|script|canvas|body)/i.test(fence[1])) return fence[1];
  const raw = text.match(/<!doctype\s+html[\s\S]*/i) || text.match(/<html\b[\s\S]*/i);
  return raw ? raw[0] : null;
}

window.__runCapture = async function(cfg) {
  document.getElementById('eyebrow').textContent = cfg.eyebrow;
  document.getElementById('title').textContent = cfg.title;
  const mp = document.getElementById('mode-pill');
  const ml = document.getElementById('mode-lbl');
  mp.classList.toggle('is-max', cfg.isMax);
  ml.textContent = cfg.isMax ? 'Max Thinking' : 'No Thinking';
  document.getElementById('wait-msg').textContent = cfg.isMax ? 'Reasoning (xhigh)…' : 'Drawing live…';

  const thDrawer = document.getElementById('think-drawer');
  const thTitle = document.getElementById('think-title');
  const thCount = document.getElementById('think-count');
  const thStream = document.getElementById('think-stream');
  const sl = document.getElementById('svg-live');
  const hl = document.getElementById('html-live');
  const sTps = document.getElementById('s-tps');
  const sTok = document.getElementById('s-tok');
  const sSec = document.getElementById('s-sec');
  const stChip = document.getElementById('status-chip');

  const sys = cfg.kind === 'html'
    ? 'You are an elite frontend visual artist. Output ONE complete, self-contained HTML5 document (<!DOCTYPE html>...</html>) with embedded CSS and JS that fills the viewport cleanly. Start immediately with the code.'
    : 'You are an elite SVG illustrator. Output ONE complete, self-contained <svg viewBox="0 0 800 800" xmlns="http://www.w3.org/2000/svg">...</svg> artwork with rich layered gradients, lighting, shadows, and crisp vector paths. Keep coordinates inside 0..800 and ALWAYS close </svg>. Start immediately with the code.';

  const t0 = performance.now();
  let firstTok = 0, tokCount = 0, thinkToks = 0, contentToks = 0;
  let fullT = '', fullC = '', collapsedThink = false, lastHtmlTs = 0, rafPend = false;
  let finalStats = null, finishReason = '';
  let contentStartSec = 0;

  function renderArt(isFinal) {
    if (cfg.kind === 'html') {
      const doc = extractHtmlDoc(fullC);
      if (doc) {
        const now = performance.now();
        if (isFinal || now - lastHtmlTs > 220) {
          lastHtmlTs = now;
          sl.style.display = 'none';
          hl.style.display = 'block';
          hl.srcdoc = doc;
        }
      }
      return;
    }
    const svg = extractProgressiveSvg(fullC);
    if (svg) {
      sl.innerHTML = svg;
      const el = sl.querySelector('svg');
      if (el && !el.getAttribute('viewBox') && el.getAttribute('width') && el.getAttribute('height')) {
        el.setAttribute('viewBox', '0 0 ' + parseFloat(el.getAttribute('width')) + ' ' + parseFloat(el.getAttribute('height')));
      }
    }
  }
  function schedRender() {
    if (rafPend) return;
    rafPend = true;
    requestAnimationFrame(() => { rafPend = false; renderArt(false); });
  }

  const resp = await fetch(cfg.apiUrl, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      model: 'qwen4-35b-a3b',
      stream: true,
      enable_thinking: cfg.isMax,
      reasoning_effort: cfg.isMax ? 'xhigh' : 'off',
      temperature: cfg.isMax ? 1.0 : 0.7,
      top_p: cfg.isMax ? 0.95 : 0.80,
      top_k: 20,
      presence_penalty: 0.0,
      max_tokens: cfg.maxTokens,
      messages: [
        { role: 'system', content: sys },
        { role: 'user', content: cfg.prompt }
      ]
    })
  });
  if (!resp.ok) throw new Error('HTTP ' + resp.status);

  const reader = resp.body.getReader();
  const dec = new TextDecoder();
  let buf = '';
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    let nl;
    while ((nl = buf.indexOf('\n')) !== -1) {
      const line = buf.slice(0, nl).trim();
      buf = buf.slice(nl + 1);
      if (!line.startsWith('data:')) continue;
      const payload = line.slice(5).trim();
      if (payload === '[DONE]') continue;
      let obj;
      try { obj = JSON.parse(payload); } catch { continue; }
      const ch = obj.choices && obj.choices[0];
      if (ch && ch.finish_reason) finishReason = ch.finish_reason;
      if (ch && ch.delta) {
        const rc = ch.delta.reasoning_content || '';
        const ct = ch.delta.content || '';
        if (rc || ct) {
          tokCount++;
          const now = performance.now();
          if (!firstTok) firstTok = now;
          const elapsed = (now - t0) / 1000;
          const dt = Math.max(0.01, (now - firstTok) / 1000);
          sTok.textContent = tokCount.toLocaleString();
          sSec.textContent = elapsed.toFixed(1) + 's';
          if (tokCount > 3) sTps.textContent = ((tokCount - 1) / dt).toFixed(1);
          if (rc) {
            thinkToks++;
            thDrawer.classList.add('active');
            fullT += rc;
            const tail = fullT.length > 900 ? fullT.slice(-900) : fullT;
            thStream.textContent = tail;
            thStream.scrollTop = thStream.scrollHeight;
            thTitle.textContent = 'Max Thinking (xhigh)…';
            thCount.textContent = thinkToks.toLocaleString() + ' tok';
            stChip.textContent = 'Thinking';
          }
          if (ct) {
            if (!contentStartSec) contentStartSec = elapsed;
            contentToks++;
            if (fullT && !collapsedThink) {
              collapsedThink = true;
              thDrawer.classList.add('collapsed');
              thTitle.textContent = 'Thought complete';
              thCount.textContent = thinkToks.toLocaleString() + ' tok';
            }
            fullC += ct;
            stChip.textContent = 'Drawing live';
            schedRender();
          }
        }
      }
      if (obj.mlx_asm_stats) {
        finalStats = obj.mlx_asm_stats;
        sTps.textContent = finalStats.decode_tps.toFixed(1);
        sTok.textContent = finalStats.gen_tokens.toLocaleString();
      }
    }
  }
  renderArt(true);
  const totalSec = (performance.now() - t0) / 1000;
  sSec.textContent = totalSec.toFixed(1) + 's';
  stChip.textContent = 'Complete';

  const svgEl = sl.querySelector('svg');
  const shapes = svgEl ? svgEl.querySelectorAll('path,circle,ellipse,rect,polygon,polyline,line,text').length : 0;
  return {
    finishReason,
    totalSec: Math.round(totalSec * 100) / 100,
    contentStartSec: Math.round(contentStartSec * 100) / 100,
    thinkToks,
    contentToks,
    thinkChars: fullT.length,
    contentChars: fullC.length,
    shapes,
    hasSvgClose: /<\/svg>/i.test(fullC),
    hasHtmlClose: /<\/html>/i.test(fullC),
    stats: finalStats,
    code: fullC,
  };
};
</script>
</body>
</html>
"""


def record_one(api_url: str, idx: int, total: int, slug: str, title: str, kind: str, prompt: str,
               mode: str, max_tok: int, out_dir: pathlib.Path):
    is_max = (mode == "max_think")
    rdir = out_dir / f"{slug}__{mode}"
    rdir.mkdir(parents=True, exist_ok=True)
    tmp_vid = rdir / "_raw"
    if tmp_vid.exists():
        shutil.rmtree(tmp_vid)
    tmp_vid.mkdir(parents=True, exist_ok=True)

    html_file = out_dir / "_mobile_runner.html"
    html_file.write_text(MOBILE_HTML)

    print(f"==> [{idx}/{total}] {slug} [{mode}] (max_tok={max_tok})...", flush=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, executable_path="/usr/bin/chromium")
        context = browser.new_context(
            viewport={"width": 1080, "height": 1920},
            record_video_dir=str(tmp_vid),
            record_video_size={"width": 1080, "height": 1920},
        )
        page = context.new_page()
        page.goto(f"file://{html_file}", wait_until="load")
        page.wait_for_timeout(300)

        res = page.evaluate(
            """(cfg) => window.__runCapture(cfg)""",
            {
                "apiUrl": api_url,
                "eyebrow": f"{idx:02d} / {total:02d} · LIVE ON M3 ULTRA",
                "title": title,
                "kind": kind,
                "prompt": prompt,
                "isMax": is_max,
                "maxTokens": max_tok,
            },
        )
        hold_ms = 2600 if kind == "html" else 1600
        page.wait_for_timeout(hold_ms)
        page.screenshot(path=str(rdir / "final.png"))

        code = res.pop("code", "")
        (rdir / ("artwork.html" if kind == "html" else "artwork.svg")).write_text(code)

        vid_path = page.video.path()
        context.close()
        browser.close()

    final_webm = rdir / "recording.webm"
    if vid_path and pathlib.Path(vid_path).exists():
        shutil.move(vid_path, final_webm)
    shutil.rmtree(tmp_vid, ignore_errors=True)

    res.update({"slug": slug, "title": title, "kind": kind, "mode": mode, "video": str(final_webm)})
    (rdir / "meta.json").write_text(json.dumps(res, indent=2) + "\n")
    st = res.get("stats") or {}
    print(
        f"    done {res['totalSec']}s | dec={st.get('decode_tps', 0):.1f} t/s pre={st.get('prefill_tps', 0):.0f} "
        f"| think={res['thinkToks']}t draw={res['contentToks']}t (starts@{res['contentStartSec']}s) "
        f"| shapes={res['shapes']} fin={res['finishReason']}",
        flush=True,
    )
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://100.64.0.4:8080/v1/chat/completions")
    ap.add_argument("--out", default="/home/vasanth/video-work/mlx-asm-shorts/captures")
    ap.add_argument("--only", default="all")
    ap.add_argument("--modes", default="no_think,max_think")
    ap.add_argument("--no-think-max", type=int, default=8192)
    ap.add_argument("--max-think-max", type=int, default=24576)
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    only = None if args.only == "all" else {s.strip() for s in args.only.split(",")}

    results = []
    for i, (slug, title, kind, prompt) in enumerate(PRESETS, 1):
        if only and slug not in only:
            continue
        for mode in modes:
            mt = args.max_think_max if mode == "max_think" else args.no_think_max
            results.append(record_one(args.api, i, len(PRESETS), slug, title, kind, prompt, mode, mt, out_dir))

    (out_dir / "manifest.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved {len(results)} captures to {out_dir}")


if __name__ == "__main__":
    main()
