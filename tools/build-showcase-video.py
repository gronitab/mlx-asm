#!/usr/bin/env python3
"""
Assemble a polished, social-ready 1920x1080 @ 30fps showcase video from real live
Chromium captures of mlx-asm Studio (all 6 presets, Non-Thinking vs Thinking) + pi harness.
"""

import json
import pathlib
import subprocess
from playwright.sync_api import sync_playwright

WORK = pathlib.Path("/home/vasanth/video-work/mlx-asm-showcase")
CAP = WORK / "captures"
PI_DIR = WORK / "pi-runs/cyberpunk-tokyo"
BUILD = WORK / "build"
BUILD.mkdir(parents=True, exist_ok=True)
OUT_MP4 = WORK / "mlx-asm-qwen4-showcase-1080p.mp4"


def run(cmd):
    subprocess.run(cmd, check=True)


def probe_dur(path: pathlib.Path) -> float:
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(path)
    ], text=True).strip()
    return float(out)


def render_html_png(html: str, out_png: pathlib.Path, transparent: bool = False):
    with sync_playwright() as p:
        b = p.chromium.launch(headless=True, executable_path="/usr/bin/chromium")
        page = b.new_page(viewport={"width": 1920, "height": 1080})
        page.set_content(html, wait_until="load")
        page.wait_for_timeout(150)
        page.screenshot(path=str(out_png), omit_background=transparent)
        b.close()


BASE_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;700&display=swap');
* { box-sizing: border-box; margin: 0; padding: 0; }
html, body {
  width: 1920px; height: 1080px; overflow: hidden;
  font-family: -apple-system, BlinkMacSystemFont, 'Inter', 'SF Pro Display', 'Segoe UI', sans-serif;
  color: #f1f5f9;
  -webkit-font-smoothing: antialiased;
}
.mono { font-family: 'JetBrains Mono', 'SF Mono', ui-monospace, monospace; }
"""


def make_hero_card(out_png: pathlib.Path):
    html = f"""<!DOCTYPE html><html><head><style>{BASE_CSS}
    body {{
      background:
        radial-gradient(900px 520px at 20% 20%, rgba(99,102,241,0.22), transparent 65%),
        radial-gradient(800px 500px at 82% 78%, rgba(16,185,129,0.16), transparent 65%),
        #070a10;
      display: flex; flex-direction: column; justify-content: center; align-items: center;
      padding: 96px;
    }}
    .pill {{
      display: inline-flex; align-items: center; gap: 12px;
      padding: 12px 26px; border-radius: 999px;
      background: rgba(15,23,42,0.85); border: 1px solid rgba(148,163,184,0.24);
      font-size: 20px; font-weight: 600; letter-spacing: 0.12em; color: #94a3b8;
      margin-bottom: 36px;
    }}
    .dot {{ width: 12px; height: 12px; border-radius: 50%; background: #34d399; box-shadow: 0 0 18px #34d399; }}
    h1 {{
      font-size: 132px; font-weight: 800; letter-spacing: -0.045em; line-height: 1;
      background: linear-gradient(135deg, #ffffff 0%, #c7d2fe 55%, #34d399 100%);
      -webkit-background-clip: text; -webkit-text-fill-color: transparent;
      margin-bottom: 24px;
    }}
    .sub {{
      font-size: 38px; font-weight: 500; color: #cbd5e1; letter-spacing: -0.015em;
      margin-bottom: 64px; text-align: center;
    }}
    .stats {{
      display: grid; grid-template-columns: repeat(3, 1fr); gap: 28px; width: 1460px;
    }}
    .card {{
      background: rgba(15,23,42,0.72); border: 1px solid rgba(148,163,184,0.18);
      border-radius: 22px; padding: 34px 36px;
    }}
    .val {{ font-size: 56px; font-weight: 800; letter-spacing: -0.03em; margin-bottom: 8px; }}
    .v-green {{ color: #34d399; }}
    .v-blue  {{ color: #38bdf8; }}
    .v-amber {{ color: #fbbf24; }}
    .lbl {{ font-size: 22px; color: #94a3b8; font-weight: 500; }}
    .foot {{
      position: absolute; bottom: 54px; font-size: 22px; color: #64748b; letter-spacing: 0.04em;
    }}
    </style></head><body>
      <div class="pill"><span class="dot"></span>PURE C11 &middot; ARM64 NEON &middot; METAL &middot; ZERO PYTHON</div>
      <h1>mlx-asm</h1>
      <div class="sub">Qwen4-35B-A3B Pure Q8_0 + DFlash2 + Engram RAM Warm &middot; Apple M3 Ultra</div>
      <div class="stats">
        <div class="card"><div class="val v-blue mono">1,558 tok/s</div><div class="lbl">Cold Prefill (11.5 GB Engram in RAM)</div></div>
        <div class="card"><div class="val v-green mono">120&ndash;176 tok/s</div><div class="lbl">Lossless Q8_0 Decode (DFlash2 Spec)</div></div>
        <div class="card"><div class="val v-amber mono">6 Live Presets</div><div class="lbl">Non-Thinking vs Thinking + pi Harness</div></div>
      </div>
      <div class="foot mono">LIVE UNEDITED CHROMIUM CAPTURES &middot; SPED UP FOR VIEWING</div>
    </body></html>"""
    render_html_png(html, out_png)


def make_split_chrome(
    out_png: pathlib.Path,
    step_num: str,
    title: str,
    speed_badge: str,
    left_tag: str,
    left_metric: str,
    left_accent: str,
    right_tag: str,
    right_metric: str,
    right_accent: str,
    footer_note: str,
):
    """Render a 1920x1080 transparent overlay frame with two 912x513 windows cleanly cut out
    at (36, 210) and (972, 210) — wait: we render an opaque background with exact window borders
    and composite the two 912x513 video streams right on top!"""
    html = f"""<!DOCTYPE html><html><head><style>{BASE_CSS}
    body {{
      background:
        radial-gradient(700px 380px at 15% 0%, rgba(99,102,241,0.16), transparent 65%),
        radial-gradient(700px 380px at 85% 0%, rgba(16,185,129,0.12), transparent 65%),
        #070a10;
    }}
    .top {{
      position: absolute; top: 34px; left: 40px; right: 40px; height: 92px;
      display: flex; align-items: center; justify-content: space-between;
    }}
    .tl {{ display: flex; align-items: center; gap: 20px; }}
    .num {{
      font-size: 22px; font-weight: 700; color: #38bdf8;
      background: rgba(56,189,248,0.12); border: 1px solid rgba(56,189,248,0.35);
      padding: 8px 16px; border-radius: 12px;
    }}
    .title {{ font-size: 46px; font-weight: 800; letter-spacing: -0.03em; color: #f8fafc; }}
    .badge {{
      display: inline-flex; align-items: center; gap: 10px;
      padding: 11px 22px; border-radius: 999px;
      background: rgba(251,191,36,0.13); border: 1px solid rgba(251,191,36,0.42);
      color: #fcd34d; font-size: 21px; font-weight: 700; letter-spacing: 0.06em;
    }}
    .panel-hdr {{
      position: absolute; top: 152px; height: 54px; width: 912px;
      display: flex; align-items: center; justify-content: space-between;
      padding: 0 22px; border-radius: 14px 14px 0 0;
      background: #111827; border: 1px solid #263147; border-bottom: none;
    }}
    .ph-l {{ left: 36px; }}
    .ph-r {{ left: 972px; }}
    .ptag {{ font-size: 22px; font-weight: 700; letter-spacing: 0.02em; display: flex; align-items: center; gap: 10px; }}
    .pdot {{ width: 11px; height: 11px; border-radius: 50%; }}
    .pmet {{ font-size: 21px; font-weight: 700; color: #cbd5e1; }}
    .frame-box {{
      position: absolute; top: 206px; width: 912px; height: 513px;
      background: #0b0e14; border: 1px solid #263147;
      box-shadow: 0 24px 60px rgba(0,0,0,0.55);
    }}
    .fb-l {{ left: 36px; }}
    .fb-r {{ left: 972px; }}
    .foot-bar {{
      position: absolute; left: 36px; right: 36px; top: 752px; bottom: 38px;
      background: rgba(15,23,42,0.75); border: 1px solid rgba(148,163,184,0.16);
      border-radius: 18px; padding: 28px 36px;
      display: flex; flex-direction: column; justify-content: space-between;
    }}
    .fn-lbl {{ font-size: 18px; font-weight: 700; letter-spacing: 0.12em; color: #64748b; text-transform: uppercase; }}
    .fn-txt {{ font-size: 30px; font-weight: 600; color: #e2e8f0; line-height: 1.38; }}
    .fn-meta {{ display: flex; justify-content: space-between; align-items: center; font-size: 20px; color: #94a3b8; }}
    </style></head><body>
      <div class="top">
        <div class="tl">
          <div class="num mono">{step_num}</div>
          <div class="title">{title}</div>
        </div>
        <div class="badge mono">{speed_badge}</div>
      </div>

      <div class="panel-hdr ph-l">
        <div class="ptag"><span class="pdot" style="background:{left_accent}"></span>{left_tag}</div>
        <div class="pmet mono" style="color:{left_accent}">{left_metric}</div>
      </div>
      <div class="panel-hdr ph-r">
        <div class="ptag"><span class="pdot" style="background:{right_accent}"></span>{right_tag}</div>
        <div class="pmet mono" style="color:{right_accent}">{right_metric}</div>
      </div>

      <div class="frame-box fb-l"></div>
      <div class="frame-box fb-r"></div>

      <div class="foot-bar">
        <div class="fn-lbl mono">WHAT YOU ARE SEEING &middot; REAL LIVE BROWSER RECORDING</div>
        <div class="fn-txt">{footer_note}</div>
        <div class="fn-meta mono">
          <span>mlx-asm Studio &middot; Qwen4-35B-A3B Q8_0 (100% Lossless)</span>
          <span>Apple M3 Ultra &middot; DFlash2 + Engram RAM Warm</span>
        </div>
      </div>
    </body></html>"""
    render_html_png(html, out_png)


def make_pi_card(out_png: pathlib.Path, art_png: pathlib.Path):
    import base64
    b64 = base64.b64encode(art_png.read_bytes()).decode()
    html = f"""<!DOCTYPE html><html><head><style>{BASE_CSS}
    body {{
      background:
        radial-gradient(800px 500px at 78% 45%, rgba(236,72,153,0.16), transparent 65%),
        radial-gradient(700px 450px at 15% 20%, rgba(56,189,248,0.14), transparent 65%),
        #070a10;
      padding: 46px 52px; display: flex; flex-direction: column; gap: 28px;
    }}
    .top {{ display: flex; align-items: center; justify-content: space-between; }}
    .tl {{ display: flex; align-items: center; gap: 18px; }}
    .num {{ font-size: 22px; font-weight: 700; color: #f472b6; background: rgba(244,114,182,0.13); border: 1px solid rgba(244,114,182,0.38); padding: 8px 16px; border-radius: 12px; }}
    .title {{ font-size: 46px; font-weight: 800; letter-spacing: -0.03em; }}
    .pill {{ padding: 10px 20px; border-radius: 999px; background: rgba(52,211,153,0.12); border: 1px solid rgba(52,211,153,0.38); color: #34d399; font-size: 20px; font-weight: 700; }}
    .grid {{ display: grid; grid-template-columns: 740px 1fr; gap: 36px; flex: 1; min-height: 0; }}
    .term {{
      background: #0d121d; border: 1px solid #263147; border-radius: 20px; padding: 28px 30px;
      display: flex; flex-direction: column; gap: 18px;
      box-shadow: 0 24px 60px rgba(0,0,0,0.5);
    }}
    .dots {{ display: flex; gap: 9px; align-items: center; margin-bottom: 4px; }}
    .d {{ width: 13px; height: 13px; border-radius: 50%; }}
    .cmd {{ font-size: 19px; color: #38bdf8; line-height: 1.5; background: rgba(15,23,42,0.9); border: 1px solid #1e293b; border-radius: 12px; padding: 16px 18px; }}
    .step {{
      background: rgba(15,23,42,0.75); border: 1px solid rgba(148,163,184,0.16);
      border-radius: 14px; padding: 18px 20px;
    }}
    .st-h {{ font-size: 21px; font-weight: 700; margin-bottom: 8px; display: flex; justify-content: space-between; }}
    .st-b {{ font-size: 19px; color: #cbd5e1; line-height: 1.48; }}
    .art-wrap {{
      background: #0d121d; border: 1px solid #263147; border-radius: 20px; padding: 18px;
      display: flex; flex-direction: column; gap: 12px;
      box-shadow: 0 24px 60px rgba(0,0,0,0.55);
    }}
    .art-wrap img {{ width: 100%; height: 100%; object-fit: contain; border-radius: 12px; background: #070a10; flex: 1; min-height: 0; }}
    .art-cap {{ display: flex; justify-content: space-between; font-size: 19px; color: #94a3b8; padding: 4px 6px; }}
    </style></head><body>
      <div class="top">
        <div class="tl">
          <div class="num mono">PI HARNESS</div>
          <div class="title">Multi-Turn SVG Refinement via pi CLI</div>
        </div>
        <div class="pill mono">1,558 tok/s PREFILL &middot; ZERO PYTHON SERVER</div>
      </div>
      <div class="grid">
        <div class="term">
          <div class="dots">
            <span class="d" style="background:#ef4444"></span>
            <span class="d" style="background:#f59e0b"></span>
            <span class="d" style="background:#10b981"></span>
            <span class="mono" style="margin-left:10px;color:#64748b;font-size:18px;">tools/pi-svg-harness.py</span>
          </div>
          <div class="cmd mono">$ pi --provider mlx-asm --model qwen4-35b-a3b \<br/>&nbsp;&nbsp;--thinking low --session run.jsonl -p "..."</div>
          <div class="step">
            <div class="st-h"><span style="color:#34d399">Turn 1 &middot; Initial Generation</span><span class="mono" style="color:#38bdf8">1,281 tok/s prefill</span></div>
            <div class="st-b">Valid closed &lt;svg&gt; &middot; <b>132 elements</b> &middot; <b>15 gradients</b> &middot; <b>100% canvas coverage</b> &middot; 123.7 tok/s decode (3.6% wall overhead).</div>
          </div>
          <div class="step">
            <div class="st-h"><span style="color:#fbbf24">Automated Chromium DOM Audit</span><span class="mono" style="color:#fbbf24">Headless QA</span></div>
            <div class="st-b">Renders SVG to PNG, validates XML/DOM, checks shape count, filters &amp; bounding-box coverage, feeds critique back to <code>pi --continue</code>.</div>
          </div>
          <div class="step">
            <div class="st-h"><span style="color:#f472b6">Turn 2 &middot; Multi-Turn Refinement</span><span class="mono" style="color:#38bdf8">1,558 tok/s prefill</span></div>
            <div class="st-b">14,609-token multi-turn context prefilled in <b>9.4s</b> with Engram in RAM &middot; doubled gradients (15 &rarr; <b>31</b>) &middot; 120.5 tok/s decode.</div>
          </div>
        </div>
        <div class="art-wrap">
          <img src="data:image/png;base64,{b64}"/>
          <div class="art-cap mono"><span>Cyberpunk Tokyo &middot; Generated via pi --provider mlx-asm</span><span style="color:#34d399">132 SVG shapes &middot; 100% local Q8_0</span></div>
        </div>
      </div>
    </body></html>"""
    render_html_png(html, out_png)


def make_gallery_card(out_png: pathlib.Path):
    import base64
    items = [
        ("Cyberpunk Tokyo", "Thinking · 131.0 t/s", CAP / "01-cyberpunk-tokyo__think/stage_final.png"),
        ("Tourbillon Watch", "Fast · 125.7 t/s · 164 shapes", CAP / "02-tourbillon-watch__fast/stage_final.png"),
        ("Isometric Mac Studio", "Fast · 124.9 t/s · 119 shapes", CAP / "03-mac-studio__fast/stage_final.png"),
        ("Solar System Poster", "Thinking · 115.3 t/s", CAP / "04-solar-system__think/stage_final.png"),
        ("Origami Dragon", "Thinking · 123.8 t/s · 39s", CAP / "05-origami-dragon__think/stage_final.png"),
        ("Interactive World Clock", "Thinking · 127.5 t/s · 35s", CAP / "06-html-clock__think/stage_final.png"),
    ]
    cards_html = []
    for title, sub, pth in items:
        b64 = base64.b64encode(pth.read_bytes()).decode()
        cards_html.append(f"""
        <div class="tile">
          <img src="data:image/png;base64,{b64}"/>
          <div class="tcap">
            <span class="tt">{title}</span>
            <span class="ts mono">{sub}</span>
          </div>
        </div>""")

    html = f"""<!DOCTYPE html><html><head><style>{BASE_CSS}
    body {{
      background:
        radial-gradient(900px 500px at 50% 0%, rgba(99,102,241,0.16), transparent 65%),
        #070a10;
      padding: 40px 48px; display: flex; flex-direction: column; gap: 26px;
    }}
    .hdr {{ display: flex; justify-content: space-between; align-items: baseline; }}
    .hdr h2 {{ font-size: 46px; font-weight: 800; letter-spacing: -0.03em; }}
    .hdr span {{ font-size: 22px; color: #34d399; font-weight: 700; }}
    .grid {{
      display: grid; grid-template-columns: repeat(3, 1fr); grid-template-rows: repeat(2, 1fr);
      gap: 24px; flex: 1; min-height: 0;
    }}
    .tile {{
      background: #0d121d; border: 1px solid #263147; border-radius: 18px;
      overflow: hidden; display: flex; flex-direction: column;
      box-shadow: 0 18px 40px rgba(0,0,0,0.45);
    }}
    .tile img {{ width: 100%; flex: 1; min-height: 0; object-fit: cover; background: #0b0e14; }}
    .tcap {{
      padding: 14px 18px; display: flex; justify-content: space-between; align-items: center;
      background: #111827; border-top: 1px solid #1f2937;
    }}
    .tt {{ font-size: 22px; font-weight: 700; color: #f8fafc; }}
    .ts {{ font-size: 17px; color: #38bdf8; font-weight: 600; }}
    </style></head><body>
      <div class="hdr">
        <h2>All 6 Live Presets &middot; Pure Q8_0 on M3 Ultra</h2>
        <span class="mono">ZERO CLOUD &middot; ZERO PYTHON &middot; 100% LOCAL</span>
      </div>
      <div class="grid">{''.join(cards_html)}</div>
    </body></html>"""
    render_html_png(html, out_png)


def make_end_card(out_png: pathlib.Path):
    html = f"""<!DOCTYPE html><html><head><style>{BASE_CSS}
    body {{
      background:
        radial-gradient(900px 550px at 50% 45%, rgba(99,102,241,0.22), transparent 65%),
        #070a10;
      display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 28px;
    }}
    h1 {{
      font-size: 120px; font-weight: 800; letter-spacing: -0.045em;
      background: linear-gradient(135deg, #ffffff 0%, #93c5fd 55%, #34d399 100%);
      -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    }}
    .sub {{ font-size: 34px; color: #cbd5e1; font-weight: 500; }}
    .cmd {{
      margin-top: 18px; padding: 20px 36px; border-radius: 16px;
      background: rgba(15,23,42,0.85); border: 1px solid rgba(56,189,248,0.35);
      font-size: 26px; color: #38bdf8;
    }}
    .foot {{ font-size: 22px; color: #64748b; margin-top: 12px; }}
    </style></head><body>
      <h1>mlx-asm</h1>
      <div class="sub">Qwen4-35B-A3B Pure Q8_0 &middot; DFlash2 + Engram + 500K QSA</div>
      <div class="cmd mono">pi --provider mlx-asm --model qwen4-35b-a3b</div>
      <div class="foot mono">C11 &middot; ARM64 NEON &middot; Metal &middot; Apple M3 Ultra (96 GB)</div>
    </body></html>"""
    render_html_png(html, out_png)


def make_still_clip(png: pathlib.Path, out_mp4: pathlib.Path, dur: float, fade_in: float = 0.35, fade_out: float = 0.35):
    vf = f"scale=1920:1080,format=yuv420p,fade=t=in:st=0:d={fade_in},fade=t=out:st={max(0, dur - fade_out):.2f}:d={fade_out}"
    run([
        "ffmpeg", "-y", "-loop", "1", "-t", f"{dur:.2f}", "-i", str(png),
        "-vf", vf, "-r", "30", "-c:v", "libx264", "-preset", "medium", "-crf", "17",
        "-pix_fmt", "yuv420p", str(out_mp4)
    ])


def make_split_video_clip(
    chrome_png: pathlib.Path,
    left_vid: pathlib.Path,
    right_vid: pathlib.Path,
    out_mp4: pathlib.Path,
    draw_sec: float,
    hold_sec: float = 1.8,
    realtime_tail_sec: float = 0.0,
):
    """Compose left & right real recordings inside chrome_png at (36,206) and (972,206) sized 912x513.
    Speeds up each recording so its entire generation plays smoothly in `draw_sec`, then holds the
    final completed artwork for `hold_sec` (or plays the last `realtime_tail_sec` at 1x real time)."""
    dl = probe_dur(left_vid)
    dr = probe_dur(right_vid)

    # Skip initial 0.9s page-load/select settle so action starts right away!
    sl = min(0.9, max(0.0, dl - 2.0))
    sr = min(0.9, max(0.0, dr - 2.0))

    if realtime_tail_sec > 0.0:
        # Speed up drawing phase up to (dur - realtime_tail_sec), then play tail at 1x real time!
        l_draw_in = max(1.0, dl - sl - realtime_tail_sec)
        r_draw_in = max(1.0, dr - sr - realtime_tail_sec)
        l_pts = draw_sec / l_draw_in
        r_pts = draw_sec / r_draw_in
        total = draw_sec + realtime_tail_sec
        fc = (
            f"[1:v]split=2[l1][l2];"
            f"[l1]trim=start={sl:.2f}:end={dl - realtime_tail_sec:.2f},setpts=(PTS-STARTPTS)*{l_pts:.5f},fps=30,scale=912:513:flags=lanczos[ld];"
            f"[l2]trim=start={max(0, dl - realtime_tail_sec):.2f},setpts=PTS-STARTPTS,fps=30,scale=912:513:flags=lanczos[lt];"
            f"[ld][lt]concat=n=2:v=1:a=0[lv];"
            f"[2:v]split=2[r1][r2];"
            f"[r1]trim=start={sr:.2f}:end={dr - realtime_tail_sec:.2f},setpts=(PTS-STARTPTS)*{r_pts:.5f},fps=30,scale=912:513:flags=lanczos[rd];"
            f"[r2]trim=start={max(0, dr - realtime_tail_sec):.2f},setpts=PTS-STARTPTS,fps=30,scale=912:513:flags=lanczos[rt];"
            f"[rd][rt]concat=n=2:v=1:a=0[rv];"
            f"[0:v][lv]overlay=36:206:shortest=0[tmp];"
            f"[tmp][rv]overlay=972:206:shortest=0,trim=duration={total:.2f},setpts=PTS-STARTPTS,"
            f"fade=t=in:st=0:d=0.3,fade=t=out:st={max(0, total - 0.3):.2f}:d=0.3,format=yuv420p[out]"
        )
    else:
        l_in = max(1.0, dl - sl - 1.2)
        r_in = max(1.0, dr - sr - 1.2)
        l_pts = draw_sec / l_in
        r_pts = draw_sec / r_in
        total = draw_sec + hold_sec
        fc = (
            f"[1:v]trim=start={sl:.2f}:end={max(sl+0.5, dl-1.2):.2f},setpts=(PTS-STARTPTS)*{l_pts:.5f},"
            f"fps=30,scale=912:513:flags=lanczos,tpad=stop_mode=clone:stop_duration={hold_sec+1.0:.2f}[lv];"
            f"[2:v]trim=start={sr:.2f}:end={max(sr+0.5, dr-1.2):.2f},setpts=(PTS-STARTPTS)*{r_pts:.5f},"
            f"fps=30,scale=912:513:flags=lanczos,tpad=stop_mode=clone:stop_duration={hold_sec+1.0:.2f}[rv];"
            f"[0:v][lv]overlay=36:206:shortest=0[tmp];"
            f"[tmp][rv]overlay=972:206:shortest=0,trim=duration={total:.2f},setpts=PTS-STARTPTS,"
            f"fade=t=in:st=0:d=0.3,fade=t=out:st={max(0, total - 0.3):.2f}:d=0.3,format=yuv420p[out]"
        )

    run([
        "ffmpeg", "-y",
        "-loop", "1", "-t", f"{total + 0.5:.2f}", "-i", str(chrome_png),
        "-i", str(left_vid),
        "-i", str(right_vid),
        "-filter_complex", fc,
        "-map", "[out]", "-r", "30",
        "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-pix_fmt", "yuv420p", str(out_mp4)
    ])


def main():
    print("1/4 Rendering editorial 1080p cards...", flush=True)
    make_hero_card(BUILD / "00_hero.png")
    make_split_chrome(
        BUILD / "01_cyberpunk.png",
        "01 / 06", "Cyberpunk Tokyo", "7x SPEED-UP · LIVE CAPTURE",
        "Non-Thinking (Fast)", "154.3 tok/s", "#38bdf8",
        "Thinking (Low Effort)", "131.0 tok/s · 437ch think", "#fbbf24",
        "Same prompt, same Q8_0 model: Non-Thinking burns budget on building windows, while Thinking plans first and draws glowing neon kanji, vending machine & rain puddles.",
    )
    make_split_chrome(
        BUILD / "02_solar.png",
        "02 / 06", "Solar System Poster", "10x SPEED-UP · LIVE CAPTURE",
        "Non-Thinking (Fast)", "128.6 tok/s", "#38bdf8",
        "Thinking (Low Effort)", "115.3 tok/s · 7,472 tok", "#fbbf24",
        "Thinking mode turns a minimal orbit sketch into a vintage gold-framed Latin astronomy poster (SOL, VENVS, TERRA, IVPITER, SATVRNVS) with ringed Saturn & asteroid belt.",
    )
    make_split_chrome(
        BUILD / "03_dragon.png",
        "03 / 06", "Origami Neon Dragon", "8x SPEED-UP · LIVE CAPTURE",
        "Non-Thinking (Fast)", "121.4 tok/s · 110 shapes", "#38bdf8",
        "Thinking (Low Effort)", "123.8 tok/s · 39.1s total", "#34d399",
        "Both modes shine — Thinking finishes 2x faster (39.1s vs 77.7s) with sharper origami facets, triangular plasma fire, and a glowing moon.",
    )
    make_split_chrome(
        BUILD / "04_watch_mac.png",
        "04–05 / 06", "Tourbillon Watch & Isometric Mac Studio", "11x SPEED-UP · LIVE CAPTURE",
        "Tourbillon Watch (Fast)", "125.7 tok/s · 164 shapes", "#34d399",
        "Isometric Mac Studio (Fast)", "124.9 tok/s · 119 shapes", "#38bdf8",
        "Complex mechanical & isometric scenes drawn stroke-by-stroke at 125 tok/s — brass gears, ruby jewels, brushed steel bridges, glowing GPU shaders & sunset window light.",
    )
    make_split_chrome(
        BUILD / "05_clock.png",
        "06 / 06", "Interactive HTML+CSS+JS World Clock", "7x DRAW → 1x LIVE TICK",
        "Non-Thinking (Fast)", "109.3 tok/s · 10 mini dials", "#38bdf8",
        "Thinking (Low Effort)", "127.5 tok/s · 34.8s total", "#34d399",
        "Full standalone HTML+CSS+JS app streamed live into an interactive sandbox — ending in 1x real time with smooth sweeping second hands & timezone toggles.",
    )
    make_pi_card(BUILD / "06_pi_harness.png", PI_DIR / "turn1.png")
    make_gallery_card(BUILD / "07_gallery.png")
    make_end_card(BUILD / "08_end.png")

    print("2/4 Encoding sped-up split-screen & editorial segments...", flush=True)
    segs = []

    s0 = BUILD / "seg00_hero.mp4"
    make_still_clip(BUILD / "00_hero.png", s0, 3.6)
    segs.append(s0)

    s1 = BUILD / "seg01_cyberpunk.mp4"
    make_split_video_clip(
        BUILD / "01_cyberpunk.png",
        CAP / "01-cyberpunk-tokyo__fast/recording.webm",
        CAP / "01-cyberpunk-tokyo__think/recording.webm",
        s1, draw_sec=7.2, hold_sec=2.3,
    )
    segs.append(s1)

    s2 = BUILD / "seg02_solar.mp4"
    make_split_video_clip(
        BUILD / "02_solar.png",
        CAP / "04-solar-system__fast/recording.webm",
        CAP / "04-solar-system__think/recording.webm",
        s2, draw_sec=6.8, hold_sec=2.2,
    )
    segs.append(s2)

    s3 = BUILD / "seg03_dragon.mp4"
    make_split_video_clip(
        BUILD / "03_dragon.png",
        CAP / "05-origami-dragon__fast/recording.webm",
        CAP / "05-origami-dragon__think/recording.webm",
        s3, draw_sec=6.2, hold_sec=2.0,
    )
    segs.append(s3)

    s4 = BUILD / "seg04_watch_mac.mp4"
    make_split_video_clip(
        BUILD / "04_watch_mac.png",
        CAP / "02-tourbillon-watch__fast/recording.webm",
        CAP / "03-mac-studio__fast/recording.webm",
        s4, draw_sec=6.8, hold_sec=2.0,
    )
    segs.append(s4)

    s5 = BUILD / "seg05_clock.mp4"
    make_split_video_clip(
        BUILD / "05_clock.png",
        CAP / "06-html-clock__fast/recording.webm",
        CAP / "06-html-clock__think/recording.webm",
        s5, draw_sec=5.5, realtime_tail_sec=2.4,
    )
    segs.append(s5)

    s6 = BUILD / "seg06_pi.mp4"
    make_still_clip(BUILD / "06_pi_harness.png", s6, 6.2)
    segs.append(s6)

    s7 = BUILD / "seg07_gallery.mp4"
    make_still_clip(BUILD / "07_gallery.png", s7, 4.8)
    segs.append(s7)

    s8 = BUILD / "seg08_end.mp4"
    make_still_clip(BUILD / "08_end.png", s8, 3.4)
    segs.append(s8)

    print("3/4 Concatenating final 1080p master MP4...", flush=True)
    lst = BUILD / "concat.txt"
    lst.write_text("\n".join(f"file '{s}'" for s in segs) + "\n")
    run([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(lst),
        "-c:v", "libx264", "-preset", "slow", "-crf", "20",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(OUT_MP4)
    ])

    dur = probe_dur(OUT_MP4)
    mb = OUT_MP4.stat().st_size / (1024 * 1024)
    print(f"4/4 DONE -> {OUT_MP4} ({dur:.1f}s, {mb:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
