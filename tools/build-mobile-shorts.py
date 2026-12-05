#!/usr/bin/env python3
"""
Assemble a clean, warm-white Apple/Anthropic 9:16 Mobile Shorts video (1080x1920 @ 30fps)
showing ALL 6 presets one by one, paired: No Thinking -> Max Thinking (xhigh), sped up cleanly.
"""

import json
import pathlib
import subprocess
from playwright.sync_api import sync_playwright

WORK = pathlib.Path("/home/vasanth/video-work/mlx-asm-shorts")
CAP = WORK / "captures"
BUILD = WORK / "build"
BUILD.mkdir(parents=True, exist_ok=True)
OUT_MP4 = WORK / "mlx-asm-shorts-white-1080x1920.mp4"


def run(cmd):
    subprocess.run(cmd, check=True)


def probe_dur(path: pathlib.Path) -> float:
    return float(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(path)
    ], text=True).strip())


FONTS_CSS = """
@font-face { font-family: 'Newsreader'; src: url('file:///home/vasanth/projects/personalbrand/video-style/theme/fonts/Newsreader.ttf') format('truetype'); font-weight: 100 900; font-style: normal; }
@font-face { font-family: 'Newsreader'; src: url('file:///home/vasanth/projects/personalbrand/video-style/theme/fonts/Newsreader-Italic.ttf') format('truetype'); font-weight: 100 900; font-style: italic; }
@font-face { font-family: 'Inter'; src: url('file:///home/vasanth/projects/personalbrand/video-style/theme/fonts/Inter.ttf') format('truetype'); font-weight: 100 900; }
* { box-sizing: border-box; margin: 0; padding: 0; }
html, body {
  width: 1080px; height: 1920px; overflow: hidden;
  background: #F4EFE6; color: #1C1B19;
  font-family: 'Inter', -apple-system, sans-serif;
  -webkit-font-smoothing: antialiased;
}
"""


def render_png(html: str, out_png: pathlib.Path, transparent: bool = False):
    with sync_playwright() as p:
        b = p.chromium.launch(headless=True, executable_path="/usr/bin/chromium")
        page = b.new_page(viewport={"width": 1080, "height": 1920})
        page.set_content(html, wait_until="load")
        page.wait_for_timeout(120)
        page.screenshot(path=str(out_png), omit_background=transparent)
        b.close()


def make_opener(out_png: pathlib.Path):
    html = f"""<!DOCTYPE html><html><head><style>{FONTS_CSS}
    body {{ display:flex; flex-direction:column; align-items:center; justify-content:center; padding:88px; text-align:center; gap:34px; }}
    .eyebrow {{ font-size:22px; font-weight:600; letter-spacing:0.16em; text-transform:uppercase; color:#B4532F; }}
    h1 {{ font-family:'Newsreader',Georgia,serif; font-size:112px; font-weight:500; line-height:0.98; letter-spacing:-0.025em; color:#1C1B19; }}
    h1 em {{ font-style:italic; color:#B4532F; font-weight:400; }}
    .sub {{ font-size:32px; color:#4A463F; font-weight:450; }}
    .pills {{ display:flex; gap:18px; margin-top:18px; }}
    .p {{ padding:14px 28px; border-radius:999px; background:#FCFAF6; border:1px solid rgba(28,27,25,0.1); font-size:24px; font-weight:600; color:#1C1B19; box-shadow:0 10px 26px rgba(70,50,30,0.09); }}
    .p.clay {{ background:#F6DED2; color:#B4532F; border-color:rgba(180,83,47,0.25); }}
    </style></head><body>
      <div class="eyebrow">Qwen4-35B-A3B &middot; Pure Q8_0</div>
      <h1>No Thinking<br/><em>vs</em><br/>Max Thinking</h1>
      <div class="sub">6 live tests on Apple M3 Ultra</div>
      <div class="pills">
        <div class="p">mlx-asm</div>
        <div class="p clay">Zero Python</div>
      </div>
    </body></html>"""
    render_png(html, out_png)


def make_closer(out_png: pathlib.Path):
    html = f"""<!DOCTYPE html><html><head><style>{FONTS_CSS}
    body {{ display:flex; flex-direction:column; align-items:center; justify-content:center; padding:88px; text-align:center; gap:28px; }}
    .eyebrow {{ font-size:22px; font-weight:600; letter-spacing:0.16em; text-transform:uppercase; color:#B4532F; }}
    h1 {{ font-family:'Newsreader',Georgia,serif; font-size:128px; font-weight:500; line-height:0.98; letter-spacing:-0.03em; color:#1C1B19; }}
    .sub {{ font-size:30px; color:#4A463F; line-height:1.45; }}
    .rule {{ width:96px; height:3px; background:#D97757; border-radius:2px; margin:8px 0; }}
    </style></head><body>
      <div class="eyebrow">100% Local &middot; Pure Q8_0</div>
      <h1>mlx-asm</h1>
      <div class="rule"></div>
      <div class="sub">C11 &middot; ARM64 NEON &middot; Metal<br/>Apple M3 Ultra</div>
    </body></html>"""
    render_png(html, out_png)


def make_speed_badge(label: str, out_png: pathlib.Path, is_live: bool = False):
    bg = "#F6DED2" if is_live else "rgba(252,250,246,0.92)"
    fg = "#B4532F" if is_live else "#4A463F"
    bd = "rgba(180,83,47,0.3)" if is_live else "rgba(28,27,25,0.12)"
    html = f"""<!DOCTYPE html><html><head><style>
    @font-face {{ font-family: 'Inter'; src: url('file:///home/vasanth/projects/personalbrand/video-style/theme/fonts/Inter.ttf') format('truetype'); font-weight: 100 900; }}
    * {{ box-sizing:border-box; margin:0; padding:0; }}
    html,body {{ width:1080px; height:1920px; background:transparent; overflow:hidden; font-family:'Inter',sans-serif; }}
    .sp {{
      position:absolute; right:78px; top:298px;
      padding:10px 20px; border-radius:999px;
      background:{bg}; color:{fg}; border:1px solid {bd};
      font-size:21px; font-weight:650; letter-spacing:0.03em;
      box-shadow:0 8px 20px rgba(70,50,30,0.10);
    }}
    </style></head><body><div class="sp">{label}</div></body></html>"""
    render_png(html, out_png, transparent=True)


def make_still_clip(png: pathlib.Path, out_mp4: pathlib.Path, dur: float):
    vf = f"scale=1080:1920,format=yuv420p,fade=t=in:st=0:d=0.22:color=#F4EFE6,fade=t=out:st={max(0, dur - 0.22):.2f}:d=0.22:color=#F4EFE6"
    run([
        "ffmpeg", "-y", "-loop", "1", "-t", f"{dur:.2f}", "-i", str(png),
        "-vf", vf, "-r", "30", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-pix_fmt", "yuv420p", str(out_mp4)
    ])


def encode_capture_clip(
    slug: str,
    mode: str,
    out_mp4: pathlib.Path,
    think_out_sec: float,
    draw_out_sec: float,
    hold_sec: float,
    realtime_tail_sec: float = 0.0,
):
    rdir = CAP / f"{slug}__{mode}"
    vid = rdir / "recording.webm"
    meta = json.loads((rdir / "meta.json").read_text())
    dur = probe_dur(vid)

    # Trim initial 0.45s load settle
    t_start = min(0.45, max(0.0, dur - 1.5))
    hold_in = 2.4 if realtime_tail_sec > 0 else 1.4
    t_end_gen = max(t_start + 0.5, dur - hold_in)
    c_start = float(meta.get("contentStartSec") or 0.0)
    has_think_phase = (mode == "max_think" and meta.get("thinkToks", 0) > 100)
    has_draw_phase = (meta.get("contentToks", 0) > 10)

    parts = []
    if has_think_phase and has_draw_phase and c_start > t_start + 1.0 and c_start < t_end_gen - 0.5:
        # Phase 1: fast-forward thinking; Phase 2: sped-up live drawing; Phase 3: hold / live tail
        think_in = c_start - t_start
        draw_in = t_end_gen - c_start
        s_th = think_in / think_out_sec
        s_dr = draw_in / draw_out_sec
        b_th = BUILD / f"badge_{slug}_{mode}_th.png"
        b_dr = BUILD / f"badge_{slug}_{mode}_dr.png"
        make_speed_badge(f"{max(1, round(s_th))}x fast-forward", b_th)
        make_speed_badge(f"{max(1, round(s_dr))}x speed", b_dr)

        # Build phase 1 + phase 2 + phase 3
        p1 = BUILD / f"{slug}_{mode}_p1.mp4"
        p2 = BUILD / f"{slug}_{mode}_p2.mp4"
        p3 = BUILD / f"{slug}_{mode}_p3.mp4"

        run([
            "ffmpeg", "-y", "-i", str(vid), "-i", str(b_th),
            "-filter_complex",
            f"[0:v]trim=start={t_start:.2f}:end={c_start:.2f},setpts=(PTS-STARTPTS)*{think_out_sec/think_in:.6f},fps=30,scale=1080:1920[v];"
            f"[v][1:v]overlay=0:0,fade=t=in:st=0:d=0.2:color=#F4EFE6,format=yuv420p[out]",
            "-map", "[out]", "-r", "30", "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", str(p1)
        ])
        run([
            "ffmpeg", "-y", "-i", str(vid), "-i", str(b_dr),
            "-filter_complex",
            f"[0:v]trim=start={c_start:.2f}:end={t_end_gen:.2f},setpts=(PTS-STARTPTS)*{draw_out_sec/draw_in:.6f},fps=30,scale=1080:1920[v];"
            f"[v][1:v]overlay=0:0,format=yuv420p[out]",
            "-map", "[out]", "-r", "30", "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", str(p2)
        ])
        parts.extend([p1, p2])
    else:
        # Single sped-up phase (either No Thinking drawing OR Max Thinking that hit max_tokens inside <think>)
        span_in = max(0.5, t_end_gen - t_start)
        out_s = draw_out_sec if has_draw_phase else think_out_sec
        spd = span_in / out_s
        b_sp = BUILD / f"badge_{slug}_{mode}_sp.png"
        make_speed_badge(f"{max(1, round(spd))}x speed", b_sp)
        p1 = BUILD / f"{slug}_{mode}_p1.mp4"
        run([
            "ffmpeg", "-y", "-i", str(vid), "-i", str(b_sp),
            "-filter_complex",
            f"[0:v]trim=start={t_start:.2f}:end={t_end_gen:.2f},setpts=(PTS-STARTPTS)*{out_s/span_in:.6f},fps=30,scale=1080:1920[v];"
            f"[v][1:v]overlay=0:0,fade=t=in:st=0:d=0.2:color=#F4EFE6,format=yuv420p[out]",
            "-map", "[out]", "-r", "30", "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", str(p1)
        ])
        parts.append(p1)

    # Tail: either 1x real-time live tick (for Interactive World Clock) or crisp final hold
    p_tail = BUILD / f"{slug}_{mode}_tail.mp4"
    if realtime_tail_sec > 0.0:
        b_live = BUILD / f"badge_{slug}_{mode}_live.png"
        make_speed_badge("1x LIVE", b_live, is_live=True)
        run([
            "ffmpeg", "-y", "-i", str(vid), "-i", str(b_live),
            "-filter_complex",
            f"[0:v]trim=start={max(0, dur - realtime_tail_sec):.2f},setpts=PTS-STARTPTS,fps=30,scale=1080:1920[v];"
            f"[v][1:v]overlay=0:0,fade=t=out:st={max(0, realtime_tail_sec - 0.22):.2f}:d=0.22:color=#F4EFE6,format=yuv420p[out]",
            "-map", "[out]", "-r", "30", "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", str(p_tail)
        ])
    else:
        final_png = rdir / "final.png"
        vf = f"scale=1080:1920,format=yuv420p,fade=t=out:st={max(0, hold_sec - 0.22):.2f}:d=0.22:color=#F4EFE6"
        run([
            "ffmpeg", "-y", "-loop", "1", "-t", f"{hold_sec:.2f}", "-i", str(final_png),
            "-vf", vf, "-r", "30", "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", str(p_tail)
        ])
    parts.append(p_tail)

    cl = BUILD / f"concat_{slug}_{mode}.txt"
    cl.write_text("\n".join(f"file '{p}'" for p in parts) + "\n")
    run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(cl), "-c", "copy", str(out_mp4)])


def main():
    print("1/3 Rendering opener & closer cards...", flush=True)
    make_opener(BUILD / "00_opener.png")
    make_closer(BUILD / "99_closer.png")

    segs = []
    s_open = BUILD / "seg_00_opener.mp4"
    make_still_clip(BUILD / "00_opener.png", s_open, 2.6)
    segs.append(s_open)

    # All 6 presets, strictly one by one: No Thinking -> Max Thinking (xhigh)
    plan = [
        # (slug, mode, think_out_s, draw_out_s, hold_s, realtime_tail_s)
        ("01-cyberpunk-tokyo", "no_think",  0.0, 3.2, 1.3, 0.0),
        ("01-cyberpunk-tokyo", "max_think", 1.2, 3.6, 1.6, 0.0),

        ("02-tourbillon-watch", "no_think",  0.0, 3.0, 1.3, 0.0),
        ("02-tourbillon-watch", "max_think", 1.8, 1.2, 1.2, 0.0),

        ("03-mac-studio", "no_think",  0.0, 3.2, 1.3, 0.0),
        ("03-mac-studio", "max_think", 2.2, 0.0, 1.2, 0.0),

        ("04-solar-system", "no_think",  0.0, 3.2, 1.3, 0.0),
        ("04-solar-system", "max_think", 2.2, 0.0, 1.2, 0.0),

        ("05-origami-dragon", "no_think",  0.0, 3.2, 1.3, 0.0),
        ("05-origami-dragon", "max_think", 1.5, 3.6, 1.6, 0.0),

        ("06-html-clock", "no_think",  0.0, 2.8, 0.0, 1.8),
        ("06-html-clock", "max_think", 1.0, 2.8, 0.0, 2.0),
    ]

    print("2/3 Encoding all 12 paired one-by-one Shorts clips...", flush=True)
    for idx, (slug, mode, th_s, dr_s, hd_s, rt_s) in enumerate(plan, 1):
        out_seg = BUILD / f"seg_{idx:02d}_{slug}_{mode}.mp4"
        encode_capture_clip(slug, mode, out_seg, th_s, dr_s, hd_s, rt_s)
        segs.append(out_seg)

    s_close = BUILD / "seg_99_closer.mp4"
    make_still_clip(BUILD / "99_closer.png", s_close, 2.6)
    segs.append(s_close)

    print("3/3 Concatenating final 1080x1920 vertical Shorts MP4...", flush=True)
    lst = BUILD / "concat_all.txt"
    lst.write_text("\n".join(f"file '{s}'" for s in segs) + "\n")
    run([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(lst),
        "-c:v", "libx264", "-preset", "slow", "-crf", "20",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(OUT_MP4)
    ])
    dur = probe_dur(OUT_MP4)
    mb = OUT_MP4.stat().st_size / (1024 * 1024)
    print(f"DONE -> {OUT_MP4} ({dur:.1f}s, {mb:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
