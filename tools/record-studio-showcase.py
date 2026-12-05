#!/usr/bin/env python3
"""
Record live 1920x1080 Chromium videos of mlx-asm Studio (http://100.64.0.4:8080/)
running all 6 built-in SVG/HTML presets across Non-Thinking (fast) and Thinking (think) modes.
"""

import argparse
import json
import pathlib
import shutil
import time
from playwright.sync_api import sync_playwright

PRESETS = [
    ("01-cyberpunk-tokyo", "Cyberpunk Tokyo", "svg"),
    ("02-tourbillon-watch", "Tourbillon Watch", "svg"),
    ("03-mac-studio", "Isometric Mac Studio", "svg"),
    ("04-solar-system", "Solar System", "svg"),
    ("05-origami-dragon", "Origami Dragon", "svg"),
    ("06-html-clock", "Interactive HTML Clock", "html"),
]


def record_one(url: str, slug: str, chip_label: str, kind: str, mode: str, max_tok: int, out_dir: pathlib.Path):
    rdir = out_dir / f"{slug}__{mode}"
    rdir.mkdir(parents=True, exist_ok=True)
    tmp_vid = rdir / "_raw_vid"
    if tmp_vid.exists():
        shutil.rmtree(tmp_vid)
    tmp_vid.mkdir(parents=True, exist_ok=True)

    print(f"==> Recording {slug} [{mode}] (max_tok={max_tok})...", flush=True)
    t_start = time.time()
    stats = {"slug": slug, "label": chip_label, "kind": kind, "mode": mode}

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, executable_path="/usr/bin/chromium")
        context = browser.new_context(
            viewport={"width": 1920, "height": 1080},
            record_video_dir=str(tmp_vid),
            record_video_size={"width": 1920, "height": 1080},
        )
        page = context.new_page()
        page.goto(url, wait_until="networkidle", timeout=30000)
        page.wait_for_timeout(400)

        # Select mode and max tokens cleanly
        page.select_option("#mode-sel", mode)
        page.fill("#maxtok-in", str(max_tok))
        page.wait_for_timeout(300)

        # Click the exact preset chip
        chip = page.locator(".presets .chip", has_text=chip_label).first
        t_click = time.time()
        chip.click()

        # Wait for generation to start (#svg-stop visible) then finish (#svg-stop hidden)
        try:
            page.wait_for_selector("#svg-stop", state="visible", timeout=10000)
        except Exception:
            pass

        # Poll until #svg-stop is hidden (up to 150s)
        deadline = time.time() + 150
        while time.time() < deadline:
            vis = page.locator("#svg-stop").is_visible()
            if not vis:
                break
            page.wait_for_timeout(250)

        gen_wall = time.time() - t_click

        # Hold briefly so completed SVG / live ticking HTML clock is clearly visible
        hold_ms = 2600 if kind == "html" else 1600
        page.wait_for_timeout(hold_ms)

        # Scrape real HUD stats & DOM content
        scraped = page.evaluate("""() => {
            const dec = document.getElementById('hud-dec')?.textContent || '';
            const pre = document.getElementById('hud-pre')?.textContent || '';
            const tok = document.getElementById('hud-tok')?.textContent || '';
            const status = document.getElementById('svg-status')?.textContent || '';
            const badge = document.getElementById('render-mode-badge')?.textContent || '';
            const think = document.getElementById('svg-think')?.textContent || '';
            const code = document.getElementById('svg-code')?.textContent || '';
            const svgEl = document.querySelector('#svg-live svg');
            const svgShapes = svgEl ? svgEl.querySelectorAll('path,circle,ellipse,rect,polygon,polyline,line,text').length : 0;
            return {
                dec, pre, tok, status, badge,
                think_chars: think.length,
                code_chars: code.length,
                svg_shapes: svgShapes,
                has_svg_close: /<\\/svg>/i.test(code),
                has_html_close: /<\\/html>/i.test(code),
            };
        }""")
        stats.update(scraped)
        stats["gen_wall_sec"] = round(gen_wall, 2)
        stats["total_sec"] = round(time.time() - t_start, 2)

        # Save full studio screenshot + crisp stage-only artwork screenshot
        page.screenshot(path=str(rdir / "studio_final.png"))
        stage = page.locator("#svg-stage")
        stage.screenshot(path=str(rdir / "stage_final.png"))

        # Also save raw code
        raw_code = page.locator("#svg-code").text_content() or ""
        (rdir / ("artwork.html" if kind == "html" else "artwork.svg.txt")).write_text(raw_code)

        vid_path = page.video.path()
        context.close()
        browser.close()

    # Move recorded webm to stable path
    final_webm = rdir / "recording.webm"
    if vid_path and pathlib.Path(vid_path).exists():
        shutil.move(vid_path, final_webm)
    shutil.rmtree(tmp_vid, ignore_errors=True)
    stats["video"] = str(final_webm)
    (rdir / "meta.json").write_text(json.dumps(stats, indent=2) + "\n")

    print(
        f"    done in {gen_wall:.1f}s | Dec={stats['dec']} t/s Pre={stats['pre']} t/s Tok={stats['tok']} "
        f"| think={stats['think_chars']}ch code={stats['code_chars']}ch shapes={stats['svg_shapes']} badge={stats['badge']}",
        flush=True,
    )
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://100.64.0.4:8080/")
    ap.add_argument("--out", default="/home/vasanth/video-work/mlx-asm-showcase/captures")
    ap.add_argument("--modes", default="fast,think")
    ap.add_argument("--only", default="all", help="Comma-separated slugs or 'all'")
    ap.add_argument("--max-tok", type=int, default=6144)
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    only = None if args.only == "all" else {s.strip() for s in args.only.split(",")}

    results = []
    for slug, label, kind in PRESETS:
        if only and slug not in only:
            continue
        for mode in modes:
            res = record_one(args.url, slug, label, kind, mode, args.max_tok, out_dir)
            results.append(res)

    (out_dir / "manifest.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nAll {len(results)} recordings saved to {out_dir}")


if __name__ == "__main__":
    main()
