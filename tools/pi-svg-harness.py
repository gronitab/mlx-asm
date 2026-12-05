#!/usr/bin/env python3
"""
Multi-turn `pi` Agent SVG/HTML Refinement Harness for mlx-asm (Qwen4-35B-A3B Q8_0).

Runs `pi --provider mlx-asm --model qwen4-35b-a3b` across multiple turns using a
persistent session (benefiting from mlx-asm's KV/GDN prefix cache on turns 2+),
renders each turn in headless Chromium, audits SVG/DOM structure & bounding-box
coverage, and feeds concrete visual critique back into the next turn.

Usage:
  python3 tools/pi-svg-harness.py --preset cyberpunk-tokyo --thinking low --turns 2
  python3 tools/pi-svg-harness.py --preset all --thinking low --turns 2
  python3 tools/pi-svg-harness.py --prompt "A vintage espresso machine cutaway" --turns 2
"""

import argparse
import json
import os
import pathlib
import re
import subprocess
import sys
import time
from typing import Dict, Any, Optional, Tuple

PRESETS = {
    "cyberpunk-tokyo": {
        "title": "Cyberpunk Tokyo",
        "kind": "svg",
        "prompt": (
            "A richly detailed cyberpunk Tokyo street at night with neon kanji signs, "
            "wet reflective rain puddles, glowing vending machine, and flying cars in the purple mist"
        ),
    },
    "tourbillon-watch": {
        "title": "Tourbillon Watch",
        "kind": "svg",
        "prompt": (
            "A detailed cutaway illustration of a luxury mechanical tourbillon watch movement "
            "with interlocking brass gears, ruby jewels, balance wheel, and brushed steel bridges"
        ),
    },
    "mac-studio": {
        "title": "Isometric Mac Studio",
        "kind": "svg",
        "prompt": (
            "An ornate isometric Apple Mac Studio desk setup with Studio Display showing glowing GPU shaders, "
            "coffee mug, succulent plant, and warm sunset window light"
        ),
    },
    "solar-system": {
        "title": "Solar System",
        "kind": "svg",
        "prompt": (
            "A vibrant vintage astronomy poster of the solar system with sun corona, ringed Saturn, "
            "asteroid belt, elliptical orbits, and starfield"
        ),
    },
    "origami-dragon": {
        "title": "Origami Dragon",
        "kind": "svg",
        "prompt": (
            "A geometric origami neon dragon breathing plasma fire over dark mountain peaks "
            "with dramatic gradients"
        ),
    },
    "html-clock": {
        "title": "Interactive HTML Clock",
        "kind": "html",
        "prompt": (
            "A full standalone HTML+CSS+JS interactive analog and digital world clock with smooth "
            "sweeping second hand, glowing dark dial, and timezone toggles"
        ),
    },
}

SVG_SYSTEM_PROMPT = (
    "You are an award-winning vector illustrator and frontend artist. "
    "Output ONE complete, self-contained, valid <svg xmlns=\"http://www.w3.org/2000/svg\" "
    "viewBox=\"0 0 1200 800\">...</svg> illustration with rich layered gradients, subtle glow filters, "
    "depth, reflections, and clean geometry. Make sure the artwork fills the 1200x800 canvas cleanly "
    "and ALWAYS closes </svg>. Output ONLY the SVG code inside a single ```svg block."
)

HTML_SYSTEM_PROMPT = (
    "You are an award-winning creative frontend engineer. "
    "Output ONE complete, self-contained HTML5 document (<!DOCTYPE html>...) with embedded CSS and JS "
    "that renders beautifully at 1200x800 on a dark obsidian background with smooth animation and clean typography. "
    "Output ONLY the HTML inside a single ```html block."
)


def extract_artifact(text: str, kind: str) -> Tuple[Optional[str], bool]:
    if kind == "html":
        m = re.search(r"```html\s*([\s\S]*?)```", text, re.I)
        if m:
            doc = m.group(1).strip()
            return doc, ("</html>" in doc.lower())
        m = re.search(r"(<!doctype\s+html[\s\S]*?</html>|<html\b[\s\S]*?</html>)", text, re.I)
        if m:
            return m.group(1).strip(), True
        m = re.search(r"(<!doctype\s+html[\s\S]*|<html\b[\s\S]*)", text, re.I)
        if m:
            return m.group(1).strip(), False
        return None, False

    m = re.search(r"<svg\b[\s\S]*?</svg>", text, re.I)
    if m:
        return m.group(0).strip(), True
    m = re.search(r"<svg\b[\s\S]*", text, re.I)
    if m:
        return m.group(0).strip() + "\n</svg>", False
    return None, False


def render_and_audit(code: str, kind: str, png_path: pathlib.Path) -> Dict[str, Any]:
    from playwright.sync_api import sync_playwright

    metrics: Dict[str, Any] = {
        "kind": kind,
        "chars": len(code),
        "valid": False,
        "elements": 0,
        "gradients": 0,
        "filters": 0,
        "coverage_pct": 0.0,
        "errors": [],
    }
    html_wrap = (
        code
        if kind == "html"
        else f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>
html,body{{margin:0;width:1200px;height:800px;background:#0b0e14;display:flex;align-items:center;justify-content:center;overflow:hidden;}}
svg{{width:1200px;height:800px;display:block;}}
</style></head><body>{code}</body></html>"""
    )

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, executable_path="/usr/bin/chromium")
        page = browser.new_page(viewport={"width": 1200, "height": 800})
        page_errors = []
        page.on("pageerror", lambda err: page_errors.append(str(err)))
        page.set_content(html_wrap, wait_until="load")
        page.wait_for_timeout(350)

        if kind == "svg":
            audit = page.evaluate("""() => {
                const svg = document.querySelector('svg');
                if (!svg) return { ok: false, err: 'No <svg> root found' };
                const parser = new DOMParser();
                const doc = parser.parseFromString(svg.outerHTML, 'image/svg+xml');
                const pe = doc.querySelector('parsererror');
                const shapes = svg.querySelectorAll('path,circle,ellipse,rect,polygon,polyline,line,text');
                const grads = svg.querySelectorAll('linearGradient,radialGradient');
                const filters = svg.querySelectorAll('filter');
                let cov = 0;
                try {
                    const bb = svg.getBBox();
                    const vb = svg.viewBox && svg.viewBox.baseVal;
                    const vw = (vb && vb.width) ? vb.width : 1200;
                    const vh = (vb && vb.height) ? vb.height : 800;
                    cov = Math.min(100, Math.round((bb.width * bb.height) / (vw * vh) * 1000) / 10);
                } catch (e) {}
                return {
                    ok: !pe && shapes.length > 0,
                    parseError: pe ? pe.textContent.slice(0, 200) : null,
                    elements: shapes.length,
                    gradients: grads.length,
                    filters: filters.length,
                    viewBox: svg.getAttribute('viewBox') || '',
                    coverage_pct: cov
                };
            }""")
            metrics["valid"] = bool(audit.get("ok"))
            metrics["elements"] = int(audit.get("elements", 0))
            metrics["gradients"] = int(audit.get("gradients", 0))
            metrics["filters"] = int(audit.get("filters", 0))
            metrics["viewBox"] = audit.get("viewBox", "")
            metrics["coverage_pct"] = float(audit.get("coverage_pct", 0.0))
            if audit.get("parseError"):
                metrics["errors"].append(audit["parseError"])
        else:
            audit = page.evaluate("""() => {
                const all = document.querySelectorAll('*').length;
                const canvas = document.querySelectorAll('canvas,svg').length;
                const btns = document.querySelectorAll('button,select').length;
                return { ok: all > 10, elements: all, canvas, btns };
            }""")
            metrics["valid"] = bool(audit.get("ok")) and len(page_errors) == 0
            metrics["elements"] = int(audit.get("elements", 0))
            metrics["coverage_pct"] = 100.0 if metrics["valid"] else 0.0

        if page_errors:
            metrics["errors"].extend(page_errors)

        page.screenshot(path=str(png_path))
        browser.close()

    return metrics


def run_pi_turn(
    prompt: str,
    system_prompt: str,
    session_path: pathlib.Path,
    thinking: str,
    is_continue: bool,
    provider: str = "mlx-asm",
    model: str = "qwen4-35b-a3b",
) -> Tuple[str, float, int]:
    cmd = [
        "pi",
        "--provider", provider,
        "--model", model,
        "--no-tools",
        "--thinking", thinking,
        "--session", str(session_path),
    ]
    if is_continue:
        cmd.append("--continue")
    else:
        cmd.extend(["--system-prompt", system_prompt])
    cmd.extend(["-p", prompt])

    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    dt = time.time() - t0
    out = proc.stdout.strip()
    if proc.returncode != 0 and not out:
        out = proc.stderr.strip()
    return out, dt, proc.returncode


def build_refinement_prompt(kind: str, audit: Dict[str, Any], closed: bool) -> str:
    issues = []
    if not closed:
        issues.append("The previous output was truncated before the closing tag; make it concise enough to close cleanly.")
    if audit.get("errors"):
        issues.append("Fix these XML/DOM errors: " + "; ".join(audit["errors"]))
    if kind == "svg":
        if audit.get("elements", 0) < 40:
            issues.append(f"Only {audit.get('elements', 0)} SVG primitives were rendered; add richer layered foreground/midground details, highlights, and depth.")
        if audit.get("gradients", 0) < 4:
            issues.append("Add richer atmospheric linearGradient/radialGradient lighting and reflections.")
        if audit.get("filters", 0) < 1:
            issues.append("Add subtle feGaussianBlur glow/shadow filters for depth and realism.")
        if audit.get("coverage_pct", 0) < 75:
            issues.append(f"Artwork bounding box only covers {audit.get('coverage_pct', 0)}% of the viewBox; balance the composition across the full 1200x800 frame.")
        critique = " ".join(issues) if issues else (
            f"The initial render succeeded ({audit.get('elements')} elements, {audit.get('gradients')} gradients, "
            f"{audit.get('coverage_pct')}% canvas coverage). Elevate it to gallery quality: sharpen focal contrast, "
            "add atmospheric lighting/reflections, refine intricate secondary details, and ensure clean layered hierarchy."
        )
        return (
            f"Visual & DOM audit of Turn 1:\n{critique}\n\n"
            "Refine the artwork now and output the improved complete standalone <svg viewBox=\"0 0 1200 800\">...</svg> "
            "inside a single ```svg block."
        )
    else:
        critique = " ".join(issues) if issues else (
            "The initial interactive page rendered cleanly. Elevate its visual polish: refine dial typography, "
            "add subtle metallic bezel glow, smooth 60fps requestAnimationFrame sweep, and crisp active timezone pill indicators."
        )
        return (
            f"DOM & Visual audit of Turn 1:\n{critique}\n\n"
            "Output the improved complete standalone HTML5 document inside a single ```html block."
        )


def run_sample(name: str, spec: Dict[str, str], out_dir: pathlib.Path, thinking: str, turns: int) -> Dict[str, Any]:
    sdir = out_dir / name
    sdir.mkdir(parents=True, exist_ok=True)
    session_path = sdir / f"pi-session-{thinking}.jsonl"
    if session_path.exists():
        session_path.unlink()

    kind = spec["kind"]
    sys_prompt = HTML_SYSTEM_PROMPT if kind == "html" else SVG_SYSTEM_PROMPT
    turn_results = []
    cur_prompt = f"Create: {spec['prompt']}"

    print(f"\n[{spec['title']}] thinking={thinking} turns={turns}")
    for t in range(1, turns + 1):
        print(f"  Turn {t}/{turns}: calling pi (--provider mlx-asm, --thinking {thinking})...", flush=True)
        raw, dt, rc = run_pi_turn(cur_prompt, sys_prompt, session_path, thinking, is_continue=(t > 1))
        (sdir / f"turn{t}_raw.txt").write_text(raw)

        code, closed = extract_artifact(raw, kind)
        ext = "html" if kind == "html" else "svg"
        if code:
            (sdir / f"turn{t}.{ext}").write_text(code)
            png_path = sdir / f"turn{t}.png"
            audit = render_and_audit(code, kind, png_path)
            audit["closed"] = closed
            audit["elapsed_sec"] = round(dt, 2)
            audit["rc"] = rc
        else:
            audit = {"valid": False, "closed": False, "elapsed_sec": round(dt, 2), "rc": rc, "errors": ["No SVG/HTML extracted"]}

        turn_results.append({"turn": t, **audit})
        print(
            f"  Turn {t} done in {dt:.1f}s | valid={audit.get('valid')} closed={audit.get('closed')} "
            f"elems={audit.get('elements', 0)} grads={audit.get('gradients', 0)} "
            f"cov={audit.get('coverage_pct', 0)}%",
            flush=True,
        )
        if t < turns:
            cur_prompt = build_refinement_prompt(kind, audit, closed)

    report = {"name": name, "title": spec["title"], "thinking": thinking, "turns": turn_results}
    (sdir / f"report-{thinking}.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    ap = argparse.ArgumentParser(description="Multi-turn pi SVG/HTML refinement harness for mlx-asm")
    ap.add_argument("--preset", default="cyberpunk-tokyo", help="Preset name or 'all'")
    ap.add_argument("--prompt", default=None, help="Custom prompt (overrides --preset)")
    ap.add_argument("--kind", default="svg", choices=["svg", "html"])
    ap.add_argument("--thinking", default="low", choices=["off", "low", "high"])
    ap.add_argument("--turns", type=int, default=2)
    ap.add_argument("--out", default="bench/pi-svg-runs")
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    reports = []
    if args.prompt:
        reports.append(run_sample("custom", {"title": "Custom", "kind": args.kind, "prompt": args.prompt}, out_dir, args.thinking, args.turns))
    elif args.preset == "all":
        for k, spec in PRESETS.items():
            reports.append(run_sample(k, spec, out_dir, args.thinking, args.turns))
    else:
        if args.preset not in PRESETS:
            print(f"Unknown preset '{args.preset}'. Choose from: {', '.join(PRESETS.keys())}, all", file=sys.stderr)
            sys.exit(1)
        reports.append(run_sample(args.preset, PRESETS[args.preset], out_dir, args.thinking, args.turns))

    summary_path = out_dir / f"summary-{args.thinking}.json"
    summary_path.write_text(json.dumps(reports, indent=2) + "\n")
    print(f"\nSaved summary -> {summary_path}")


if __name__ == "__main__":
    main()
