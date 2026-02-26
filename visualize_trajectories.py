#!/usr/bin/env python3
"""
Visualize web browsing trajectories as HTML files.

Usage:
    python visualize_trajectories.py <traj_root_dir>
    python visualize_trajectories.py <traj_root_dir> --output-dir <output_dir>
    python visualize_trajectories.py <traj_root_dir> --subdir Amazon--21  # single subdir
"""

import argparse
import base64
import json
import os
import re
from pathlib import Path

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{title}</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; background: #0f1117; color: #e2e8f0; }}
  header {{ background: #1a1d2e; border-bottom: 1px solid #2d3148; padding: 16px 24px; position: sticky; top: 0; z-index: 100; }}
  header h1 {{ font-size: 1.1rem; font-weight: 600; color: #a78bfa; }}
  header .meta {{ font-size: 0.8rem; color: #64748b; margin-top: 4px; }}
  .goal-bar {{ background: #1e2235; border-left: 3px solid #6366f1; margin: 20px 24px; padding: 12px 16px; border-radius: 0 8px 8px 0; }}
  .goal-bar .label {{ font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.08em; color: #6366f1; margin-bottom: 4px; }}
  .goal-bar .text {{ font-size: 0.95rem; color: #c4c9e2; line-height: 1.5; }}
  .final-answer {{ background: #1a2e1a; border-left: 3px solid #22c55e; margin: 0 24px 20px; padding: 12px 16px; border-radius: 0 8px 8px 0; }}
  .final-answer .label {{ font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.08em; color: #22c55e; margin-bottom: 4px; }}
  .final-answer .text {{ font-size: 0.9rem; color: #c4c9e2; line-height: 1.5; }}
  .steps {{ padding: 0 24px 40px; display: flex; flex-direction: column; gap: 16px; }}
  .step {{ background: #1a1d2e; border: 1px solid #2d3148; border-radius: 12px; overflow: hidden; display: grid; grid-template-columns: 1fr 1fr; }}
  .step:hover {{ border-color: #4f46e5; }}
  .step-left {{ padding: 20px; border-right: 1px solid #2d3148; display: flex; flex-direction: column; gap: 12px; }}
  .step-num {{ font-size: 0.7rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.1em; color: #4f46e5; }}
  .url-badge {{ font-size: 0.75rem; background: #12151f; border: 1px solid #2d3148; border-radius: 4px; padding: 4px 8px; color: #94a3b8; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
  .thought {{ background: #12151f; border-radius: 8px; padding: 12px; font-size: 0.85rem; color: #94a3b8; line-height: 1.6; flex: 1; }}
  .thought .label {{ font-size: 0.7rem; color: #6366f1; font-weight: 600; margin-bottom: 6px; }}
  .action-box {{ background: #0a1628; border: 1px solid #1e3a5f; border-radius: 8px; padding: 10px 12px; }}
  .action-box .label {{ font-size: 0.7rem; color: #38bdf8; font-weight: 600; margin-bottom: 4px; }}
  .action-box code {{ font-family: 'SF Mono', 'Fira Code', monospace; font-size: 0.78rem; color: #7dd3fc; word-break: break-all; }}
  .action-name {{ display: inline-block; font-size: 0.7rem; font-weight: 700; padding: 2px 8px; border-radius: 4px; margin-bottom: 6px; }}
  .action-name.click {{ background: #1e3a5f; color: #60a5fa; }}
  .action-name.type {{ background: #1e3a1e; color: #4ade80; }}
  .action-name.scroll {{ background: #2d1e3a; color: #c084fc; }}
  .action-name.key {{ background: #3a2d1e; color: #fb923c; }}
  .action-name.other {{ background: #2d2d1e; color: #fbbf24; }}
  .error-box {{ background: #2d1a1a; border: 1px solid #7f1d1d; border-radius: 8px; padding: 10px 12px; font-size: 0.8rem; color: #f87171; }}
  .step-right {{ position: relative; background: #12151f; min-height: 300px; }}
  .step-right img {{ width: 100%; height: 100%; object-fit: contain; display: block; cursor: zoom-in; }}
  .no-img {{ display: flex; align-items: center; justify-content: center; height: 100%; color: #374151; font-size: 0.85rem; }}
  /* Lightbox */
  .lb {{ display: none; position: fixed; inset: 0; background: rgba(0,0,0,0.92); z-index: 999; align-items: center; justify-content: center; }}
  .lb.open {{ display: flex; }}
  .lb img {{ max-width: 95vw; max-height: 95vh; object-fit: contain; border-radius: 8px; }}
  .lb-close {{ position: fixed; top: 16px; right: 24px; font-size: 2rem; cursor: pointer; color: #94a3b8; line-height: 1; }}
  @media (max-width: 900px) {{
    .step {{ grid-template-columns: 1fr; }}
    .step-left {{ border-right: none; border-bottom: 1px solid #2d3148; }}
  }}
</style>
</head>
<body>
<header>
  <h1>🌐 {title}</h1>
  <div class="meta">{step_count} steps</div>
</header>
{goal_html}
{final_answer_html}
<div class="steps">
{steps_html}
</div>
<div class="lb" id="lb" onclick="closeLb()">
  <span class="lb-close">&times;</span>
  <img id="lb-img" src="" alt="">
</div>
<script>
function openLb(src) {{ document.getElementById('lb-img').src = src; document.getElementById('lb').classList.add('open'); }}
function closeLb() {{ document.getElementById('lb').classList.remove('open'); }}
document.addEventListener('keydown', e => {{ if(e.key==='Escape') closeLb(); }});
</script>
</body>
</html>"""

ACTION_COLORS = {
    "left_click": "click", "right_click": "click", "double_click": "click",
    "type": "type", "key": "key",
    "scroll": "scroll",
}

def get_action_class(action_name):
    return ACTION_COLORS.get(action_name, "other")

def img_to_data_uri(img_path):
    if not img_path.exists():
        return None
    with open(img_path, "rb") as f:
        data = base64.b64encode(f.read()).decode()
    return f"data:image/png;base64,{data}"

def extract_goal(trajectory):
    """Pull goal from the first step's prompt."""
    for step in trajectory.values():
        prompt = step.get("other_obs", {}).get("prompt", "")
        m = re.search(r"# GOAL\s*\n(.*?)(?:\n#|\Z)", prompt, re.DOTALL)
        if m:
            return m.group(1).strip()
    return ""

def build_step_html(step_num, step_data, subdir_path, embed_images):
    screenshot_file = step_data.get("screenshot")
    # Fall back: try step-1 offset, then step offset, then scan for any match
    if screenshot_file:
        img_path = subdir_path / screenshot_file
        if not img_path.exists():
            img_path = None
    else:
        img_path = None
    if img_path is None or not img_path.exists():
        # Try common offsets
        for offset in (-1, 0, 1):
            candidate = subdir_path / f"screenshot{int(step_num) + offset}.png"
            if candidate.exists():
                img_path = candidate
                break
        else:
            img_path = None
    action = step_data.get("action", {})
    action_output = action.get("action_output", {})
    thought = action_output.get("thought", action.get("action_description", ""))
    action_name = action_output.get("action_name", "")
    action_str = action.get("action_str", "")
    error = step_data.get("error")
    url = step_data.get("other_obs", {}).get("url", "")

    # Image
    if img_path and img_path.exists():
        img_src = img_to_data_uri(img_path) if embed_images else str(img_path)
    else:
        img_src = None

    img_html = (f'<img src="{img_src}" alt="Step {step_num}" onclick="openLb(this.src)">'
                if img_src else '<div class="no-img">No screenshot</div>')

    action_cls = get_action_class(action_name)
    action_tag = f'<span class="action-name {action_cls}">{action_name or "action"}</span>' if action_name else ""

    error_html = f'<div class="error-box">⚠ {error}</div>' if error else ""
    url_html = f'<div class="url-badge" title="{url}">{url}</div>' if url else ""

    return f"""  <div class="step">
    <div class="step-left">
      <div class="step-num">Step {step_num}</div>
      {url_html}
      <div class="thought"><div class="label">💭 Thought</div>{thought or '<em style="color:#374151">No thought recorded</em>'}</div>
      <div class="action-box">
        <div class="label">⚡ Action</div>
        {action_tag}
        <code>{action_str or action_name or 'N/A'}</code>
      </div>
      {error_html}
    </div>
    <div class="step-right">{img_html}</div>
  </div>"""

def load_final_answer(subdir_path, subdir_name):
    # Try <name>_final_answer.json pattern
    candidates = list(subdir_path.glob("*_final_answer.json"))
    for c in candidates:
        try:
            with open(c) as f:
                data = json.load(f)
            answer = data.get("final_answer") or data.get("answer") or str(data)
            score = data.get("score")
            return answer, score
        except Exception:
            pass
    return None, None

def visualize_subdir(subdir_path, output_dir, embed_images=True):
    traj_file = subdir_path / "trajectory.json"
    if not traj_file.exists():
        print(f"  Skipping {subdir_path.name}: no trajectory.json")
        return

    with open(traj_file) as f:
        trajectory = json.load(f)

    goal = extract_goal(trajectory)
    final_answer, score = load_final_answer(subdir_path, subdir_path.name)

    goal_html = ""
    if goal:
        goal_html = f'<div class="goal-bar"><div class="label">🎯 Goal</div><div class="text">{goal}</div></div>'

    final_answer_html = ""
    if final_answer:
        score_str = f" &nbsp;·&nbsp; Score: <b>{score}</b>" if score is not None else ""
        final_answer_html = f'<div class="final-answer"><div class="label">✅ Final Answer{score_str}</div><div class="text">{final_answer}</div></div>'

    steps_html_parts = []
    for step_num in sorted(trajectory.keys(), key=lambda x: int(x)):
        steps_html_parts.append(build_step_html(step_num, trajectory[step_num], subdir_path, embed_images))

    html = HTML_TEMPLATE.format(
        title=subdir_path.name,
        step_count=len(trajectory),
        goal_html=goal_html,
        final_answer_html=final_answer_html,
        steps_html="\n".join(steps_html_parts),
    )

    out_path = output_dir / f"{subdir_path.name}.html"
    out_path.write_text(html, encoding="utf-8")
    print(f"  ✓ {subdir_path.name} → {out_path}")

def build_index(output_dir, subdir_names):
    rows = "\n".join(
        f'<tr><td><a href="{n}.html">{n}</a></td></tr>' for n in sorted(subdir_names)
    )
    html = f"""<!DOCTYPE html><html><head><meta charset="UTF-8"><title>Trajectories</title>
<style>body{{font-family:sans-serif;background:#0f1117;color:#e2e8f0;padding:32px}}
table{{border-collapse:collapse;width:100%}}td,th{{padding:10px 16px;border:1px solid #2d3148;text-align:left}}
a{{color:#a78bfa;text-decoration:none}}a:hover{{text-decoration:underline}}
h1{{margin-bottom:24px;color:#a78bfa}}</style></head>
<body><h1>🌐 Trajectory Viewer</h1><table><tr><th>Trajectory</th></tr>{rows}</table></body></html>"""
    (output_dir / "index.html").write_text(html, encoding="utf-8")
    print(f"\n  📋 Index → {output_dir / 'index.html'}")

def main():
    p = argparse.ArgumentParser(description="Visualize web browsing trajectories as HTML.")
    p.add_argument("traj_root", help="Root directory containing trajectory subdirectories")
    p.add_argument("--output-dir", "-o", default=None, help="Output directory for HTML files (default: <traj_root>/html_viz)")
    p.add_argument("--subdir", "-s", default=None, help="Process a single subdirectory by name")
    p.add_argument("--no-embed", action="store_true", help="Reference images by path instead of embedding as base64 (smaller files, but path-dependent)")
    args = p.parse_args()

    traj_root = Path(args.traj_root)
    if not traj_root.exists():
        print(f"Error: {traj_root} does not exist"); return

    output_dir = Path(args.output_dir) if args.output_dir else traj_root / "html_viz"
    output_dir.mkdir(parents=True, exist_ok=True)
    embed = not args.no_embed

    if args.subdir:
        subdirs = [traj_root / args.subdir]
    else:
        subdirs = sorted([d for d in traj_root.iterdir() if d.is_dir()])

    print(f"Processing {len(subdirs)} trajectories → {output_dir}\n")
    processed = []
    for subdir in subdirs:
        visualize_subdir(subdir, output_dir, embed_images=embed)
        processed.append(subdir.name)

    if len(processed) > 1:
        build_index(output_dir, processed)

if __name__ == "__main__":
    main()