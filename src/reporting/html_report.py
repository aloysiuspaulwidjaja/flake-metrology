"""Layer 5: Self-contained offline static HTML cleanroom chip report generator.

Zero external CDNs or network fetches — all CSS is inline and all Finder Card PNGs are
base64-embedded directly into the HTML document so it opens cleanly on any offline machine.
"""

from __future__ import annotations

import base64
import html
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _encode_png_b64(img_path: Path) -> str:
    data = img_path.read_bytes()
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def _fmt_float(val: Any, decimals: int = 2, fallback: str = "—") -> str:
    try:
        return f"{float(val):.{decimals}f}"
    except (TypeError, ValueError):
        return fallback


def generate_chip_report_html(
    output_path: Path | str,
    summary_kpis: dict[str, Any],
    candidates: list[dict[str, Any]],
    finder_card_paths: list[dict[str, Any] | Path | str],
    provenance: dict[str, Any],
    title: str = "Flake-Metrology Cleanroom Chip Report",
) -> Path:
    """Write a self-contained offline HTML cleanroom chip report with base64 Finder Cards."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    # --- 1. Executive KPI Strip ---
    n_tiles = int(summary_kpis.get("tiles_scanned", 0))
    det_label = html.escape(str(summary_kpis.get("detector", "N/A")))
    mat_label = html.escape(str(summary_kpis.get("material", "graphene")))
    l1_state = "ON" if summary_kpis.get("layer1_norm", False) else "OFF"
    l2b_state = "ON" if summary_kpis.get("layer2b_enabled", False) else "OFF"
    total_1l = int(summary_kpis.get("total_1L_flakes", 0))
    usable_1l = int(summary_kpis.get("usable_1L_flakes", 0))
    k3_ready = int(summary_kpis.get("k3_reloc_ready_count", 0))
    px_um = _fmt_float(summary_kpis.get("pixel_size_um", 0.25), 3)
    px_src = html.escape(str(summary_kpis.get("pixel_size_source", "nominal_0.25um_px")))
    mean_ms = _fmt_float(summary_kpis.get("mean_latency_ms", 0.0), 1)

    kpi_cards_html = f"""
    <section class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-label">Tiles Scanned</div>
        <div class="kpi-value">{n_tiles}</div>
        <div class="kpi-sub">{mat_label.upper()} &bull; {mean_ms} ms/tile</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Pipeline Config</div>
        <div class="kpi-value kpi-sm">{det_label}</div>
        <div class="kpi-sub">Flat-Field: <b>{l1_state}</b> &bull; Terrace Split: <b>{l2b_state}</b></div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Total 1L Flakes</div>
        <div class="kpi-value">{total_1l}</div>
        <div class="kpi-sub">Filtered &ge; 50 px</div>
      </div>
      <div class="kpi-card kpi-accent">
        <div class="kpi-label">Device-Usable 1L</div>
        <div class="kpi-value">{usable_1l}</div>
        <div class="kpi-sub">Meets Beam/Corbino &amp; Clearance</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Finder-Ready (K &ge; 3)</div>
        <div class="kpi-value">{k3_ready}</div>
        <div class="kpi-sub">Unambiguous 3-landmark navigation</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Scale Provenance</div>
        <div class="kpi-value kpi-sm">{px_um} &micro;m/px</div>
        <div class="kpi-sub">{px_src}</div>
      </div>
    </section>
    """

    # --- 2. Ranked Candidate & Raman/AFM Verification Queue Table ---
    if candidates:
        rows_html_parts: list[str] = []
        for idx, c in enumerate(candidates, start=1):
            rank = int(c.get("priority_rank", idx))
            role_raw = str(c.get("queue_role", "unassigned"))
            if role_raw == "exploit_device":
                role_cls = "badge-exploit"
                role_label = "Priority Device"
            elif role_raw == "explore_uncertain":
                role_cls = "badge-explore"
                role_label = "Verify Uncertain"
            else:
                role_cls = "badge-neutral"
                role_label = role_raw
            tile_id_s = html.escape(str(c.get("tile_id", "")))
            tile_short = tile_id_s[:14] + ("…" if len(str(c.get("tile_id", ""))) > 14 else "")
            flake_id = int(c.get("flake_id", 0))
            usability = _fmt_float(c.get("usability_score", 0.0), 1)
            clean = _fmt_float(c.get("cleanliness_score", 0.0), 3)
            b_len = _fmt_float(c.get("beam_length_um"), 2)
            b_wid = _fmt_float(c.get("beam_width_um"), 2)
            if b_len != "—" and b_wid != "—":
                beam_str = f"{b_len} &times; {b_wid}"
            else:
                beam_str = f"{_fmt_float(c.get('beam_area_um2'), 1)} &micro;m&sup2;"
            corb = _fmt_float(c.get("corbino_diameter_um"), 2)
            clr = _fmt_float(c.get("bulk_clearance_um"), 1)
            k_lm = int(c.get("k_landmarks", 0))
            reloc_tag = " &#10003;" if k_lm >= 3 else ""
            usable = bool(c.get("is_device_usable", False))
            spec_badge = (
                '<span class="badge badge-pass">PASS</span>'
                if usable
                else '<span class="badge badge-fail">FAIL</span>'
            )
            rows_html_parts.append(
                f"<tr>"
                f"<td class=\"num\">{rank}</td>"
                f"<td><span class=\"badge {role_cls}\">{html.escape(role_label)}</span></td>"
                f"<td class=\"mono\" title=\"{tile_id_s}\">{tile_short}</td>"
                f"<td class=\"num\">#{flake_id}</td>"
                f"<td class=\"num\"><b>{usability}</b></td>"
                f"<td class=\"num\">{clean}</td>"
                f"<td class=\"num\">{beam_str}</td>"
                f"<td class=\"num\">{corb}</td>"
                f"<td class=\"num\">{clr}</td>"
                f"<td class=\"num\">{k_lm}{reloc_tag}</td>"
                f"<td class=\"center\">{spec_badge}</td>"
                f"</tr>"
            )
        table_html = f"""
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th class="num">Rank</th>
                <th>Queue Role</th>
                <th>Tile ID</th>
                <th class="num">Flake</th>
                <th class="num">Usability</th>
                <th class="num">Cleanliness</th>
                <th class="num">Beam L&times;W (&micro;m)</th>
                <th class="num">Corbino D (&micro;m)</th>
                <th class="num">Bulk Clearance (&micro;m)</th>
                <th class="num">K</th>
                <th class="center">Spec</th>
              </tr>
            </thead>
            <tbody>
              {"".join(rows_html_parts)}
            </tbody>
          </table>
        </div>
        """
    else:
        table_html = (
            '<div class="empty-note">'
            "No 1-Layer flake candidates (&ge; 50 px) were detected on the scanned tiles."
            "</div>"
        )

    # --- 3. Embedded Top Finder Cards Gallery ---
    gallery_items: list[str] = []
    for idx, item in enumerate(finder_card_paths, start=1):
        if isinstance(item, dict):
            c_path = Path(item["path"])
            caption = str(item.get("caption", f"Finder Card #{idx}: {c_path.stem}"))
        else:
            c_path = Path(item)
            caption = f"Finder Card #{idx}: {c_path.stem}"
        if not c_path.is_file():
            continue
        data_uri = _encode_png_b64(c_path)
        gallery_items.append(
            f'<figure class="card-figure">'
            f'<img src="{data_uri}" alt="{html.escape(caption)}" loading="lazy" />'
            f"<figcaption>{html.escape(caption)}</figcaption>"
            f"</figure>"
        )

    if gallery_items:
        gallery_html = f'<div class="gallery">{"".join(gallery_items)}</div>'
    else:
        gallery_html = (
            '<div class="empty-note">'
            "No 3-Zoom Constellation Finder Cards were generated for this run."
            "</div>"
        )

    # --- 4. Provenance Footer ---
    timestamp = html.escape(
        str(provenance.get("timestamp", datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")))
    )
    cli_cmd = html.escape(str(provenance.get("cli_command", "N/A")))
    config_str = html.escape(str(provenance.get("config_summary", "N/A")))
    spec_str = html.escape(str(provenance.get("device_spec", "N/A")))
    note_str = html.escape(
        str(provenance.get("note", "Offline self-contained HTML report — zero external CDN dependencies."))
    )

    page_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{html.escape(title)}</title>
  <style>
    :root {{
      --bg: #f4f6f9;
      --surface: #ffffff;
      --ink: #17202a;
      --muted: #566573;
      --border: #d5dce4;
      --accent: #0f766e;
      --accent-soft: #e6f4f1;
      --pass-bg: #e8f5e9;
      --pass-ink: #1b5e20;
      --fail-bg: #ffebee;
      --fail-ink: #b71c1c;
      --exp-bg: #e3f2fd;
      --exp-ink: #0d47a1;
      --unc-bg: #fff3e0;
      --unc-ink: #e65100;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 28px;
      background: var(--bg);
      color: var(--ink);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
      line-height: 1.45;
    }}
    .container {{
      max-width: 1380px;
      margin: 0 auto;
    }}
    header {{
      display: flex;
      justify-content: space-between;
      align-items: flex-end;
      border-bottom: 2px solid var(--accent);
      padding-bottom: 14px;
      margin-bottom: 22px;
      flex-wrap: wrap;
      gap: 10px;
    }}
    header h1 {{
      margin: 0;
      font-size: 1.65rem;
      letter-spacing: -0.02em;
      color: #0f172a;
    }}
    .header-meta {{
      font-size: 0.85rem;
      color: var(--muted);
    }}
    h2 {{
      margin: 26px 0 12px;
      font-size: 1.15rem;
      color: #0f172a;
      border-left: 4px solid var(--accent);
      padding-left: 10px;
    }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
      gap: 14px;
      margin-bottom: 20px;
    }}
    .kpi-card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px 16px;
      box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }}
    .kpi-card.kpi-accent {{
      background: var(--accent-soft);
      border-color: #99d5cf;
    }}
    .kpi-label {{
      font-size: 0.74rem;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--muted);
      font-weight: 600;
    }}
    .kpi-value {{
      font-size: 1.65rem;
      font-weight: 700;
      margin: 4px 0 2px;
      color: #0f172a;
    }}
    .kpi-value.kpi-sm {{
      font-size: 1.05rem;
      margin: 8px 0 4px;
    }}
    .kpi-sub {{
      font-size: 0.78rem;
      color: var(--muted);
    }}
    .table-wrap {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      overflow-x: auto;
      box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 0.87rem;
    }}
    th, td {{
      padding: 10px 12px;
      border-bottom: 1px solid #ebeff4;
      text-align: left;
      white-space: nowrap;
    }}
    th {{
      background: #f8fafc;
      font-weight: 600;
      color: #334155;
      font-size: 0.80rem;
      letter-spacing: 0.02em;
    }}
    tr:last-child td {{ border-bottom: none; }}
    tr:hover td {{ background: #f8fbfa; }}
    .num {{ text-align: right; }}
    .center {{ text-align: center; }}
    .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 0.83rem; }}
    .badge {{
      display: inline-block;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 0.72rem;
      font-weight: 700;
      letter-spacing: 0.02em;
    }}
    .badge-pass {{ background: var(--pass-bg); color: var(--pass-ink); }}
    .badge-fail {{ background: var(--fail-bg); color: var(--fail-ink); }}
    .badge-exploit {{ background: var(--exp-bg); color: var(--exp-ink); }}
    .badge-explore {{ background: var(--unc-bg); color: var(--unc-ink); }}
    .badge-neutral {{ background: #eceff1; color: #37474f; }}
    .gallery {{
      display: flex;
      flex-direction: column;
      gap: 18px;
    }}
    .card-figure {{
      margin: 0;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px;
      box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }}
    .card-figure img {{
      width: 100%;
      height: auto;
      display: block;
      border-radius: 6px;
      border: 1px solid #e2e8f0;
    }}
    .card-figure figcaption {{
      margin-top: 8px;
      font-size: 0.86rem;
      color: var(--muted);
      font-weight: 500;
    }}
    .empty-note {{
      background: var(--surface);
      border: 1px dashed var(--border);
      border-radius: 10px;
      padding: 22px;
      color: var(--muted);
      font-size: 0.92rem;
    }}
    footer {{
      margin-top: 32px;
      padding: 16px 18px;
      background: #e9eef3;
      border: 1px solid var(--border);
      border-radius: 10px;
      font-size: 0.80rem;
      color: #334155;
    }}
    footer .cmd {{
      display: block;
      margin-top: 6px;
      padding: 8px 10px;
      background: #1e293b;
      color: #e2e8f0;
      border-radius: 6px;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 0.78rem;
      overflow-x: auto;
      white-space: pre-wrap;
      word-break: break-word;
    }}
    .foot-row {{ margin-top: 6px; }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>{html.escape(title)}</h1>
        <div class="header-meta">End-to-End 2D-Material Optical Metrology Pipeline &bull; Layers 1 &rarr; 5</div>
      </div>
      <div class="header-meta">Generated: {timestamp}</div>
    </header>

    <h2>1. Executive KPI Strip</h2>
    {kpi_cards_html}

    <h2>2. Ranked Candidate &amp; Raman/AFM Verification Queue</h2>
    {table_html}

    <h2>3. Top 3-Zoom Constellation Finder Cards</h2>
    {gallery_html}

    <footer>
      <div><b>Provenance &amp; Reproducibility</b> &mdash; {note_str}</div>
      <div class="foot-row"><b>Config:</b> {config_str}</div>
      <div class="foot-row"><b>DeviceSpec:</b> {spec_str}</div>
      <div class="foot-row"><b>Timestamp:</b> {timestamp}</div>
      <code class="cmd">{cli_cmd}</code>
    </footer>
  </div>
</body>
</html>
"""
    out.write_text(page_html, encoding="utf-8")
    return out
