"""
generate_report.py
Reads the latest JSON output from screener.py and produces
a self-contained HTML report with charts and LA explanation.
"""

import json
import os
import sys

# Ensure terminal outputs in UTF-8 to prevent Windows cp1252 encoding crashes
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

import glob
import math
from pathlib import Path


def latest_json(results_dir: str = "results") -> dict:
    files = sorted(glob.glob(os.path.join(results_dir, "*.json")))
    if not files:
        raise FileNotFoundError("No result JSON found. Run screener.py first.")
    with open(files[-1]) as f:
        return json.load(f)


def generate_html(data: dict, out_path: str = "results/report.html"):
    rankings = data["rankings"]
    n        = len(rankings)
    colors   = ["#6ee7b7","#34d399","#10b981","#059669","#047857"]
    bar_cols = ["#a78bfa","#818cf8","#38bdf8","#fb923c","#f87171"]

    # Build bar chart rows
    bar_rows = ""
    for i, r in enumerate(rankings):
        pct = r["percentage"]
        col = bar_cols[i % len(bar_cols)]
        matched = ", ".join(r["keywords_matched"][:6]) or "—"
        missing = ", ".join(r["keywords_missing"][:6]) or "—"
        bar_rows += f"""
        <tr class="resume-row" style="--delay:{i*0.12}s">
          <td class="rank-cell">#{r['rank']}</td>
          <td class="name-cell">{r['candidate']}</td>
          <td>
            <div class="bar-wrap">
              <div class="bar-fill" style="width:{min(pct,100)}%;background:{col}">
                <span class="bar-label">{pct}%</span>
              </div>
            </div>
          </td>
          <td class="score-num">{r['cosine_tfidf']:.4f}</td>
          <td class="score-num">{r['cosine_lsa']:.4f}</td>
          <td class="score-num">{r['l2_score']:.4f}</td>
          <td class="score-num bold">{r['final_score']:.4f}</td>
          <td class="kw-cell green">{matched}</td>
          <td class="kw-cell red">{missing}</td>
        </tr>"""

    # PCA scatter — scale coordinates to SVG canvas 400x300
    pca_pts = [r["pca_coordinates"] for r in rankings]
    jd_pt   = rankings[0]["jd_pca_coordinates"]
    all_pts = pca_pts + [jd_pt]
    xs = [p[0] for p in all_pts]
    ys = [p[1] for p in all_pts]
    xmin,xmax = min(xs),max(xs)
    ymin,ymax = min(ys),max(ys)
    xr = xmax-xmin or 1
    yr = ymax-ymin or 1
    pad = 40
    W,H = 460,320

    def to_svg(px, py):
        sx = pad + (px-xmin)/xr*(W-2*pad)
        sy = (H-pad) - (py-ymin)/yr*(H-2*pad)
        return round(sx,1), round(sy,1)

    pca_circles = ""
    for i, r in enumerate(rankings):
        x,y = to_svg(*r["pca_coordinates"])
        col = bar_cols[i % len(bar_cols)]
        short = r["candidate"].split()[0]
        pca_circles += f'<circle cx="{x}" cy="{y}" r="9" fill="{col}" opacity="0.9"/>'
        pca_circles += f'<text x="{x+11}" y="{y+4}" font-size="10" fill="#94a3b8">{short}</text>'

    jx,jy = to_svg(*jd_pt)
    pca_circles += f'<circle cx="{jx}" cy="{jy}" r="11" fill="#f59e0b" stroke="#fff" stroke-width="2"/>'
    pca_circles += f'<text x="{jx+13}" y="{jy+4}" font-size="11" fill="#f59e0b" font-weight="bold">JD</text>'

    # Singular value mini bar chart
    svs = data["singular_value_analysis"]["top5_singular_values"]
    sv_max = max(svs) or 1
    sv_bars = ""
    for idx, sv in enumerate(svs):
        bar_h = int(sv / sv_max * 80)
        bx    = 30 + idx*38
        sv_bars += f'<rect x="{bx}" y="{100-bar_h}" width="28" height="{bar_h}" rx="3" fill="#818cf8" opacity="0.8"/>'
        sv_bars += f'<text x="{bx+14}" y="115" text-anchor="middle" font-size="9" fill="#94a3b8">σ{idx+1}</text>'
        sv_bars += f'<text x="{bx+14}" y="{95-bar_h}" text-anchor="middle" font-size="8" fill="#e2e8f0">{sv}</text>'

    top = rankings[0]

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Resume Screener — Linear Algebra Project</title>
<style>
  @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=Sora:wght@300;500;700&display=swap');
  *{{box-sizing:border-box;margin:0;padding:0}}
  body{{background:#0f172a;color:#e2e8f0;font-family:'Sora',sans-serif;min-height:100vh;padding:32px 24px}}
  h1{{font-size:1.8rem;font-weight:700;letter-spacing:-0.02em;
      background:linear-gradient(90deg,#a78bfa,#38bdf8);
      -webkit-background-clip:text;-webkit-text-fill-color:transparent}}
  h2{{font-size:1rem;font-weight:600;color:#94a3b8;text-transform:uppercase;letter-spacing:.12em;margin-bottom:14px}}
  .subtitle{{font-size:.85rem;color:#64748b;font-family:'IBM Plex Mono',monospace;margin-top:4px}}
  .header{{display:flex;justify-content:space-between;align-items:flex-end;
           border-bottom:1px solid #1e293b;padding-bottom:20px;margin-bottom:28px}}
  .badge{{background:#1e293b;border:1px solid #334155;border-radius:6px;
          padding:6px 14px;font-size:.75rem;font-family:'IBM Plex Mono',monospace;color:#94a3b8}}
  .cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:14px;margin-bottom:28px}}
  .card{{background:#1e293b;border:1px solid #334155;border-radius:10px;padding:16px}}
  .card-val{{font-size:1.6rem;font-weight:700;font-family:'IBM Plex Mono',monospace;
             background:linear-gradient(135deg,#a78bfa,#38bdf8);
             -webkit-background-clip:text;-webkit-text-fill-color:transparent}}
  .card-label{{font-size:.72rem;color:#64748b;margin-top:4px;text-transform:uppercase;letter-spacing:.08em}}
  .section{{background:#1e293b;border:1px solid #334155;border-radius:12px;
            padding:22px;margin-bottom:22px}}
  table{{width:100%;border-collapse:collapse;font-size:.82rem}}
  thead th{{text-align:left;padding:8px 10px;color:#64748b;
            font-size:.7rem;text-transform:uppercase;letter-spacing:.1em;
            border-bottom:1px solid #334155}}
  .resume-row{{opacity:0;animation:fadeUp .4s ease forwards;animation-delay:var(--delay)}}
  @keyframes fadeUp{{from{{opacity:0;transform:translateY(8px)}}to{{opacity:1;transform:none}}}}
  td{{padding:9px 10px;border-bottom:1px solid #0f172a;vertical-align:middle}}
  .rank-cell{{font-family:'IBM Plex Mono',monospace;color:#64748b;font-size:.75rem}}
  .name-cell{{font-weight:600;color:#e2e8f0}}
  .bar-wrap{{background:#0f172a;border-radius:4px;overflow:hidden;height:20px;min-width:160px}}
  .bar-fill{{height:100%;border-radius:4px;display:flex;align-items:center;
             transition:width .6s ease;min-width:32px}}
  .bar-label{{font-size:.72rem;font-family:'IBM Plex Mono',monospace;
              color:#0f172a;font-weight:600;padding-left:6px;white-space:nowrap}}
  .score-num{{font-family:'IBM Plex Mono',monospace;font-size:.78rem;color:#94a3b8;text-align:right}}
  .bold{{color:#a78bfa!important;font-weight:600}}
  .kw-cell{{font-size:.72rem;max-width:160px;line-height:1.5}}
  .green{{color:#6ee7b7}}.red{{color:#fca5a5}}
  .charts{{display:grid;grid-template-columns:1fr 1fr;gap:18px;margin-bottom:22px}}
  @media(max-width:768px){{.charts{{grid-template-columns:1fr}}}}
  .chart-box{{background:#1e293b;border:1px solid #334155;border-radius:12px;padding:18px}}
  svg text{{font-family:'IBM Plex Mono',monospace}}
  .la-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:14px;margin-bottom:22px}}
  .la-card{{background:#0f172a;border:1px solid #1e3a5f;border-radius:10px;padding:16px}}
  .la-title{{font-size:.78rem;font-weight:600;color:#38bdf8;margin-bottom:8px}}
  .la-formula{{font-family:'IBM Plex Mono',monospace;font-size:.73rem;color:#a78bfa;
               background:#1e293b;border-radius:6px;padding:8px;margin-bottom:8px}}
  .la-desc{{font-size:.75rem;color:#64748b;line-height:1.55}}
  .winner-banner{{background:linear-gradient(135deg,#065f46,#1e3a5f);
                  border:1px solid #059669;border-radius:12px;padding:20px;margin-bottom:22px;
                  display:flex;justify-content:space-between;align-items:center}}
  .winner-name{{font-size:1.4rem;font-weight:700;color:#6ee7b7}}
  .winner-score{{font-size:2rem;font-weight:700;font-family:'IBM Plex Mono',monospace;color:#34d399}}
  .footer{{text-align:center;font-size:.72rem;color:#334155;margin-top:32px;
           font-family:'IBM Plex Mono',monospace}}
</style>
</head>
<body>

<div class="header">
  <div>
    <h1>Resume Screener</h1>
    <div class="subtitle">Linear Algebra Final Project · CSE · {data['run_timestamp']}</div>
  </div>
  <div style="display:flex;gap:10px;flex-wrap:wrap">
    <div class="badge">Vocab: {data['tfidf_vocab_size']} terms</div>
    <div class="badge">SVD k={data['svd_components']}</div>
    <div class="badge">Resumes: {data['total_resumes']}</div>
  </div>
</div>

<div class="winner-banner">
  <div>
    <div style="font-size:.72rem;color:#6ee7b7;text-transform:uppercase;letter-spacing:.1em;margin-bottom:6px">🏆 Top Candidate</div>
    <div class="winner-name">{top['candidate']}</div>
    <div style="font-size:.8rem;color:#94a3b8;margin-top:6px">Matched: {", ".join(top['keywords_matched'][:7])}</div>
  </div>
  <div class="winner-score">{top['percentage']}%</div>
</div>

<div class="cards">
  <div class="card">
    <div class="card-val">{data['tfidf_vocab_size']}</div>
    <div class="card-label">Vocabulary (TF-IDF dimensions)</div>
  </div>
  <div class="card">
    <div class="card-val">{data['svd_components']}</div>
    <div class="card-label">LSA latent components</div>
  </div>
  <div class="card">
    <div class="card-val">{round(data['singular_value_analysis']['variance_top_component']*100,1)}%</div>
    <div class="card-label">Variance — top singular vector</div>
  </div>
  <div class="card">
    <div class="card-val">{data['singular_value_analysis']['components_for_90pct']}</div>
    <div class="card-label">SVD components for 90% variance</div>
  </div>
  <div class="card">
    <div class="card-val">{round(sum(data['pca_explained_variance_2d'])*100,1)}%</div>
    <div class="card-label">PCA 2-D explained variance</div>
  </div>
</div>

<h2>Linear Algebra Concepts Applied</h2>
<div class="la-grid">
  <div class="la-card">
    <div class="la-title">① TF-IDF Vectorization</div>
    <div class="la-formula">TF-IDF(t,d) = TF(t,d) × log(N/df(t))</div>
    <div class="la-desc">Each resume becomes a vector in ℝ<sup>{data['tfidf_vocab_size']}</sup>. The corpus forms an n×V matrix A where every row is a unit-normalised document vector.</div>
  </div>
  <div class="la-card">
    <div class="la-title">② Cosine Similarity</div>
    <div class="la-formula">cos(θ) = (u·v) / (‖u‖ ‖v‖)</div>
    <div class="la-desc">Measures the angle between a resume vector and the job-description vector. Identical direction → score 1; orthogonal → score 0.</div>
  </div>
  <div class="la-card">
    <div class="la-title">③ Truncated SVD / LSA</div>
    <div class="la-formula">A ≈ Uₖ Σₖ Vₖᵀ  (rank-k)</div>
    <div class="la-desc">Best rank-k approximation (Eckart-Young). Projects documents into a {data['svd_components']}-dimensional latent semantic space, capturing hidden topic structure.</div>
  </div>
  <div class="la-card">
    <div class="la-title">④ PCA (Eigendecomposition)</div>
    <div class="la-formula">C = QΛQᵀ  →  X_2D = X̃Q[:,0:2]</div>
    <div class="la-desc">Covariance matrix eigendecomposition of LSA embeddings. Top-2 eigenvectors define the 2-D plane of maximum variance shown in the scatter plot.</div>
  </div>
  <div class="la-card">
    <div class="la-title">⑤ L2 Euclidean Distance</div>
    <div class="la-formula">d(u,v) = ‖u−v‖₂</div>
    <div class="la-desc">Measures absolute distance in LSA space. Converted to a similarity score via 1/(1+d), complementing the angular cosine measure.</div>
  </div>
  <div class="la-card">
    <div class="la-title">⑥ Matrix Operations</div>
    <div class="la-formula">X_k = Uₖ × diag(Σₖ)</div>
    <div class="la-desc">Document embeddings computed via matrix-vector product. Scoring is a weighted dot product: w·[cos_raw, cos_lsa, l2] → final rank.</div>
  </div>
</div>

<div class="charts">
  <div class="chart-box">
    <h2>PCA — 2-D Document Space</h2>
    <svg width="100%" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">
      <line x1="{pad}" y1="{H-pad}" x2="{W-pad}" y2="{H-pad}" stroke="#334155" stroke-width="1"/>
      <line x1="{pad}" y1="{pad}" x2="{pad}" y2="{H-pad}" stroke="#334155" stroke-width="1"/>
      <text x="{W//2}" y="{H-8}" text-anchor="middle" font-size="10" fill="#475569">PC 1 ({round(data['pca_explained_variance_2d'][0]*100,1)}%)</text>
      <text x="12" y="{H//2}" text-anchor="middle" font-size="10" fill="#475569" transform="rotate(-90,12,{H//2})">PC 2 ({round(data['pca_explained_variance_2d'][1]*100,1)}%)</text>
      {pca_circles}
    </svg>
    <div style="font-size:.7rem;color:#475569;margin-top:8px">🟡 JD = Job Description anchor point</div>
  </div>

  <div class="chart-box">
    <h2>Top-5 Singular Values (SVD)</h2>
    <svg width="100%" viewBox="0 0 240 130" xmlns="http://www.w3.org/2000/svg">
      {sv_bars}
      <line x1="20" y1="100" x2="230" y2="100" stroke="#334155" stroke-width="1"/>
    </svg>
    <div style="font-size:.7rem;color:#475569;margin-top:4px">
      σ₁ captures {round(data['singular_value_analysis']['variance_top_component']*100,1)}% of total variance.
      {data['singular_value_analysis']['components_for_90pct']} components → 90%.
    </div>
  </div>
</div>

<div class="section">
  <h2>Candidate Rankings</h2>
  <div style="overflow-x:auto">
  <table>
    <thead>
      <tr>
        <th>Rank</th><th>Candidate</th><th style="min-width:180px">Score Bar</th>
        <th>Cos(TF-IDF)</th><th>Cos(LSA)</th><th>L2 Score</th><th>Final</th>
        <th>Keywords ✓</th><th>Keywords ✗</th>
      </tr>
    </thead>
    <tbody>{bar_rows}</tbody>
  </table>
  </div>
</div>

<div class="footer">
  Generated by resume_screener · Linear Algebra Final Project<br>
  TF-IDF · Cosine Similarity · SVD/LSA · PCA · L2 Norm · Matrix Operations
</div>

</body>
</html>"""

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"[✓] HTML report saved → {out_path}")
    return out_path


if __name__ == "__main__":
    data     = latest_json("results")
    generate_html(data, "results/report.html")
