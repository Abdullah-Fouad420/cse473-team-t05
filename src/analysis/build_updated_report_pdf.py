"""Build updated Team T05 Milestone 1 Technical Report PDF (v3: AE + VAE Comparison).

Preserves all 20 original pages of CSE474s_Team_T05_Milestone1_Report-v2.pdf and
appends Section 10 (Convolutional beta-VAE Track & AE vs. VAE Comparison) +
Appendix B (24-run VAE Step 4 Trial Log) in matching Ain Shams University styling.
"""
from __future__ import annotations

import argparse
import base64
import csv
import json
import subprocess
from pathlib import Path
from typing import Dict, List

from pypdf import PdfReader, PdfWriter


def _img_data_uri(path: Path) -> str:
    data = path.read_bytes()
    b64 = base64.b64encode(data).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_csv(path: Path) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build_extension_html(repo_root: Path) -> str:
    figs = repo_root / "results" / "figures"
    vae_tbl = _load_csv(repo_root / "results" / "vae" / "table_vae_settings.csv")
    vae_s3 = _load_json(repo_root / "results" / "vae" / "step3_vae_latent_analysis.json")
    vae_s4 = _load_json(repo_root / "results" / "vae" / "step4_vae_summary.json")
    t13 = _load_csv(repo_root / "results" / "tables" / "table_1_3.csv")
    t14 = _load_csv(repo_root / "results" / "tables" / "table_1_4.csv")

    c1a_w = vae_s4["winners_100pct"]["vae_c1a"]
    c1b_w = vae_s4["winners_100pct"]["vae_c1b"]
    c2_w = vae_s4["winners_100pct"]["vae_c2"]
    v10_lin = vae_s4["runs_10pct"]["vae_c1a"]["agg"]
    v10_ft = vae_s4["runs_10pct"]["vae_c2"]["agg"]

    # Step 2 VAE rows
    vae_rows_html = ""
    for r in vae_tbl:
        hl = ' class="winner-row"' if r.get("chosen") == "yes" else ""
        vae_rows_html += (
            f"<tr{hl}><td>{r['run_id']}</td><td>{r['latent_dim']}</td><td>{r['beta']}</td>"
            f"<td>{int(r['params']):,}</td><td>{r['val_mse']}</td><td>{r['val_psnr_db']}</td>"
            f"<td>{r['val_kl']}</td><td>{r['active_units']}</td>"
            f"<td><b>{r['probe_val_macro_f1_pct']}%</b></td><td>{r['probe_val_acc_pct']}%</td>"
            f"<td>{r['train_time_min']}m</td><td>{'YES' if r.get('chosen')=='yes' else ''}</td></tr>\n"
        )

    # Appendix B: all 24 VAE Step 4 runs
    all_vae_trials = (
        vae_s4["all_trials"]["vae_c1a"]
        + vae_s4["runs_10pct"]["vae_c1a"]["runs"]
        + vae_s4["all_trials"]["vae_c1b"]
        + vae_s4["all_trials"]["vae_c2"]
        + vae_s4["runs_10pct"]["vae_c2"]["runs"]
    )
    win_ids = {c1a_w["run_id"], c1b_w["run_id"], c2_w["run_id"]}
    app_b_rows = ""
    for r in all_vae_trials:
        hl = ' class="winner-row"' if r["run_id"] in win_ids else ""
        pct = "100%" if r["label_fraction"] == 1.0 else "10%"
        hp = f"lr={r['lr']}, wd={r['weight_decay']}"
        if r.get("hidden_dim"):
            hp += f", h={r['hidden_dim']}, d={r['dropout']}"
        if r["mode"] == "finetune":
            hp += f", m={r['encoder_lr_mult']}"
        tf1 = f"{r['test_macro_f1']:.2f}" if "test_macro_f1" in r else "—"
        app_b_rows += (
            f"<tr{hl}><td>{r['run_id']}</td><td>{pct}</td><td>{r['seed']}</td>"
            f"<td>{hp}</td><td>{r['best_step']}/{r['steps_executed']}</td>"
            f"<td>{r['val_acc']:.2f}</td><td>{r['val_macro_f1']:.2f}</td><td>{tf1}</td>"
            f"<td>{r['train_time_s']:.1f}s</td><td>{r['peak_gpu_mb']:.1f}</td></tr>\n"
        )

    def fig_block(fname: str, caption: str, max_h: str = "290px") -> str:
        uri = _img_data_uri(figs / fname)
        return (
            f'<div class="fig-box">'
            f'<img src="{uri}" style="max-height:{max_h};" />'
            f'<div class="fig-cap">{caption}</div>'
            f'</div>'
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  @page {{
    size: A4;
    margin: 18mm 14mm 18mm 14mm;
    @top-right {{
      content: "CSE 474s: Computational Intelligence  |  Team T05 — Milestone 1 Technical Report (VAE Extension)";
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 7.5pt;
      color: #0F3557;
      font-weight: 600;
    }}
    @bottom-center {{
      content: "Ain Shams University — Faculty of Engineering   |   Branch: khalifa/vae-comparison   |   Section 10 & Appendix B";
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 7.5pt;
      color: #475569;
    }}
  }}
  body {{
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 9.2pt;
    line-height: 1.42;
    color: #1E293B;
    margin: 0;
  }}
  h1 {{
    color: #0F3557;
    font-size: 14.5pt;
    border-bottom: 2px solid #C59B27;
    padding-bottom: 4px;
    margin: 0 0 8px 0;
  }}
  h2 {{
    color: #0F3557;
    font-size: 11.2pt;
    margin: 12px 0 5px 0;
  }}
  p {{ margin: 0 0 7px 0; text-align: justify; }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 8px;
    margin: 10px 0 12px 0;
  }}
  .kpi-card {{
    border: 1px solid #CBD5E1;
    border-top: 3px solid #C59B27;
    background: #F8FAFC;
    padding: 7px 8px;
    text-align: center;
  }}
  .kpi-val {{ font-size: 12pt; font-weight: 700; color: #0F3557; }}
  .kpi-lbl {{ font-size: 7.5pt; font-weight: 600; color: #334155; margin-top: 2px; }}
  .kpi-sub {{ font-size: 7pt; color: #64748B; }}
  .callout {{
    background: #FEF9E7;
    border-left: 3.5px solid #C59B27;
    padding: 7px 10px;
    margin: 8px 0 10px 0;
    font-size: 8.6pt;
  }}
  .math-box {{
    background: #F8FAFC;
    border: 1px solid #CBD5E1;
    border-left: 3.5px solid #0F3557;
    padding: 7px 10px;
    margin: 6px 0 9px 0;
    font-family: "Cambria Math", "Times New Roman", serif;
    font-size: 9.2pt;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 7px 0 10px 0;
    font-size: 7.8pt;
  }}
  th {{
    background: #0F3557;
    color: #FFFFFF;
    padding: 4.5px 5px;
    text-align: left;
    font-weight: 600;
  }}
  td {{
    padding: 4px 5px;
    border-bottom: 1px solid #E2E8F0;
  }}
  tr:nth-child(even) {{ background: #F8FAFC; }}
  tr.winner-row {{ background: #EFF6FF !important; font-weight: 600; }}
  .fig-box {{
    text-align: center;
    margin: 7px 0 9px 0;
    page-break-inside: avoid;
  }}
  .fig-box img {{
    max-width: 100%;
    height: auto;
    border: 1px solid #E2E8F0;
  }}
  .fig-cap {{
    font-size: 7.8pt;
    font-style: italic;
    color: #475569;
    margin-top: 3px;
  }}
  .page-break {{ page-break-before: always; }}
</style>
</head>
<body>

<h1>10. Extended Study: Convolutional &beta;-VAE Track &amp; AE vs. VAE Comparison</h1>
<p>
  To directly test the Milestone 1 hypothesis raised in Section 7.3—whether replacing a deterministic pixel-MSE
  autoencoder with a KL-regularized Variational Autoencoder (<b>ConvVAE</b>) eliminates interior latent holes,
  enables unconditional prior generation, and improves downstream linear separability—we re-implemented the entire
  Milestone 1 pipeline on branch <code>khalifa/vae-comparison</code> under strict dataset, architecture, and
  evaluation parity (<code>11,517</code> TRAIN, <code>1,280</code> VAL, <code>500</code> untouched TEST;
  <code>RTX 3050 Laptop GPU</code>; <b>44/44</b> unit tests passing).
</p>

<div class="kpi-grid">
  <div class="kpi-card">
    <div class="kpi-val">51.69% vs. 46.88%</div>
    <div class="kpi-lbl">Step 2 VAL Probe F1</div>
    <div class="kpi-sub">VAE (&beta;=4.0) beats AE (+4.81 pts)</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-val">53.27% / 61.30%</div>
    <div class="kpi-lbl">100% Frozen TEST F1</div>
    <div class="kpi-sub">Linear +5.11 / MLP +7.10 over AE</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-val">49.90% &plusmn; 0.14%</div>
    <div class="kpi-lbl">10% Frozen Linear F1</div>
    <div class="kpi-sub">+11.40 pts over AE (38.50%)</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-val">76.78% vs. 76.68%</div>
    <div class="kpi-lbl">100% Fine-Tune TEST F1</div>
    <div class="kpi-sub">Statistical parity on end-to-end</div>
  </div>
</div>

<h2>10.1 Mathematical Foundations: Deterministic ERM vs. &beta;-ELBO</h2>
<p>
  <b>Deterministic AE:</b> Minimizes empirical pixel MSE <i>L</i><sub>AE</sub> = (1/ND) &Sigma; ||x<sub>i</sub> &minus; D<sub>&theta;</sub>(E<sub>&phi;</sub>(x<sub>i</sub>))||<sub>2</sub><sup>2</sup>.
  Because <i>L</i><sub>AE</sub> is invariant to any orthogonal rotation <i>R</i> &isin; O(d) absorbed into adjacent linear layers,
  latent coordinates are unbounded (||z||<sub>2</sub> = 107.4 &plusmn; 21.0) and leave empty interior regions.
</p>
<div class="math-box">
  <b>&beta;-VAE Objective (ELBO):</b> &nbsp;
  <i>L</i><sub>&beta;-VAE</sub>(&phi;, &theta;; x) = E<sub>q<sub>&phi;</sub>(z|x)</sub>[ ||x &minus; D<sub>&theta;</sub>(z)||<sub>2</sub><sup>2</sup> ]
  + &beta; &middot; D<sub>KL</sub>( q<sub>&phi;</sub>(z|x) || N(0, I<sub>d</sub>) ), &nbsp;&nbsp;
  where &nbsp; D<sub>KL</sub> = &minus;&frac12; &Sigma;<sub>j=1..d</sub> (1 + log &sigma;<sub>j</sub><sup>2</sup> &minus; &mu;<sub>j</sub><sup>2</sup> &minus; &sigma;<sub>j</sub><sup>2</sup>)
  <br/>
  <b>Reparameterization Trick:</b> &nbsp; z = &mu;<sub>&phi;</sub>(x) + &sigma;<sub>&phi;</sub>(x) &odot; &epsilon;, &nbsp; &epsilon; ~ N(0, I<sub>d</sub>) &nbsp;
  (enables pathwise gradients &nabla;<sub>&phi;</sub>z into both <code>fc_mu</code> and <code>fc_logvar</code>).
</div>
{fig_block("cmp_fig01_architecture_math.png", "Figure 10.1: Architectural parity between ConvAE (2.44M params) and ConvVAE (3.49M params; 1,215,818 classifier parity params via VAEFeatureEncoder).", "225px")}

<div class="page-break"></div>
<h2>10.2 Step 2 Controlled 5-Run VAE Study &amp; Rate–Distortion–Semantics Frontier</h2>
<table>
  <thead>
    <tr>
      <th>Run ID</th><th>d</th><th>&beta;</th><th>Params</th><th>VAL MSE</th><th>PSNR (dB)</th>
      <th>KL (nats)</th><th>Active</th><th>Probe F1</th><th>Probe Acc</th><th>Time</th><th>Chosen</th>
    </tr>
  </thead>
  <tbody>{vae_rows_html}</tbody>
</table>
<div class="callout">
  <b>Information Bottleneck Discovery:</b> As &beta; increases from 0 (AE) &rarr; 0.25 &rarr; 1.0 &rarr; 4.0 at d=128,
  VAL PSNR drops monotonically (19.31 &rarr; 19.12 &rarr; 18.17 &rarr; 16.60 dB) and KL rate shrinks (&infin; &rarr; 169.3 &rarr; 70.2 &rarr; 23.4 nats),
  <b>yet frozen linear-probe VAL Macro-F1 rises monotonically (46.88% &rarr; 49.34% &rarr; 50.74% &rarr; 51.69%)</b>.
  Stronger KL pressure prunes high-frequency pixel noise (12/128 dims pruned to KL &approx; 0) and concentrates class-relevant global structure.
</div>
{fig_block("cmp_fig02_training_and_rate_distortion.png", "Figure 10.2: Step 2 training dynamics, KL convergence, Rate–Distortion–Semantics frontier, and latent dimension scaling.", "275px")}
{fig_block("cmp_fig03_reconstructions_and_error_maps.png", "Figure 10.3: 10-class VAL reconstructions and 3&times; absolute error heatmaps comparing AE (19.31 dB) vs. Winner VAE &beta;=4.0 (16.60 dB).", "255px")}

<div class="page-break"></div>
<h2>10.3 Step 3: Latent Geometry, Projections, Traversals &amp; Prior Generation</h2>
{fig_block("cmp_fig04_latent_geometry_and_gaussianity.png", "Figure 10.4: Latent L2 norm shells (AE 107.4 vs. VAE 4.6), per-dimension KL pruning across &beta;, standardized marginal density vs. N(0,1), and coordinate correlation.", "285px")}
{fig_block("cmp_fig05_latent_maps_umap_tsne.png", "Figure 10.5: Unsupervised UMAP and t-SNE projections of 1,280 VAL latents (AE 10-NN 22.3% vs. VAE 23.8%).", "295px")}

<div class="page-break"></div>
{fig_block("cmp_fig06_class_overlap_heatmaps.png", "Figure 10.6: 128-D 10-NN class neighborhood matrices for AE, VAE, and Delta (VAE &minus; AE).", "195px")}
{fig_block("cmp_fig07_traversals_disentanglement.png", "Figure 10.7: Top-4 latent traversals on anchor #42 (box turtle) and 64-image population pixel/luminance sensitivity.", "235px")}
{fig_block("cmp_fig08_interpolations_and_holes.png", "Figure 10.8: Cross-class LERP strips (AE vs. VAE), midpoint norm collapse, and LERP vs. SLERP Sobel edge sharpness retention.", "255px")}

<div class="page-break"></div>
{fig_block("cmp_fig09_prior_generation.png", "Figure 10.9: Unconditional prior sampling z ~ N(0, I_128). AE N(0,I) collapses to uniform green artifacts (nearest VAL dist 42.2), whereas VAE samples lie near real data (dist 10.9).", "235px")}

<h2>10.4 Step 4: Downstream Classification &amp; 10%-Label Efficiency Parity</h2>
<table>
  <thead>
    <tr>
      <th>Classifier (1,215,818 Parity Params at d=128)</th>
      <th>AE 100% TEST F1</th><th>VAE 100% TEST F1</th><th>&Delta; (VAE&minus;AE)</th>
      <th>AE 10% TEST F1 (3-Seed)</th><th>VAE 10% TEST F1 (3-Seed)</th>
    </tr>
  </thead>
  <tbody>
    <tr><td><b>1a. Frozen Linear Probe</b></td><td>{t13[0]['test_macro_f1_pct']}%</td><td><b>{c1a_w['test_macro_f1']:.2f}%</b></td><td><b>+{c1a_w['test_macro_f1']-float(t13[0]['test_macro_f1_pct']):.2f}</b></td><td>{t14[0]['test_macro_f1_10_pct']}%</td><td><b>{v10_lin['test_f1_mean']:.2f} &plusmn; {v10_lin['test_f1_sd']:.2f}%</b></td></tr>
    <tr><td><b>1b. Frozen MLP Probe</b></td><td>{t13[1]['test_macro_f1_pct']}%</td><td><b>{c1b_w['test_macro_f1']:.2f}%</b></td><td><b>+{c1b_w['test_macro_f1']-float(t13[1]['test_macro_f1_pct']):.2f}</b></td><td>—</td><td>—</td></tr>
    <tr class="winner-row"><td><b>2. Fine-Tuned Encoder</b></td><td>{t13[2]['test_macro_f1_pct']}%</td><td><b>{c2_w['test_macro_f1']:.2f}%</b></td><td>+{c2_w['test_macro_f1']-float(t13[2]['test_macro_f1_pct']):.2f}</td><td>{t14[1]['test_macro_f1_10_pct']}%</td><td>{v10_ft['test_f1_mean']:.2f} &plusmn; {v10_ft['test_f1_sd']:.2f}% (TIE)</td></tr>
    <tr><td><b>3. Supervised Baseline (Scratch)</b></td><td>{t13[3]['test_macro_f1_pct']}%</td><td><i>(shared)</i></td><td>—</td><td>{t14[2]['test_macro_f1_10_pct']}%</td><td><i>(shared)</i></td></tr>
    <tr><td><b>4. Pretrained ResNet-18 (Ceiling)</b></td><td>{t13[4]['test_macro_f1_pct']}%</td><td><i>(shared)</i></td><td>—</td><td>—</td><td>—</td></tr>
  </tbody>
</table>
{fig_block("cmp_fig10_classifiers_and_confusion.png", "Figure 10.10: Step 4 AE vs. VAE comparison—100% TEST F1, 10% 3-seed Mean &plusmn; SD, per-class F1, and TEST confusion matrix delta (VAE &minus; AE).", "295px")}

<div class="page-break"></div>
{fig_block("vae_fig5_confusion_matrix.png", "Figure 10.11: Winning VAE classifier (vae_c2_ft_100) TEST confusion matrix and per-class F1 breakdown.", "255px")}

<h2>10.5 Synthesis &amp; Practical Decision Guide</h2>
<div class="callout">
  <b>1. Use &beta;-VAE when frozen features, linear separability, or generative sampling matter:</b>
  &beta;=4.0 beats AE by <b>+5.11 pts</b> (Frozen Linear 100%), <b>+7.10 pts</b> (Frozen MLP 100%), and <b>+11.40 pts</b> (Frozen Linear 10%), while enabling coherent N(0,I) prior sampling.<br/>
  <b>2. Use Deterministic AE when pixel-level reconstruction fidelity (PSNR) is the primary goal:</b>
  AE achieves 19.31 dB vs. 16.60 dB for &beta;=4.0 VAE.<br/>
  <b>3. End-to-end fine-tuning equalizes both:</b>
  With 100% labels, Fine-Tuned AE (76.68%) and Fine-Tuned VAE (76.78%) converge to statistical parity.
</div>

<h1>Appendix B. Complete VAE Step 4 Classifier Trial Log (24 Runs)</h1>
<table>
  <thead>
    <tr>
      <th>Run ID</th><th>Data</th><th>Seed</th><th>Key Hyperparameters</th><th>Best/Steps</th>
      <th>VAL Acc</th><th>VAL F1</th><th>TEST F1</th><th>Time</th><th>VRAM (MB)</th>
    </tr>
  </thead>
  <tbody>{app_b_rows}</tbody>
</table>

</body>
</html>
"""


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--v2-pdf", default=r"C:\Users\abdul\Downloads\CSE474s_Team_T05_Milestone1_Report-v2.pdf")
    p.add_argument("--out-repo-pdf", default="docs/CSE474s_Team_T05_Milestone1_Report_v3_AE_and_VAE.pdf")
    p.add_argument("--out-dl-pdf", default=r"C:\Users\abdul\Downloads\CSE474s_Team_T05_Milestone1_Report-v3.pdf")
    p.add_argument("--edge-exe", default=r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
    args = p.parse_args()

    repo_root = Path(".").resolve()
    html_path = repo_root / "docs" / "_vae_extension.html"
    ext_pdf_path = repo_root / "docs" / "_vae_extension_only.pdf"
    html_path.write_text(build_extension_html(repo_root), encoding="utf-8")

    cmd = [
        args.edge_exe,
        "--headless",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={ext_pdf_path.resolve()}",
        html_path.resolve().as_uri(),
    ]
    subprocess.run(cmd, check=True)

    writer = PdfWriter()
    for src_pdf in [Path(args.v2_pdf), ext_pdf_path]:
        reader = PdfReader(str(src_pdf))
        for page in reader.pages:
            writer.add_page(page)

    for out_p in [Path(args.out_repo_pdf), Path(args.out_dl_pdf)]:
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "wb") as f:
            writer.write(f)

    html_path.unlink(missing_ok=True)
    ext_pdf_path.unlink(missing_ok=True)

    total_pages = len(PdfReader(args.out_repo_pdf).pages)
    print(f"Built {args.out_repo_pdf} and {args.out_dl_pdf} ({total_pages} pages total)")


if __name__ == "__main__":
    main()
