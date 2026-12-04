# Webpage

Static single-page project site. No build step, no Node dependency: plain HTML, CSS, and a
small amount of JavaScript. The page is self-contained in this folder.

## Host it on GitHub Pages

The repo already includes `.github/workflows/pages.yml`, which publishes the `web/` folder.

1. Commit and push the `web/` folder and the workflow to `main`.
2. Open the GitHub repo: **Settings → Pages**.
3. Under **Build and deployment → Source**, choose **GitHub Actions**.
4. Push a change (or run the **Deploy webpage** workflow manually from the Actions tab).
5. The site will appear at:
   `https://sash-19.github.io/room-layout-optimization/`

Why this setup: GitHub Pages' "deploy from a branch" source only supports `/` or `/docs`, so a
separate `web/` folder needs the Actions workflow. Keeping the site in `web/` avoids mixing the
public page with the report sources in `docs/`.

## Preview locally

From the repo root:

```powershell
python -m http.server 8000 --directory web
```

Then open `http://localhost:8000`.

## Assets

Figures in `web/assets/` are copies of the generated experiment outputs so the static site works
without the rest of the repo:

- `e4_curves.png`: `results/experiments/e4_optimizers/e4_curves.png`
- `e6_robustness.png`: `results/experiments/e6_robustness/e6_robustness.png`
- `e7_ablation.png`: `results/experiments/e7_ablation/e7_ablation.png`
- `synthetic_stress.png`: `results/experiments/synthetic_stress/synthetic_stress.png`
- `success_before_after.png`: `results/experiments/real_rooms/0000388_8dce103f/before_after.png`
- `failure_before_after.png`: `results/experiments/real_rooms/000000000632/before_after.png`
- `live_overlay.png`: `results/pipeline_openimages_v2/c8a4a4786eea0ec5/overlay_optimized.png`
- `pipeline.svg`: hand-drawn pipeline diagram (includes all four optimizers and the reliability gate)
- `architecture.png`: older reference diagram, kept as a fallback
- `demo.png`: Streamlit demo screenshot

Regenerate the ablation chart without rerunning optimization:

```powershell
.venv\Scripts\python.exe scripts\run_e7_ablation.py --plot-only
Copy-Item results\experiments\e7_ablation\e7_ablation.png web\assets\e7_ablation.png
```

## Before publishing

- Replace the "Presentation video coming soon" card with the real link.
- Add the Streamlit demo link if it is hosted, or keep the "run locally" instructions.
- The "Full report" link points at
  `https://github.com/Sash-19/room-layout-optimization/blob/main/docs/final_report_full.md`.
  If the report is committed as a PDF instead, update that link.
- Replace `web/assets/demo.png` if the Streamlit UI changes.
