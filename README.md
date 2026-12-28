# Automated PCB & Breadboard Inspector

Full-stack optical inspection tool built with **OpenCV**, **FastAPI**, and a zero-build **HTML/CSS/JS** frontend. Upload a top-down *golden* reference board and a *test* board to align them via ORB + RANSAC homography, compute a Gaussian-windowed SSIM diff map, and highlight missing components, solder bridges, and misplaced jumpers.

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn backend.main:app --reload
```

Open `http://127.0.0.1:8000` in your browser and click **Load Sample PCB** to test immediately without needing photos on hand.

## Project Structure

```text
pcb-inspector/
├── backend/
│   ├── __init__.py
│   ├── inspector.py      # ORB+RANSAC alignment, vectorized SSIM, heuristic classifier
│   └── main.py           # FastAPI server (/api/inspect, /api/sample, static frontend)
├── frontend/
│   └── index.html        # Dark-mode upload UI, parameter sliders, compare slider, exports
├── sample_data/
│   ├── golden_pcb.png    # Generated reference board
│   └── test_pcb.png      # Slightly warped/relit board with 3 injected faults
├── tests/
│   └── test_inspector.py # Pipeline smoke test
└── requirements.txt
```

## Run Smoke Test

```bash
python -m tests.test_inspector
```

## API Endpoints

- `GET /api/health` — liveness check
- `GET /api/sample` — runs inspection on the built-in synthetic PCB pair
- `POST /api/inspect` — `multipart/form-data` with `golden`, `test`, and optional tuning params (`nfeatures`, `min_area`, `diff_threshold`, `ssim_win`)

## Tips for Real Photos

1. **Shoot perpendicular** to reduce parallax on tall capacitors or arched breadboard jumpers.
2. **Diffuse lighting** (e.g., paper over a desk lamp) prevents specular glare on shiny solder joints.
3. **Upgrade path**: Add 4 ArUco markers to the corners of a printed test mat for deterministic homography even on repetitive breadboard hole patterns.
