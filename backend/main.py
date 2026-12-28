"""FastAPI server for the Automated PCB / Breadboard Inspector."""

from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from backend.inspector import decode_upload, generate_sample_pair, inspect_arrays

ROOT_DIR = Path(__file__).resolve().parent.parent
FRONTEND_PATH = ROOT_DIR / "frontend" / "index.html"

app = FastAPI(title="Automated PCB & Breadboard Inspector", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def serve_frontend():
    if not FRONTEND_PATH.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(FRONTEND_PATH)


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/sample")
def run_sample(
    nfeatures: int = 4000,
    min_area: int = 250,
    diff_threshold: float = 0.35,
    ssim_win: int = 11,
):
    """Run inspection on a built-in synthetic PCB pair with 3 injected faults."""
    try:
        golden, test = generate_sample_pair()
        result = inspect_arrays(
            golden,
            test,
            nfeatures=nfeatures,
            min_area=min_area,
            diff_threshold=diff_threshold,
            ssim_win=ssim_win,
        )
        return JSONResponse(result)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/inspect")
async def inspect_endpoint(
    golden: UploadFile = File(...),
    test: UploadFile = File(...),
    nfeatures: int = Form(4000),
    min_area: int = Form(250),
    diff_threshold: float = Form(0.35),
    ssim_win: int = Form(11),
):
    """Accept uploaded golden reference and test board images and return inspection results."""
    try:
        ref_bytes = await golden.read()
        test_bytes = await test.read()
        ref_bgr = decode_upload(ref_bytes)
        test_bgr = decode_upload(test_bytes)
        result = inspect_arrays(
            ref_bgr,
            test_bgr,
            nfeatures=int(nfeatures),
            min_area=int(min_area),
            diff_threshold=float(diff_threshold),
            ssim_win=int(ssim_win),
        )
        return JSONResponse(result)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inspection failed: {exc}")
