from fastapi import APIRouter, File, HTTPException, UploadFile
from app.services.analysis_service import analyze_csv
router = APIRouter(prefix="/api/dataset", tags=["Dataset"])

@router.post("/analyze")
async def analyze_dataset(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".csv"): raise HTTPException(400, "Please upload a CSV file.")
    raw = await file.read()
    if not raw: raise HTTPException(400, "Uploaded CSV is empty.")
    if len(raw) > 20*1024*1024: raise HTTPException(413, "Maximum upload size is 20 MB.")
    try: return {"status":"success","filename":file.filename,"analysis":analyze_csv(raw)}
    except ValueError as exc: raise HTTPException(400, str(exc)) from exc
    except Exception as exc: raise HTTPException(500, f"Analysis failed: {exc}") from exc
