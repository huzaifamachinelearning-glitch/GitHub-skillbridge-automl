from fastapi import APIRouter, File, HTTPException, UploadFile

from app.services.analysis_service import analyze_csv

router = APIRouter(
    prefix="/api/dataset",
    tags=["Dataset"],
)

MAX_FILE_SIZE = 10 * 1024 * 1024


@router.post("/analyze")
async def analyze_dataset(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename is required.")

    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are supported.")

    file_bytes = await file.read()

    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    if len(file_bytes) > MAX_FILE_SIZE:
        raise HTTPException(status_code=413, detail="Maximum file size is 10 MB.")

    try:
        result = analyze_csv(file_bytes)

        return {
            "status": "success",
            "filename": file.filename,
            "analysis": result,
        }

    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Dataset analysis failed."
        ) from exc