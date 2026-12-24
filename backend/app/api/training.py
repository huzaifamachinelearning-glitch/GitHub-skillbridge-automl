from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from app.services.training_service import train_csv
router=APIRouter(prefix="/api/training",tags=["Training"])

@router.post("/train")
async def train(file: UploadFile=File(...), target_column: str=Form(...)):
    if not file.filename or not file.filename.lower().endswith(".csv"): raise HTTPException(400,"Please upload a CSV file.")
    raw=await file.read()
    if not raw: raise HTTPException(400,"Uploaded CSV is empty.")
    if len(raw)>20*1024*1024: raise HTTPException(413,"Maximum upload size is 20 MB.")
    try: return {"status":"success","result":train_csv(raw,target_column.strip())}
    except ValueError as e: raise HTTPException(400,str(e)) from e
    except Exception as e: raise HTTPException(500,f"Training failed: {e}") from e
