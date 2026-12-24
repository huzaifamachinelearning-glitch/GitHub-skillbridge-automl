from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from app.services.training_service import predict
router=APIRouter(prefix="/api/prediction",tags=["Prediction"])
class Payload(BaseModel):
    rows: list[dict]=Field(...,min_length=1)
@router.post("/{model_id}")
def prediction(model_id: str, payload: Payload):
    try: return {"status":"success",**predict(model_id,payload.rows)}
    except ValueError as e: raise HTTPException(400,str(e)) from e
    except Exception as e: raise HTTPException(500,f"Prediction failed: {e}") from e
