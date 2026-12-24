from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api.dataset import router as dataset_router
from app.api.training import router as training_router
from app.api.prediction import router as prediction_router

app = FastAPI(title="SkillBridge AutoML API", version="2.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173","http://127.0.0.1:5173"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])
app.include_router(dataset_router)
app.include_router(training_router)
app.include_router(prediction_router)

@app.get("/health")
def health():
    return {"status":"ok","service":"skillbridge-automl-api"}
