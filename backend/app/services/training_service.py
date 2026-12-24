from io import BytesIO
from pathlib import Path
import json, uuid
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from src.data.cleaner import clean_dataset
from src.data.analyzer import detect_id_like_columns
from src.modeling.problem_detector import detect_problem_type
from src.modeling.models import get_models
from src.preprocessing.preprocessor import build_preprocessor
from src.modeling.trainer import train_models
from src.modeling.evaluator import evaluate_models
from src.modeling.selector import select_best_model

ROOT = Path(__file__).resolve().parents[3]
STORE = ROOT / "artifacts"
STORE.mkdir(exist_ok=True)

def jval(x):
    if isinstance(x, (np.integer,)): return int(x)
    if isinstance(x, (np.floating,)): return float(x)
    if isinstance(x, (np.bool_,)): return bool(x)
    if pd.isna(x): return None
    return x.item() if hasattr(x,"item") else x

def train_csv(raw: bytes, target: str):
    try: df = pd.read_csv(BytesIO(raw))
    except Exception as e: raise ValueError("Could not read CSV. Check its format.") from e
    if df.empty or len(df.columns)<2: raise ValueError("Dataset needs rows and at least two columns.")
    if df.columns.duplicated().any(): raise ValueError("CSV has duplicate column names.")
    if target not in df.columns: raise ValueError(f"Target column '{target}' was not found.")
    try: ids = detect_id_like_columns(df)
    except Exception: ids = []
    cleaned, report = clean_dataset(df, target_column=target, id_like_columns=ids)
    if len(cleaned)<10: raise ValueError(f"Only {len(cleaned)} usable rows remain. At least 10 are required.")
    y=cleaned[target]; X=cleaned.drop(columns=[target])
    if X.empty: raise ValueError("No feature columns remain after cleaning.")
    if y.nunique()<2: raise ValueError("Target must contain at least two distinct values.")
    kind=detect_problem_type(y)
    stratify=None
    if kind=="classification":
        counts=y.value_counts()
        if counts.min()<2: raise ValueError("Every target class needs at least 2 rows.")
        if len(y)>=20: stratify=y
    try:
        Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=(0.2 if len(cleaned)>=20 else 0.25),random_state=42,stratify=stratify)
    except Exception as e: raise ValueError(f"Train/test split failed: {e}") from e
    nums=Xtr.select_dtypes(include=["number"]).columns.tolist()
    cats=[c for c in Xtr.columns if c not in nums]
    try:
        prep=build_preprocessor(nums,cats)
        trained,errors=train_models(get_models(kind),prep,Xtr,ytr)
        if not trained: raise ValueError("All model training attempts failed: "+str(errors))
        scores=evaluate_models(trained,kind,Xte,yte)
        best=select_best_model(trained,scores,kind)
    except ValueError: raise
    except Exception as e: raise ValueError(f"Model training failed: {e}") from e
    mid=uuid.uuid4().hex[:12]
    mp=STORE/f"{mid}.joblib"; meta=STORE/f"{mid}.json"
    joblib.dump(best["model"],mp)
    info={"model_id":mid,"target_column":target,"problem_type":kind,"best_model":best["name"],"best_metric":best["metric"],"best_score":float(best["score"]),"feature_columns":X.columns.tolist(),"numeric_columns":nums,"categorical_columns":cats,"cleaning_report":report,"rows_used":len(cleaned),"training_rows":len(Xtr),"testing_rows":len(Xte)}
    meta.write_text(json.dumps(info,indent=2),encoding="utf-8")
    comparison=[]
    for name,m in scores.items():
        comparison.append({"model":name,**({ "error":str(m["error"])} if "error" in m else {k:jval(v) for k,v in m.items()})})
    return {**info,"comparison":comparison,"training_errors":{k:str(v) for k,v in errors.items()}}

def predict(mid: str, rows: list[dict]):
    if not mid or any(c not in "0123456789abcdef" for c in mid.lower()): raise ValueError("Invalid model ID.")
    mp=STORE/f"{mid}.joblib"; meta=STORE/f"{mid}.json"
    if not mp.exists() or not meta.exists(): raise ValueError("Model not found. Train a model first.")
    info=json.loads(meta.read_text(encoding="utf-8"))
    if not rows: raise ValueError("Provide at least one prediction row.")
    frame=pd.DataFrame(rows); expected=info["feature_columns"]
    missing=[c for c in expected if c not in frame.columns]
    if missing: raise ValueError("Missing feature columns: "+", ".join(missing))
    try: values=joblib.load(mp).predict(frame[expected])
    except Exception as e: raise ValueError(f"Prediction failed: {e}") from e
    return {"model_id":mid,"predictions":[jval(v) for v in values]}
