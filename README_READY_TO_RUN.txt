SKILLBRIDGE AUTOML - READY-TO-RUN ADD-ON

1. Extract this ZIP into your existing project root:
   C:\Users\Mohammad Huzaifa\Documents\SkillBRIDGE Model
2. Allow overwrite for files in backend/. Do NOT replace/delete src/ or root app.py.
3. Start backend by double-clicking RUN_BACKEND.bat.
   Wait for http://127.0.0.1:8000. API docs: http://127.0.0.1:8000/docs
4. In a second terminal/double-click RUN_FRONTEND.bat.
   Open http://localhost:5173

Demo:
- Upload a tabular CSV.
- Analyze dataset.
- Select target column.
- Train models.
- Compare model metrics and inspect best model.
- Enter feature values and request a real prediction.

Requirements:
- Python environment with permission to install packages.
- Node.js + npm installed for React frontend.
- Use a dataset with at least 10 usable rows; each classification class must have at least 2 rows.
- phase4_test.csv contains only 6 rows and is for analysis/cleaning checks, not model training.
- Trained models and metadata are saved in root/artifacts/.
- This is a local demo MVP, not production-hardened: no authentication, user isolation, rate limiting, background jobs or production deployment config.
- Model scores are holdout estimates, not guarantees. Check leakage, imbalance and dataset suitability before presenting results.
- For predictions, supply all model feature columns. Numeric columns should receive numbers; categorical columns should receive valid categories.
