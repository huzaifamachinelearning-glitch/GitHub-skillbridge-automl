from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import (
    LinearRegression,
    LogisticRegression,
)
from sklearn.tree import (
    DecisionTreeClassifier,
    DecisionTreeRegressor,
)


def get_models(problem_type):
    """Return baseline models for the problem type."""

    if problem_type == "classification":

        return {
            "Logistic Regression": (
                LogisticRegression(
                    max_iter=1000,
                    random_state=42
                )
            ),

            "Decision Tree": (
                DecisionTreeClassifier(
                    random_state=42
                )
            ),

            "Random Forest": (
                RandomForestClassifier(
                    n_estimators=100,
                    random_state=42,
                    n_jobs=-1
                )
            ),
        }

    if problem_type == "regression":

        return {
            "Linear Regression": (
                LinearRegression()
            ),

            "Decision Tree": (
                DecisionTreeRegressor(
                    random_state=42
                )
            ),

            "Random Forest": (
                RandomForestRegressor(
                    n_estimators=100,
                    random_state=42,
                    n_jobs=-1
                )
            ),
        }

    raise ValueError(
        f"Unsupported problem type: {problem_type}"
    )