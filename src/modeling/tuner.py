from sklearn.model_selection import RandomizedSearchCV


def get_parameter_distributions(
    model_name,
    problem_type
):
    """Return laptop-friendly tuning parameters."""

    if problem_type == "classification":

        if model_name == "Logistic Regression":

            return {
                "model__C": [
                    0.01,
                    0.1,
                    1,
                    10,
                    100
                ]
            }

        if model_name == "Decision Tree":

            return {
                "model__max_depth": [
                    None,
                    3,
                    5,
                    10,
                    20
                ],

                "model__min_samples_split": [
                    2,
                    5,
                    10
                ],

                "model__min_samples_leaf": [
                    1,
                    2,
                    4
                ],
            }

        if model_name == "Random Forest":

            return {
                "model__n_estimators": [
                    50,
                    100,
                    150
                ],

                "model__max_depth": [
                    None,
                    5,
                    10,
                    20
                ],

                "model__min_samples_split": [
                    2,
                    5,
                    10
                ],

                "model__min_samples_leaf": [
                    1,
                    2,
                    4
                ],
            }

    if problem_type == "regression":

        if model_name == "Decision Tree":

            return {
                "model__max_depth": [
                    None,
                    3,
                    5,
                    10,
                    20
                ],

                "model__min_samples_split": [
                    2,
                    5,
                    10
                ],

                "model__min_samples_leaf": [
                    1,
                    2,
                    4
                ],
            }

        if model_name == "Random Forest":

            return {
                "model__n_estimators": [
                    50,
                    100,
                    150
                ],

                "model__max_depth": [
                    None,
                    5,
                    10,
                    20
                ],

                "model__min_samples_split": [
                    2,
                    5,
                    10
                ],

                "model__min_samples_leaf": [
                    1,
                    2,
                    4
                ],
            }

        if model_name == "Linear Regression":

            return {}

    return {}


def tune_model(
    model,
    model_name,
    problem_type,
    X_train,
    y_train
):
    """
    Tune a selected model using RandomizedSearchCV.
    """

    parameters = get_parameter_distributions(
        model_name,
        problem_type
    )

    if not parameters:

        return model, {
            "tuned": False,
            "message": "No tuning parameters available."
        }

    scoring = (
        "f1_weighted"
        if problem_type == "classification"
        else "r2"
    )

    search = RandomizedSearchCV(
        estimator=model,
        param_distributions=parameters,
        n_iter=5,
        scoring=scoring,
        cv=3,
        random_state=42,
        n_jobs=-1,
        error_score="raise"
    )

    search.fit(
        X_train,
        y_train
    )

    return search.best_estimator_, {
        "tuned": True,
        "best_params": search.best_params_,
        "best_cv_score": search.best_score_,
    }