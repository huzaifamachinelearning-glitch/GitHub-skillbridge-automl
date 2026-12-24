from sklearn.pipeline import Pipeline


def build_model_pipeline(
    preprocessor,
    model
):
    """
    Combine preprocessing and model.

    This prevents preprocessing leakage because
    preprocessing is fitted inside the ML pipeline.
    """

    return Pipeline(
        steps=[
            (
                "preprocessor",
                preprocessor
            ),
            (
                "model",
                model
            ),
        ]
    )


def train_models(
    models,
    preprocessor,
    X_train,
    y_train
):
    """Train all baseline models."""

    trained_models = {}
    errors = {}

    for name, model in models.items():

        try:

            pipeline = build_model_pipeline(
                preprocessor,
                model
            )

            pipeline.fit(
                X_train,
                y_train
            )

            trained_models[name] = pipeline

        except Exception as exc:

            errors[name] = str(exc)

    return trained_models, errors