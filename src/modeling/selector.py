def select_best_model(
    trained_models,
    evaluation_results,
    problem_type
):
    """
    Select the best model according to the primary metric.

    Classification:
        highest F1

    Regression:
        highest R²
    """

    valid_results = {
        name: metrics
        for name, metrics
        in evaluation_results.items()
        if "error" not in metrics
    }

    if not valid_results:

        raise ValueError(
            "No model produced a valid evaluation result."
        )

    if problem_type == "classification":

        best_name = max(
            valid_results,
            key=lambda name: valid_results[name]["f1"]
        )

        primary_metric = "f1"

    elif problem_type == "regression":

        best_name = max(
            valid_results,
            key=lambda name: valid_results[name]["r2"]
        )

        primary_metric = "r2"

    else:

        raise ValueError(
            f"Unsupported problem type: {problem_type}"
        )

    return {
        "name": best_name,
        "model": trained_models[best_name],
        "metric": primary_metric,
        "score": valid_results[best_name][
            primary_metric
        ],
    }