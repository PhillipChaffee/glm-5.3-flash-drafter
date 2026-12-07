"""Compute one exact SGD update for the guide's two-parameter linear example."""

# Standalone teaching scripts print results and use assertions as self-checks.
# ruff: noqa: INP001, S101, T201

from fractions import Fraction

INPUT_VALUES = (Fraction(2), Fraction(-1))
INITIAL_PARAMETERS = (Fraction("0.5"), Fraction("0.25"))
NUMERIC_TARGET = Fraction("1.5")
LEARNING_RATE = Fraction("0.1")


def predict_linear(inputs: tuple[Fraction, ...], parameters: tuple[Fraction, ...]) -> Fraction:
    """Return the dot product of inputs and parameters."""
    return sum(
        (value * weight for value, weight in zip(inputs, parameters, strict=True)), Fraction()
    )


def format_sgd_value(value: Fraction) -> str:
    """Display this example's finite decimals without unnecessary trailing zeros."""
    return f"{value:.7f}".rstrip("0").rstrip(".")


PREDICTION = predict_linear(INPUT_VALUES, INITIAL_PARAMETERS)
PREDICTION_ERROR = PREDICTION - NUMERIC_TARGET
LOSS = PREDICTION_ERROR**2 / 2
LOSS_GRADIENTS = tuple(PREDICTION_ERROR * value for value in INPUT_VALUES)
SCALED_GRADIENTS = tuple(LEARNING_RATE * gradient for gradient in LOSS_GRADIENTS)
UPDATED_PARAMETERS = tuple(
    weight - step for weight, step in zip(INITIAL_PARAMETERS, SCALED_GRADIENTS, strict=True)
)
UPDATED_PREDICTION = predict_linear(INPUT_VALUES, UPDATED_PARAMETERS)
UPDATED_ERROR = UPDATED_PREDICTION - NUMERIC_TARGET
UPDATED_LOSS = UPDATED_ERROR**2 / 2
RESULTS: dict[str, Fraction | tuple[Fraction, ...]] = {
    "prediction": PREDICTION,
    "prediction_error": PREDICTION_ERROR,
    "loss": LOSS,
    "loss_gradients": LOSS_GRADIENTS,
    "scaled_gradients": SCALED_GRADIENTS,
    "updated_parameters": UPDATED_PARAMETERS,
    "updated_prediction": UPDATED_PREDICTION,
    "updated_error": UPDATED_ERROR,
    "updated_loss": UPDATED_LOSS,
}

if __name__ == "__main__":
    assert Fraction("0.75") == PREDICTION
    assert Fraction("0.28125") == LOSS
    assert (Fraction("-1.5"), Fraction("0.75")) == LOSS_GRADIENTS
    assert (Fraction("0.65"), Fraction("0.175")) == UPDATED_PARAMETERS
    assert Fraction("1.125") == UPDATED_PREDICTION
    assert Fraction("0.0703125") == UPDATED_LOSS
    assert UPDATED_LOSS < LOSS
    for name, result in RESULTS.items():
        displayed = (
            "[" + ", ".join(format_sgd_value(value) for value in result) + "]"
            if isinstance(result, tuple)
            else format_sgd_value(result)
        )
        print(f"{name} = {displayed}")
