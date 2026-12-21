from decimal import Decimal

import pytest

from financial_assistant.calculator import (
    CalculationError,
    calculate,
    calculate_text,
)


def test_calculates_debt_to_income_percentage() -> None:
    assert calculate_text("1500 / 5000 * 100") == "30"


def test_supports_parentheses_and_negative_numbers() -> None:
    assert calculate("-(5 - 8) * 2") == Decimal("6")


@pytest.mark.parametrize(
    "expression",
    [
        "",
        "1 / 0",
        "__import__('os').system('whoami')",
        "2 ** 100",
        "1e100",
        "1 % 2",
        "True + 1",
    ],
)
def test_rejects_unsupported_or_unsafe_expressions(expression: str) -> None:
    with pytest.raises(CalculationError):
        calculate(expression)
