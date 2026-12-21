from __future__ import annotations

import ast
from decimal import Decimal, DecimalException


class CalculationError(ValueError):
    """Raised when an expression is outside the calculator's safe subset."""


_BINARY_OPERATORS = {
    ast.Add: lambda left, right: left + right,
    ast.Sub: lambda left, right: left - right,
    ast.Mult: lambda left, right: left * right,
    ast.Div: lambda left, right: left / right,
}
_UNARY_OPERATORS = {
    ast.UAdd: lambda value: value,
    ast.USub: lambda value: -value,
}
_MAX_EXPRESSION_LENGTH = 128
_MAX_ABSOLUTE_VALUE = Decimal("1e24")


def _evaluate(node: ast.AST) -> Decimal:
    if isinstance(node, ast.Expression):
        return _evaluate(node.body)

    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        if isinstance(node.value, bool):
            raise CalculationError("Boolean values are not valid calculator inputs.")
        return _validate_result(Decimal(str(node.value)))

    if isinstance(node, ast.BinOp):
        left = _evaluate(node.left)
        right = _evaluate(node.right)
        if isinstance(node.op, ast.Pow):
            if right != right.to_integral_value() or abs(right) > 12:
                raise CalculationError("Powers must use an integer exponent from -12 to 12.")
            result = left**int(right)
        else:
            operation = _BINARY_OPERATORS.get(type(node.op))
            if operation is None:
                raise CalculationError("Only addition, subtraction, multiplication, and division are supported.")
            result = operation(left, right)
        return _validate_result(result)

    if isinstance(node, ast.UnaryOp):
        operation = _UNARY_OPERATORS.get(type(node.op))
        if operation is None:
            raise CalculationError("That unary operator is not supported.")
        return _validate_result(operation(_evaluate(node.operand)))

    raise CalculationError("Use a basic arithmetic expression with numbers and parentheses.")


def _validate_result(value: Decimal) -> Decimal:
    if not value.is_finite() or abs(value) > _MAX_ABSOLUTE_VALUE:
        raise CalculationError("The result is outside the calculator's supported range.")
    return value


def format_decimal(value: Decimal) -> str:
    rendered = format(value, "f")
    if "." in rendered:
        rendered = rendered.rstrip("0").rstrip(".")
    return rendered or "0"


def calculate(expression: str) -> Decimal:
    if not isinstance(expression, str) or not expression.strip():
        raise CalculationError("Enter a non-empty arithmetic expression.")
    expression = expression.strip()
    if len(expression) > _MAX_EXPRESSION_LENGTH:
        raise CalculationError("The expression is too long.")

    try:
        parsed = ast.parse(expression, mode="eval")
        return _evaluate(parsed)
    except (SyntaxError, DecimalException, ZeroDivisionError, OverflowError) as exc:
        raise CalculationError("Enter a valid expression without division by zero.") from exc


def calculate_text(expression: str) -> str:
    return format_decimal(calculate(expression))
