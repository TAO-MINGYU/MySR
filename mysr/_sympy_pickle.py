"""Preserve numeric expression order without changing SymPy global settings."""

from io import BytesIO
import pickle

from sympy import Add, Basic, Function, Max, Min, Mul, Pow
from sympy.core.relational import Relational
from sympy.logic.boolalg import BooleanFunction


def _reconstruct_held_node(constructor, arguments):
    return constructor(*arguments, evaluate=False)


class _ExpressionPickler(pickle.Pickler):
    def reducer_override(self, value):
        # Atom reducers retain Float precision and Symbol assumptions. Custom
        # classes retain their reducers, including state outside their args.
        if isinstance(
            value, (Add, Mul, Pow, Function, Relational, BooleanFunction, Min, Max)
        ) and type(value).__module__.startswith("sympy."):
            return _reconstruct_held_node, (value.func, value.args)
        return NotImplemented


class _ExpressionSnapshot:
    def __init__(self, expression):
        stream = BytesIO()
        _ExpressionPickler(stream, protocol=pickle.HIGHEST_PROTOCOL).dump(expression)
        self.payload = stream.getvalue()

    def __reduce__(self):
        return pickle.loads, (self.payload,)


def _preserve_expression(value):
    return _ExpressionSnapshot(value) if isinstance(value, Basic) else value


def _restore_expression(value):
    # DataFrame deepcopy does not deepcopy object cells. A copied checkpoint
    # state can therefore still hold a snapshot rather than its restored tree.
    return pickle.loads(value.payload) if isinstance(value, _ExpressionSnapshot) else value
