"""Tests for the MathExpressionStep."""
import math

import pytest

from bigraph_schema import allocate_core
from process_bigraph import Composite

from pbg_basic_processes.math_expression import MathExpressionStep


def _step_node(expressions, params=None, inputs=None, outputs=None):
    node = {
        '_type': 'step',
        'address': 'local:MathExpressionStep',
        'config': {'expressions': expressions, 'params': params or {}, 'debug': False},
        'inputs': inputs or {},
        'outputs': outputs or {},
    }
    return node


def _run(state, node, steps=1):
    core = allocate_core()
    state = dict(state)
    state['math'] = node
    comp = Composite({'state': state}, core=core)
    comp.run(steps)
    return comp.state


def test_simple_expression():
    node = _step_node(
        [{'out': 'z', 'expr': 'a + b'}],
        inputs={'a': ['a'], 'b': ['b']},
        outputs={'z': ['z']},
    )
    end = _run({'a': 2.0, 'b': 3.0, 'z': 0.0}, node)
    assert end['z'] == pytest.approx(5.0)


def test_dependency_order_resolved():
    # w depends on z which depends on a,b — listed out of order on purpose.
    node = _step_node(
        [{'out': 'w', 'expr': 'z * 2'}, {'out': 'z', 'expr': 'a + b'}],
        inputs={'a': ['a'], 'b': ['b']},
        outputs={'z': ['z'], 'w': ['w']},
    )
    end = _run({'a': 1.0, 'b': 4.0, 'z': 0.0, 'w': 0.0}, node)
    assert end['z'] == pytest.approx(5.0)
    assert end['w'] == pytest.approx(10.0)


def test_params_are_constants_not_ports():
    step = MathExpressionStep(
        {'expressions': [{'out': 'y', 'expr': 'k * x'}], 'params': {'k': 3.0}, 'debug': False},
        allocate_core(),
    )
    step.initialize()
    assert 'x' in step.inputs()
    assert 'k' not in step.inputs()  # param, not a port
    assert 'y' in step.outputs()


def test_cycle_raises():
    # initialize() runs during construction, so the ValueError surfaces there.
    with pytest.raises(ValueError, match='Cyclic'):
        MathExpressionStep(
            {'expressions': [{'out': 'a', 'expr': 'b'}, {'out': 'b', 'expr': 'a'}], 'debug': False},
            allocate_core(),
        )


def test_empty_expressions_raises():
    with pytest.raises(ValueError, match='non-empty'):
        MathExpressionStep({'expressions': [], 'debug': False}, allocate_core())


def test_nonlinear_with_param():
    node = _step_node(
        [{'out': 'y', 'expr': 'sin(x) + k'}],
        params={'k': 1.0},
        inputs={'x': ['x']},
        outputs={'y': ['y']},
    )
    end = _run({'x': float(math.pi / 2), 'y': 0.0}, node)
    assert end['y'] == pytest.approx(2.0)


def _spelled(text):
    """``text`` built from character codes: no quote, dot or bracket appears in the expression."""
    return "+".join(f"chr({ord(c)})" for c in text)


@pytest.mark.parametrize("expr", [
    "().__class__.__bases__[0]",
    "__import__('os')",
    "'a'",
    "x[0]",
    "os.system('true')",
    "lambda: 1",
    "eval(x)",
    "a*0 + eval(" + _spelled("len('abcd') * 1000") + ")",
    "exec(x)",
    "chr(97)",
    "getattr(x, y)",
    "x(1)",
    "(x)(1)",
    "2(x)",
    "Symbol(x)",
])
def test_anything_but_arithmetic_and_listed_functions_is_refused_unparsed(expr, monkeypatch):
    from viva_basic_processes import math_expression as mod

    parsed = []
    monkeypatch.setattr(mod, "parse_expr", lambda *a, **k: parsed.append(a))

    with pytest.raises(ValueError, match="disallowed|unknown function|not a valid"):
        MathExpressionStep({"expressions": [{"out": "y", "expr": expr}]}, allocate_core())
    assert parsed == []


@pytest.mark.parametrize("expr", [
    "eval(x)",
    "a*0 + eval(" + _spelled("len('abcd') * 1000") + ")",
    "exec(x)",
    "__import__(x)",
    "len(x)",
])
def test_the_parser_cannot_reach_builtins_even_without_the_token_check(expr, monkeypatch):
    from viva_basic_processes import math_expression as mod

    monkeypatch.setattr(mod, "_validate_expression", lambda s: set())

    with pytest.raises(NameError):
        mod._parse(expr)


@pytest.mark.parametrize("backend", ["numpy", "math"])
def test_every_listed_function_evaluates(backend):
    from viva_basic_processes import math_expression as mod

    for name in mod._FUNCTIONS:
        args = "a, b" if name in {"atan2", "Min", "Max", "Mod", "pow"} else "a"
        step = MathExpressionStep(
            {"expressions": [{"out": "y", "expr": f"{name}({args})"}], "functions": backend}, allocate_core())
        value = 1.5 if name == "acosh" else 0.5
        result = step.update({port: value for port in step.inputs()})
        assert math.isfinite(result["y"]), name


def test_a_variable_may_share_a_name_with_a_sympy_function():
    step = MathExpressionStep({"expressions": [{"out": "y", "expr": "beta*gamma + S - I"}]}, allocate_core())
    assert set(step.inputs()) == {"beta", "gamma", "S", "I"}
    assert step.update({"beta": 2.0, "gamma": 3.0, "S": 5.0, "I": 1.0})["y"] == pytest.approx(10.0)


@pytest.mark.parametrize("backend", ["sympy", "mpmath", "os"])
def test_only_numeric_backends_are_offered(backend):
    with pytest.raises(ValueError, match="functions"):
        MathExpressionStep({"expressions": [{"out": "y", "expr": "sin(a)"}], "functions": backend}, allocate_core())


def test_ordinary_expressions_still_work_through_the_gate():
    node = _step_node(
        [{"out": "z", "expr": "sin(a) + b*2 - (c/3)**2 + pi - pi"}],
        inputs={"a": ["a"], "b": ["b"], "c": ["c"]},
        outputs={"z": ["z"]},
    )
    end = _run({"a": 0.0, "b": 2.0, "c": 3.0, "z": 0.0}, node)
    assert end["z"] == pytest.approx(4.0 - 1.0)
