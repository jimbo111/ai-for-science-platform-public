"""canonicalize (the scheduler's idempotency-key form): numpy time scalars keep their unit,
and str/int/float subclasses reduce to the base value without running their overrides."""
import numpy as np

from aiscience.reasoning.scheduler import Experiment, canonicalize


def _key(params):
    return Experiment(domain="d", simulator_id="s", params=params).idempotency_key


def test_numpy_timedelta_units_do_not_share_a_key():
    # before: .item() dropped the unit, so 5 ns, 5 ps and the int 5 all canonicalised to 5
    ns, ps = np.timedelta64(5, "ns"), np.timedelta64(5, "ps")
    keys = {_key({"t": ns}), _key({"t": ps}), _key({"t": 5})}
    assert len(keys) == 3
    assert canonicalize(ns) != canonicalize(ps) != canonicalize(5)


def test_numpy_datetime_keeps_its_unit_and_differs_from_int_and_date():
    import datetime as dt
    ns = np.datetime64(5, "ns")
    assert canonicalize(ns) != canonicalize(5)                       # before: both 5
    assert canonicalize(ns) != canonicalize(np.datetime64(5, "us"))
    day = np.datetime64("2020-01-01", "D")
    assert canonicalize(day) != canonicalize(dt.date(2020, 1, 1))    # before: equal via .item()


def test_nat_is_not_none():
    # before: NaT.item() is None, so NaT and None shared a key
    assert canonicalize(np.datetime64("NaT")) != canonicalize(None)
    assert canonicalize(np.timedelta64("NaT")) != canonicalize(None)
    assert canonicalize(np.datetime64("NaT")) != canonicalize(np.timedelta64("NaT"))


def test_time_scalar_and_zero_dim_array_agree_and_are_deterministic():
    t = np.timedelta64(5, "ns")
    assert canonicalize(t) == canonicalize(np.array(t)) == canonicalize(np.timedelta64(5, "ns"))
    # other numpy scalars still reduce to the Python value
    assert canonicalize(np.int64(5)) == canonicalize(5)
    assert canonicalize(np.float64(0.5)) == canonicalize(0.5)


def test_time_arrays_keep_their_unit():
    a = np.array([5, 6], dtype="timedelta64[ns]")
    b = np.array([5, 6], dtype="timedelta64[ps]")
    assert canonicalize(a) != canonicalize(b)


def test_str_int_float_subclasses_reduce_to_the_base_value_not_their_overrides():
    class S(str):
        def __str__(self):
            return "override"

    class I(int):
        def __int__(self):
            return 7

    class F(float):
        def __float__(self):
            return 9.0

    # before: str()/int()/float() ran the subclass overrides ('override', 7, 9.0)
    assert canonicalize(S("a")) == "a" and type(canonicalize(S("a"))) is str
    assert canonicalize(I(3)) == 3 and type(canonicalize(I(3))) is int
    assert canonicalize(F(1.5)) == 1.5 and type(canonicalize(F(1.5))) is float
    assert _key({"x": S("a")}) == _key({"x": "a"})
