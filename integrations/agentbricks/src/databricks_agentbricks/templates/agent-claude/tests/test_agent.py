import pytest

from runtime.adapter import _question


def test_user_turn():
    assert _question([{"role": "user", "content": "Hello"}]) == "Hello"


def test_approval_is_unsupported():
    with pytest.raises(ValueError, match="approvals"):
        _question({"resume": {"approve": True}})
