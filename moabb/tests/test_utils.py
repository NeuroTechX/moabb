"""Regression tests for moabb.utils."""

import pytest

from moabb.utils import depreciated_alias


@pytest.mark.parametrize("target", [42, "not_callable", object()])
def test_depreciated_alias_rejects_non_function_or_class(target):
    """depreciated_alias validates type before reading __name__."""
    with pytest.raises(ValueError, match="Can only decorate functions and classes"):
        depreciated_alias("old_name", expire_version="2.0")(target)
