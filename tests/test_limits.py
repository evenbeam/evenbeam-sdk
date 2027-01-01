"""The largest requests of the labs."""

import pytest
from pydantic import TypeAdapter, ValidationError

from evenbeam_sdk.limits import Models, Name, Text, WorkLimit


class TestLimits:
    def test_a_text_over_the_limit_is_refused(self):
        TypeAdapter(Text).validate_python("a" * 200_000)
        with pytest.raises(ValidationError):
            TypeAdapter(Text).validate_python("a" * 200_001)
        with pytest.raises(ValidationError):
            TypeAdapter(Name).validate_python("a" * 301)

    def test_a_request_has_one_to_twenty_models(self):
        for models in ([], ["m"] * 21):
            with pytest.raises(ValidationError):
                TypeAdapter(Models).validate_python(models)

    def test_the_product_of_the_lists_counts(self):
        WorkLimit.check(20_000, 2)
        with pytest.raises(ValueError, match="answers"):
            WorkLimit.check(2_000, 20, 20, 20)
