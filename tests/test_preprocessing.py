import pytest

from src.preprocessing import clean_text


@pytest.mark.parametrize(
    ("raw", "cleaned"),
    [
        ("  Hello \n  WORLD ", "hello world"),
        ("See https://example.com/a?b=1 now", "see now"),
        ("Mail me@example.com or @friend", "mail or"),
        ("I am 25, ok!", "i am , ok!"),
        ("<p>One &amp; two</p>", "one two"),
        ("don't", "don t"),
        ("Good 🙂", "good slightlysmilingface"),
        ("Привет, МИР… Ёлка", "привет, мир... ёлка"),
        ("123 @user", ""),
    ],
)
def test_clean_text(raw, cleaned):
    assert clean_text(raw) == cleaned
