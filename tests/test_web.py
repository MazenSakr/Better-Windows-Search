from bws.config import Settings
from bws.web import DEFAULT_WEB_SEARCH, as_address, web_url


def test_plain_words_become_a_search():
    assert web_url("weather in cairo") == "https://www.google.com/search?q=weather+in+cairo"


def test_query_is_escaped_and_whitespace_collapsed():
    url = web_url("  c++  &  rust?  ")
    assert url == "https://www.google.com/search?q=c%2B%2B+%26+rust%3F"


def test_other_search_engines_and_templates_without_placeholder():
    assert web_url("cats", "https://www.bing.com/search?q={query}") == "https://www.bing.com/search?q=cats"
    assert web_url("cats", "https://duckduckgo.com/?q=") == "https://duckduckgo.com/?q=cats"


def test_off_or_nothing_typed():
    assert web_url("cats", "") is None
    assert web_url("   ") is None


def test_addresses_are_opened_directly():
    assert web_url("github.com") == "https://github.com"
    assert web_url("www.example.xyz/page?a=1") == "https://www.example.xyz/page?a=1"
    assert web_url("http://localhost:8080/x") == "http://localhost:8080/x"
    assert as_address("news.ycombinator.com/item?id=1") == "https://news.ycombinator.com/item?id=1"


def test_file_names_are_searched_not_opened():
    for name in ("report.pdf", "notes.txt", "setup.exe", "photo.jpeg", "main.py"):
        assert as_address(name) is None, name
        assert web_url(name).startswith("https://www.google.com/search?q=")


def test_text_with_spaces_is_never_an_address():
    assert as_address("go to github.com") is None


def test_setting_default():
    assert Settings().web_search == DEFAULT_WEB_SEARCH
