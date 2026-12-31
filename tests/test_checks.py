import pytest

from app.checks import code_note, numbers_in, source_note
from tests.test_research import SearchResult

PYTHON = "Here:\n\n```python\n{}\n```\nDone."


@pytest.mark.parametrize(
    ("text", "numbers"),
    [
        ("Yes [1], and [2, 3].", {1, 2, 3}),
        ("Use `a[0]` and [the site](https://x.example)", set()),
        ("```py\nvalues[7]\nx = [8]\n```\nSee [2].", {2}),
        ("items[4] and [5](https://x.example)", set()),
    ],
)
def test_only_real_source_numbers_are_found(text, numbers):
    assert numbers_in(text) == numbers


def test_made_up_sources_are_reported():
    assert source_note("Fine [1] [2]", range(1, 3)) == ""
    assert "doesn't exist" in source_note("Hm [7]", range(1, 3))


def test_code_that_is_not_valid_is_reported():
    assert "syntax error in line 2" in code_note(PYTHON.format("x = 1\ndef broken(:\n    pass"))
    assert "JSON block is not valid" in code_note('```json\n{"a": 1,}\n```')


@pytest.mark.parametrize(
    "text",
    [
        PYTHON.format("import csv\n\nprint(list(csv.reader(['a,\"b,c\"'])))"),
        PYTHON.format(">>> 1 + 1\n2"),
        PYTHON.format("!pip install x"),
        "```js\nlet a = {\n```",
        '```json\n{"a": ...}\n```',
        "No code",
    ],
)
def test_nothing_is_said_about_code_that_looks_fine(text):
    assert code_note(text) == ""


def test_generated_code_is_never_run(tmp_path):
    file = tmp_path / "ran"
    assert code_note(PYTHON.format(f"open({str(file)!r}, 'w').close()")) == ""
    assert not file.exists()


def test_the_notes_reach_the_user(ask, models):
    models.answers["coding"] = PYTHON.format("def broken(:")
    assert "The code was not run" in ask("Write it", selectedAgent="coding")[-1][1]["answer"]
    models.answers["knowledge"] = "You get 99 days [9]."
    done = ask("Vacation?", selectedAgent="knowledge", documentIds=[1])[-1][1]
    assert "doesn't exist" in done["answer"]
    assert done["citations"] == []


def test_the_same_page_and_the_same_site_are_not_used_too_often(ask, models, services):
    async def search(query):
        pages = ["a?utm_source=x", "a/", "b", "c", "d", "e"]
        site = [SearchResult(p, f"https://www.one.example/{p}", "text") for p in pages]
        return [*site, SearchResult("Two", "https://two.example/", "text", "2026-12-01")]

    services.web.search = search
    models.answers["research"] = "All [1] [2] [3] [4]"
    done = ask("Search", selectedAgent="research")[-1][1]

    assert [s["title"] for s in done["sources"]] == ["a?utm_source=x", "b", "c", "Two"]
    assert 'published="2026-12-01"' in models.prompt("research")


def test_secrets_are_not_sent_to_the_search_service(ask, services):
    queries = []

    async def search(query):
        queries.append(query)
        return []

    services.web.search = search
    ask("Is sk-" + "a1B2" * 8 + " still valid?", selectedAgent="research")
    assert queries == ["Is [removed] still valid?"]
