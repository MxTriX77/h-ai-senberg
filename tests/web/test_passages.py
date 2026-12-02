from haisenberg.l1.store import Citation
from haisenberg.l2.store import PassageRecord
from haisenberg.verifier import SUPPORTED, quoted_support
from haisenberg.web.fetch import Page
from haisenberg.web.passages import WebPassageRecord, choose, page_passages

from .fixtures import ARTICLE_PAGE, FOOTER, MENU, PLAIN_PAGE, PROPERTIES, UNRELATED_PAGE, USES

URL = "https://chem.example.org/ethanol"


def fetched(body: str, content_type: str = "text/html", url: str = URL) -> Page:
    return Page(url, url, "2026-12-02", 200, content_type, body)


def test_article_page_two_sections_and_nothing_else():
    found = page_passages(fetched(ARTICLE_PAGE), "Ethanol facts", 1200)
    assert [(p.heading, p.text) for p in found] == [("Physical properties", PROPERTIES), ("Uses", USES)]
    text = " ".join(p.text for p in found)
    assert MENU not in text and FOOTER not in text and "tracker" not in text


TEASER_PAGE = f"""<html><body>
<aside><article><p>Related: methanol, the simplest alcohol, in our next issue.</p></article></aside>
<main><h2>Physical properties</h2><p>{PROPERTIES}</p><h2>Uses</h2><p>{USES}</p></main>
</body></html>"""


def test_teaser_article_does_not_hide_the_main_text():
    found = page_passages(fetched(TEASER_PAGE), "Ethanol facts", 1200)
    text = " ".join(p.text for p in found)
    assert PROPERTIES in text and USES in text  # the first root (the teaser) holds under a third: the whole page


def test_article_holding_most_of_the_text_is_kept_alone():
    page = ARTICLE_PAGE.replace("<article>", "<p>A short line outside the article, about the site.</p><article>")
    found = page_passages(fetched(page), "Ethanol facts", 1200)
    assert [(p.heading, p.text) for p in found] == [("Physical properties", PROPERTIES), ("Uses", USES)]


def test_headings_and_title_count_for_the_query():
    body = ("<h2>Ethanol</h2><p>It boils at 78.37 °C at sea level, as the tables of most handbooks give it for dry"
            " samples kept in sealed glass.</p>")
    (p,) = page_passages(fetched(body), "Chemistry notes", 1200)
    (kept,) = choose("ethanol boiling point", [p], 0.5, 4)  # the text alone shows one word of three
    assert kept.score == 2 / 3 and kept.text == p.text
    (titled,) = page_passages(fetched(body.replace("<h2>Ethanol</h2>", "")), "Ethanol", 1200)
    assert choose("ethanol boiling point", [titled], 0.5, 4)
    assert not choose("ethanol boiling point", [titled], 0.7, 4)


def test_host_and_date_do_not_count_for_the_query():
    (p,) = page_passages(fetched("<p>" + "Some text about nothing in particular, written at length. " * 3 + "</p>",
                                 url="https://boiling.example.org/2026"), "", 1200)
    assert p.title == "boiling.example.org" and choose("boiling 2026 point", [p], 0.1, 4)  # its title is its host
    (p,) = page_passages(fetched("<p>" + "Some text about nothing in particular, written at length. " * 3 + "</p>",
                                 url="https://boiling.example.org/2026"), "Notes", 1200)
    assert not choose("boiling 2026 point", [p], 0.1, 4)  # neither the host nor the fetch date


def test_record_fields_and_citation():
    first, second = page_passages(fetched(ARTICLE_PAGE), "Ethanol facts", 1200)
    assert first.web is True and first.domains == [] and first.collection == "chem.example.org"
    assert first.title == "Ethanol facts" and first.path == URL
    assert first.citation == Citation("web", "", "2026-12-02", "", {"url": URL, "passage": 1}, URL)
    assert second.citation.locator == {"url": URL, "passage": 2}
    assert first.label() == "Ethanol facts › Physical properties (web: chem.example.org, 2026-12-02)"
    assert first.to_dict()["web"] is True
    assert first.passage("query", 50).endswith("…")  # handed to a model like a literature passage


def test_no_title_uses_the_host():
    (p, _) = page_passages(fetched(ARTICLE_PAGE), "", 1200)
    assert p.label().startswith("chem.example.org › Physical properties (web: ")


def test_told_apart_from_a_literature_passage_by_the_mark():
    (web, _) = page_passages(fetched(ARTICLE_PAGE), "Ethanol facts", 1200)
    lit = PassageRecord("Ethanol", "", "Ethanol", PROPERTIES, -3.2, ["chemistry"], "Wikipedia",
                        Citation("wikipedia", "f.zim", "2026-01", "CC BY-SA", {"passage": 1}, URL))
    assert getattr(web, "web", False) is True and getattr(lit, "web", False) is False
    assert isinstance(web, PassageRecord)  # the judge and the tools take it as a literature passage


def test_quotable_by_the_claim_judge():
    (p, _) = page_passages(fetched(ARTICLE_PAGE), "Ethanol facts", 1200)
    sentence = "Ethanol boils at 78.37 °C at standard atmospheric pressure."
    assert quoted_support(sentence, sentence, p.text) == (SUPPORTED, "")


def test_plain_text_cut_without_headings():
    found = page_passages(fetched(PLAIN_PAGE, "text/plain"), "Ethanol", 1200)
    assert [(p.heading, p.text) for p in found] == [("", f"{PROPERTIES}\n{USES}")]  # paragraphs packed to the limit
    assert [(p.heading, p.text) for p in page_passages(fetched(PLAIN_PAGE, "text/plain"), "Ethanol", 600)] == [
        ("", PROPERTIES), ("", USES)]


def test_long_text_cut_at_the_limit():
    found = page_passages(fetched(PLAIN_PAGE * 4, "text/plain"), "Ethanol", 300)
    assert len(found) > 4 and all(len(p.text) <= 300 for p in found)
    assert [p.citation.locator["passage"] for p in found] == list(range(1, len(found) + 1))


def test_unrelated_page_gives_no_passage():
    found = page_passages(fetched(UNRELATED_PAGE), "Roses", 1200)
    assert found and choose("boiling point of ethanol", found, 0.5, 4) == []


def test_order_by_share_then_page_order():
    properties, uses = page_passages(fetched(ARTICLE_PAGE), "Ethanol facts", 1200)
    # uses: ethanol, solvent, fuel, antiseptic (4 of 4); properties: ethanol only (1 of 4)
    chosen = choose("ethanol solvent fuel antiseptic", [properties, uses], 0.25, 4)
    assert [p.heading for p in chosen] == ["Uses", "Physical properties"]
    assert [p.score for p in chosen] == [1.0, 0.25]
    assert choose("ethanol solvent fuel antiseptic", [properties, uses], 0.5, 4) == [chosen[0]]
    # equal shares keep the order they came in (page rank, then page order)
    assert [p.heading for p in choose("ethanol", [properties, uses], 0.5, 4)] == ["Physical properties", "Uses"]
    assert [p.heading for p in choose("ethanol", [uses, properties], 0.5, 4)] == ["Uses", "Physical properties"]
    assert len(choose("ethanol", [properties, uses], 0.5, 1)) == 1


def test_passages_are_web_records():
    assert all(isinstance(p, WebPassageRecord) for p in page_passages(fetched(ARTICLE_PAGE), "t", 1200))
