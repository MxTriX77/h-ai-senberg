from haisenberg.l2.text import Block, blocks

ROOTS = ("article", "main")

ARTICLE = """<html><head><title>Page title</title></head><body>
<div class="menu">Home About Contact</div>
<p>Text before the article.</p>
<article><h2>First</h2><p>Article text one.</p><h2>Second</h2><p>Article text two.</p></article>
<article><p>A second article.</p></article>
<p>Text after the article.</p>
</body></html>"""

MAIN = """<html><body>
<div>Sidebar text.</div>
<main><p>Main text.</p><article><p>Article inside main.</p></article></main>
<p>Text after main.</p>
</body></html>"""

NEITHER = """<html><body><h2>Only</h2><div>Menu text.</div><p>Body text.</p></body></html>"""


def test_article_keeps_only_the_first_article():
    assert blocks(ARTICLE, root_tags=ROOTS) == [Block(("First",), "Article text one."),
                                                Block(("Second",), "Article text two.")]


def test_main_keeps_only_its_text():
    assert blocks(MAIN, root_tags=ROOTS) == [Block((), "Main text."), Block((), "Article inside main.")]


def test_page_without_them_keeps_all_text():
    assert blocks(NEITHER, root_tags=ROOTS) == blocks(NEITHER) == [Block(("Only",), "Menu text."),
                                                                   Block(("Only",), "Body text.")]


def test_no_root_tags_no_change():
    text = " ".join(b.text for b in blocks(ARTICLE))
    assert "Text before the article." in text and "A second article." in text and "Home About Contact" in text
