"""The new layout has a place for everything the old one has."""
import os
import re

PAGE = os.path.join(os.path.dirname(__file__), "..", "tex2ldraw", "ui", "static", "index.html")


def test_every_tool_has_one_place_in_the_new_layout():
    with open(PAGE, encoding="utf-8") as f:
        page = f.read()
    tools = page[page.index('<span id="vecTools"'):page.index('<label class="row" id="fadeRow"')]
    ids = re.findall(r'<(?:button|input|span)[^>]*? id="(\w+)"', tools)
    ids = [i for i in ids if i not in ("vecTools", "vecFill")] + ["fillRow"]  # its label goes, with the tick in it
    new = page[page.index("const NL_GROUPS = ["):page.index("$(\"nlStrip\").innerHTML")]
    assert len(ids) > 30
    assert {i: new.count(f'"{i}"') for i in ids} == {i: 1 for i in ids}
