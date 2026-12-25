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


def test_every_setting_has_one_place_in_the_new_layout():
    from html.parser import HTMLParser
    with open(PAGE, encoding="utf-8") as f:
        page = f.read()
    new = page[page.index("const NL_SETS = ["):page.index("const NL_COUNT")]
    placed = [i.strip('"') for part in re.findall(r"\[([^\[\]]*)\]", new) for i in re.findall(r'"[^"]*"', part)]
    placed = [i for i in placed if i not in ("side",)] + ["saved", "saveRow"]
    assert len(placed) == len(set(placed)) > 40
    # each control of the old panel: its row, or something round it, has a place
    aside = page[page.index('<aside class="right" id="setAside">'):page.index('<div id="nlGroups">')]
    stack, lost = [], []

    class P(HTMLParser):
        def handle_starttag(self, tag, attrs):
            a = dict(attrs)
            stack.append((tag, a))
            if tag in ("input", "select", "button", "textarea"):
                me = a.get("id")
                if f"^{me}" not in placed and me not in placed and not any(x.get("id") in placed for _, x in stack) \
                        and not any(f"^{x}" in placed for x in rows.get(len(stack), [])):
                    lost.append(me or a.get("data-d"))
            if tag == "input":
                stack.pop()

        def handle_endtag(self, tag):
            while stack and stack.pop()[0] != tag:
                pass
    rows = {}
    P().feed(aside)
    # the groups' own Reset stands in for the sections' resets; a slider's number box and Auto sit in its row
    assert set(lost) == {"placeReset", "vecReset", "resetColors", "scaleN", "colorsAuto", "outOpen"}
