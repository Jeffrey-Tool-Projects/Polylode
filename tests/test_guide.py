"""The Markdown guides GitHub shows are the web guides, converted (``tools/guide_markdown.py``)."""
import importlib.util
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("guide_markdown", ROOT / "tools" / "guide_markdown.py")
guide = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guide)


@pytest.mark.parametrize("page", guide.PAGES)
def test_the_markdown_guide_is_up_to_date(page):
    target, over = guide.PAGES[page]
    text = (ROOT / target).read_text(encoding="utf-8")
    assert text == guide.markdown((ROOT / page).read_text(encoding="utf-8"), over), "run tools/guide_markdown.py"
    folder = (ROOT / target).parent
    for link in re.findall(r"\]\(([^)#]+)", text):
        assert "://" in link or (folder / link).is_file(), link


def test_blocks():
    page = """<main><h2 id="a">1. A</h2>
<div class="step"><span class="n">1</span><strong class="title">Press <span class="ui">Go</span></strong>
  <p>Keep <code>a|b_&lt;c&gt;</code> and x_y.</p></div>
<div class="step"><span class="n">2</span><strong class="title">T</strong><p>中文
  換行</p></div>
<div class="warn">Careful.</div>
<table><tr><th>K</th><th>V</th></tr><tr><td><kbd>F5</kbd></td><td><a href="#a">see</a></td></tr></table></main>"""
    assert guide.markdown(page) == ('<a id="a"></a>\n\n## 1. A\n\n1. **Press Go**  \n   Keep `a|b_<c>` and x\\_y.\n'
                                    "2. **T**  \n   中文換行\n\n> [!WARNING]\n> Careful.\n\n"
                                    "| K | V |\n|---|---|\n| <kbd>F5</kbd> | [see](#a) |\n")
