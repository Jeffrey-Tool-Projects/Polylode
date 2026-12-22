"""The web guides (``docs/index.html``, ``docs/zh-TW/index.html``) as Markdown pages GitHub shows as they are.

    python tools/guide_markdown.py            # writes docs/guide.md and docs/zh-TW/guide.md
    python tools/guide_markdown.py --check    # says whether they are up to date

The HTML pages need a web server (GitHub Pages) to be read; the Markdown ones are read in the repository, so the README
links there.  Edit the HTML and run this: the Markdown is never edited by hand (``tests/test_guide.py`` compares them).
The headings keep the HTML's anchors.
"""
from __future__ import annotations

import argparse
import re
import sys
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
#: page → (its Markdown, the line over it)
PAGES = {
    "docs/index.html": ("docs/guide.md", "**English** · [繁體中文](zh-TW/guide.md) · [README](../README.md)"),
    "docs/zh-TW/index.html": ("docs/zh-TW/guide.md",
                              "[English](../guide.md) · **繁體中文** · [README](../i18n/README.zh-TW.md)"),
}
VOID = {"img", "br", "meta", "link", "source"}
#: between two of these a line break in the source is not a space
WIDE = "[\u3000-\u30ff\u3400-\u9fff\uff00-\uffef]"


class Node:
    def __init__(self, tag: str, attrs=()):
        self.tag, self.attrs, self.children = tag, dict(attrs), []

    @property
    def kind(self) -> str:
        return self.attrs.get("class", "")

    def find(self, tag: str) -> list["Node"]:
        found = []
        for child in self.children:
            if isinstance(child, Node):
                found += [child] if child.tag == tag else child.find(tag)
        return found


class _Tree(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.top = Node("")
        self.stack = [self.top]

    def handle_starttag(self, tag, attrs):
        node = Node(tag, attrs)
        self.stack[-1].children.append(node)
        if tag not in VOID:
            self.stack.append(node)

    def handle_endtag(self, tag):
        if tag in VOID:
            return
        if self.stack[-1].tag != tag:
            raise ValueError(f"line {self.getpos()[0]}: </{tag}> closes <{self.stack[-1].tag}>")
        self.stack.pop()

    def handle_data(self, data):
        self.stack[-1].children.append(data)


def _inline(node: Node, bold: bool = True) -> str:
    """The text of *node* on one line; *bold*: names of the window's controls are set bold."""
    said = []
    for child in node.children:
        if isinstance(child, str):
            said.append(re.sub(r"([<*_\[\]|\\])", r"\\\1", child))
            continue
        inner = _inline(child, bold)
        if child.tag == "code":
            said.append("`" + "".join(c for c in child.children if isinstance(c, str)) + "`")
        elif child.tag in ("b", "strong") or child.kind == "ui":
            said.append(f"**{inner.strip()}**" if bold else inner)
        elif child.tag == "a":
            said.append(f"[{inner}]({child.attrs['href']})")
        elif child.tag == "kbd":
            said.append(f"<kbd>{inner}</kbd>")
        elif child.tag == "br":
            said.append("<br>")
        else:
            said.append(inner)
    text = re.sub(rf"(?<={WIDE})\s*\n\s*(?={WIDE})", "", "".join(said))
    return re.sub(r"\s+", " ", text).strip() if node.tag in BLOCKS else re.sub(r"\s+", " ", text)


BLOCKS = {"p", "h1", "h2", "h3", "li", "td", "th", "div", "figcaption", "strong"}


def _figure(node: Node) -> str:
    said = _inline(node.find("figcaption")[0])
    videos = node.find("video")
    if videos:                                  # GitHub plays no video of the repository in a page: its picture links it
        poster, film = videos[0].attrs["poster"], videos[0].find("source")[0].attrs["src"]
        return f"[![{said}]({poster})]({film})\n\n*{said}*"
    image = node.find("img")[0].attrs
    return f"![{image['alt']}]({image['src']})\n\n*{said}*"


def _table(node: Node) -> str:
    rows = [[_inline(cell) for cell in row.children if isinstance(cell, Node)] for row in node.find("tr")]
    lines = ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join([lines[0], "|" + "---|" * len(rows[0]), *lines[1:]])


def markdown(html: str, over: str = "") -> str:
    """The guide page *html* as Markdown, *over* the line at its top."""
    tree = _Tree()
    tree.feed(html)
    main = tree.top.find("main")[0]
    blocks, stepping = [], False
    for node in main.children:
        if isinstance(node, str):
            if node.strip():
                raise ValueError(f"text outside a paragraph: {node.strip()[:60]!r}")
            continue
        if node.kind == "step":
            number = _inline(node.find("span")[0])
            title = _inline(node.find("strong")[0], bold=False)
            text = " ".join(_inline(p) for p in node.find("p"))
            line = f"{number}. **{title}**  \n   {text}"
            if stepping:
                blocks[-1] += "\n" + line
            else:
                blocks.append(line)
            stepping = True
            continue
        stepping = False
        if node.tag in ("h1", "h2", "h3"):
            anchor = f'<a id="{node.attrs["id"]}"></a>\n\n' if "id" in node.attrs else ""
            blocks.append(f"{anchor}{'#' * int(node.tag[1])} {_inline(node)}")
            if node.tag == "h1" and over:
                blocks.append(over)
        elif node.tag == "p":
            blocks.append(_inline(node))
        elif node.kind in ("note", "warn"):
            blocks.append(f"> [!{'NOTE' if node.kind == 'note' else 'WARNING'}]\n> {_inline(node)}")
        elif node.tag == "figure":
            blocks.append(_figure(node))
        elif node.tag == "table":
            blocks.append(_table(node))
        elif node.tag == "ul":
            blocks.append("\n".join(f"- {_inline(item)}" for item in node.find("li")))
        elif node.tag != "footer":
            raise ValueError(f"<{node.tag} class={node.kind!r}> has no Markdown here")
    return "\n\n".join(blocks) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="write nothing; exit 1 when a page is out of date")
    args = parser.parse_args()
    stale = []
    for page, (target, over) in PAGES.items():
        text = markdown((ROOT / page).read_text(encoding="utf-8"), over)
        path = ROOT / target
        if path.is_file() and path.read_text(encoding="utf-8") == text:
            continue
        stale.append(target)
        if not args.check:
            path.write_bytes(text.replace("\n", "\r\n").encode("utf-8"))
            print(f"wrote {target}")
    if args.check and stale:
        print("out of date: " + ", ".join(stale))
    return 1 if args.check and stale else 0


if __name__ == "__main__":
    sys.exit(main())
