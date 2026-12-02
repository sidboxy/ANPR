"""Generate the Markdown code reference in ``docs/api`` from the source code's docstrings.

The reference is never written by hand: every page is rebuilt from the package's module,
class and function docstrings (Google style) and from the ``argparse`` definitions of the
command-line scripts, so it cannot drift from the code. Sources are parsed with :mod:`ast`;
nothing is imported, so the generator needs none of the heavy dependencies (torch, TensorRT,
PaddleOCR) and runs in either environment.

Example:
    python scripts/build_api_docs.py

Outputs (in ``--out``, default ``docs/api``):
    README.md               index: packages, modules, one-line summaries
    anpr.<package>.md       one page per sub-package: modules, constants, classes, functions
    cli.md                  every script: purpose, usage, options table
"""

from __future__ import annotations

import argparse
import ast
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

REPO = Path(__file__).resolve().parents[1]
PACKAGE = REPO / "src" / "anpr"

#: Sub-packages in data-flow order, with the report/guide section that explains them.
PACKAGES: Dict[str, str] = {
    "": "Shared taxonomy and box geometry",
    "data": "Detection data pipeline: VOC parsing, auto-labelling, review, cleaning, splits, EDA",
    "detection": "Detector wrappers: COCO-pretrained (labelling) and fine-tuned (inference)",
    "inference": "Two-stage inference, TensorRT runtime and the GPU video pipeline",
    "recognition": "Plate OCR: crops, labels, datasets, models, metrics, TensorRT OCR, voting",
    "tracking": "Car tracking and per-car plate aggregation",
    "evaluation": "Detection metrics and the end-to-end video benchmark",
    "utils": "Plots, overlays and Markdown helpers",
}

#: Google-style docstring section headers converted to Markdown headings.
SECTIONS = (
    "Args",
    "Arguments",
    "Attributes",
    "Returns",
    "Yields",
    "Raises",
    "Example",
    "Examples",
    "Note",
    "Notes",
    "Keys",
    "Outputs",
)
_SECTION_RE = re.compile(r"^({}):\s*$".format("|".join(SECTIONS)))
_ROLE_RE = re.compile(r":(?:func|class|mod|meth|data|attr|obj|exc):`~?([^`]+)`")


# --------------------------------------------------------------------------------------------
# Docstring -> Markdown
# --------------------------------------------------------------------------------------------


def inline_markup(text: str) -> str:
    """Convert reStructuredText inline markup to Markdown.

    ``code`` becomes `code`, and Sphinx roles such as :func:`~anpr.geometry.iou` become
    `iou` (the ``~`` keeps only the last name, as in Sphinx).

    Example:
        >>> inline_markup("see :func:`~anpr.geometry.iou` and ``x``")
        'see `iou` and `x`'
    """

    def role(match: re.Match) -> str:
        target = match.group(1)
        return f"`{target.split('.')[-1] if match.group(0).count('~') else target}`"

    return _ROLE_RE.sub(role, text).replace("``", "`")


def _dedent_block(lines: List[str]) -> List[str]:
    indents = [len(x) - len(x.lstrip()) for x in lines if x.strip()]
    cut = min(indents) if indents else 0
    return [x[cut:] for x in lines]


def docstring_to_markdown(doc: Optional[str]) -> str:
    """Render a Google-style docstring as Markdown.

    Summary and prose paragraphs are kept, section headers (``Args:``, ``Returns:``,
    ``Example:`` ...) become bold labels, ``name: description`` entries become a bullet list
    with the name in code style, and example sections and doctest lines become Python code
    blocks. Literal blocks introduced by ``::`` are kept as code blocks.
    """
    if not doc:
        return "_No docstring._"
    lines = doc.expandtabs().splitlines()
    out: List[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        header = _SECTION_RE.match(line.strip())
        if header and (len(line) - len(line.lstrip())) == 0:
            name = header.group(1)
            body: List[str] = []
            i += 1
            while i < len(lines) and (not lines[i].strip() or lines[i].startswith((" ", "\t"))):
                body.append(lines[i])
                i += 1
            while body and not body[-1].strip():
                body.pop()
            body = _dedent_block(body)
            out.append(f"**{name}**")
            out.append("")
            if name in ("Example", "Examples"):
                shell = any(b.lstrip().startswith(("python ", "pip ", "$ ")) for b in body)
                out += ["```bash" if shell else "```python", *body, "```"]
            else:
                out += _entries(body)
            out.append("")
            continue
        if line.rstrip().endswith("::"):  # reST literal block
            out.append(inline_markup(line.rstrip()[:-1].rstrip() + ":"))
            i += 1
            block: List[str] = []
            while i < len(lines) and (not lines[i].strip() or lines[i].startswith((" ", "\t"))):
                block.append(lines[i])
                i += 1
            while block and not block[-1].strip():
                block.pop()
            out += ["", "```text", *_dedent_block([b for b in block if b is not None]), "```", ""]
            continue
        nxt = next((x for x in lines[i + 1 :] if x.strip()), "")
        indent = len(line) - len(line.lstrip())
        if (
            line.rstrip().endswith(":")
            and line.strip()
            and len(nxt) - len(nxt.lstrip()) >= indent + 4
        ):  # an indented listing after "...:" (commands, file trees)
            out.append(inline_markup(line))
            i += 1
            block = []
            while i < len(lines) and (
                not lines[i].strip() or len(lines[i]) - len(lines[i].lstrip()) > indent
            ):
                block.append(lines[i])
                i += 1
            while block and not block[-1].strip():
                block.pop()
            body = _dedent_block(block)
            shell = any(b.lstrip().startswith(("python ", "pip ")) for b in body)
            out += ["", "```bash" if shell else "```text", *body, "```", ""]
            continue
        if line.lstrip().startswith(">>>"):
            block = []
            while i < len(lines) and lines[i].strip():
                block.append(lines[i])
                i += 1
            out += ["```python", *_dedent_block(block), "```"]
            continue
        out.append(inline_markup(line))
        i += 1
    return "\n".join(out).strip()


def _entries(body: List[str]) -> List[str]:
    """``name: text`` items (with indented continuation lines) -> Markdown bullets."""
    items: List[str] = []
    entry = re.compile(r"^(\*{0,2}[\w.\[\], ()*|-]+?)(\s*\([^)]*\))?:\s+(.*)$")
    for raw in body:
        if not raw.strip():
            continue
        if not raw.startswith(" "):
            m = entry.match(raw)
            if m:
                name, typ, text = m.group(1), m.group(2) or "", m.group(3)
                items.append(f"- `{name.strip()}`{typ}: {inline_markup(text)}")
                continue
            items.append(f"- {inline_markup(raw.strip())}")
            continue
        if items:
            items[-1] += " " + inline_markup(raw.strip())
        else:
            items.append(inline_markup(raw.strip()))
    return items


# --------------------------------------------------------------------------------------------
# Source -> model
# --------------------------------------------------------------------------------------------


@dataclass
class Member:
    """A documented module member (function, class, method or constant)."""

    kind: str
    name: str
    signature: str
    doc: Optional[str]
    fields: List[tuple] = field(default_factory=list)
    methods: List[Member] = field(default_factory=list)


def signature(node: ast.AST) -> str:
    """Source-accurate signature of a function or method (annotations and defaults kept)."""
    text = f"def {node.name}({ast.unparse(node.args)})"  # type: ignore[attr-defined]
    if node.returns is not None:  # type: ignore[attr-defined]
        text += f" -> {ast.unparse(node.returns)}"  # type: ignore[attr-defined]
    prefix = "async " if isinstance(node, ast.AsyncFunctionDef) else ""
    return prefix + text


def _is_dataclass(node: ast.ClassDef) -> bool:
    return any(
        (isinstance(d, ast.Name) and d.id == "dataclass")
        or (isinstance(d, ast.Call) and getattr(d.func, "id", "") == "dataclass")
        for d in node.decorator_list
    )


def _comment_above(source_lines: List[str], lineno: int) -> str:
    """The ``#:`` comment block directly above line ``lineno`` (1-based), if any."""
    out: List[str] = []
    i = lineno - 2
    while i >= 0 and source_lines[i].strip().startswith("#:"):
        out.insert(0, source_lines[i].strip()[2:].strip())
        i -= 1
    return " ".join(out)


def parse_module(path: Path) -> dict:
    """Module docstring, public constants, classes (with fields and methods) and functions."""
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    tree = ast.parse(text)
    constants, classes, functions = [], [], []
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = [t.id for t in targets if isinstance(t, ast.Name)]
            for name in names:
                if name.isupper() and not name.startswith("_") and node.value is not None:
                    value = ast.unparse(node.value)
                    if len(value) > 90:
                        value = value[:87] + "..."
                    constants.append((name, value, _comment_above(lines, node.lineno)))
        elif isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef)
        ) and not node.name.startswith("_"):
            functions.append(
                Member("function", node.name, signature(node), ast.get_docstring(node))
            )
        elif isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
            bases = ", ".join(ast.unparse(b) for b in node.bases)
            member = Member(
                "class",
                node.name,
                f"class {node.name}({bases})" if bases else f"class {node.name}",
                ast.get_docstring(node),
            )
            for item in node.body:
                if (
                    _is_dataclass(node)
                    and isinstance(item, ast.AnnAssign)
                    and isinstance(item.target, ast.Name)
                    and not item.target.id.startswith("_")
                ):
                    default = ast.unparse(item.value) if item.value is not None else ""
                    member.fields.append((item.target.id, ast.unparse(item.annotation), default))
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
                    not item.name.startswith("_") or item.name == "__call__"
                ):
                    deco = [ast.unparse(d) for d in item.decorator_list]
                    kind = "property" if "property" in deco else "method"
                    if "staticmethod" in deco:
                        kind = "staticmethod"
                    if "classmethod" in deco:
                        kind = "classmethod"
                    member.methods.append(
                        Member(kind, item.name, signature(item), ast.get_docstring(item))
                    )
            classes.append(member)
    return {
        "path": path,
        "doc": ast.get_docstring(tree),
        "constants": constants,
        "classes": classes,
        "functions": functions,
        "lines": len(lines),
    }


def module_name(path: Path) -> str:
    """Dotted import name of a package source file."""
    rel = path.relative_to(REPO / "src").with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def summary_line(doc: Optional[str]) -> str:
    """First sentence/line of a docstring, Markdown-converted."""
    return inline_markup((doc or "").strip().splitlines()[0]) if doc else ""


# --------------------------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------------------------

GENERATED = (
    "<!-- Generated by scripts/build_api_docs.py from the source docstrings. "
    "Do not edit by hand: edit the docstring and re-run the script. -->"
)


def _anchor(name: str) -> str:
    return re.sub(r"[^a-z0-9_-]", "", name.lower().replace(".", "").replace(" ", "-"))


def render_member(member: Member, level: int) -> List[str]:
    """Markdown for one class or function (and a class's fields and methods)."""
    h = "#" * level
    out = [f"{h} `{member.name}`", "", "```python", member.signature, "```", ""]
    out += [docstring_to_markdown(member.doc), ""]
    if member.fields:
        out += ["| Field | Type | Default |", "|---|---|---|"]
        for name, typ, default in member.fields:
            out.append(f"| `{name}` | `{typ}` | {f'`{default}`' if default else '*required*'} |")
        out.append("")
    for meth in member.methods:
        out += [
            f"{h}# `{member.name}.{meth.name}`"
            + (f" ({meth.kind})" if meth.kind != "method" else ""),
            "",
        ]
        out += ["```python", meth.signature, "```", "", docstring_to_markdown(meth.doc), ""]
    return out


def render_package(package: str, modules: Sequence[dict]) -> str:
    """One Markdown page for a sub-package."""
    dotted = "anpr" + (f".{package}" if package else "")
    out = [GENERATED, "", f"# `{dotted}`", "", PACKAGES[package], ""]
    init = PACKAGE / package / "__init__.py" if package else PACKAGE / "__init__.py"
    if init.exists():
        doc = ast.get_docstring(ast.parse(init.read_text(encoding="utf-8")))
        if doc and package:
            out += [inline_markup(doc), ""]
    out += ["| Module | Summary | Lines |", "|---|---|---|"]
    for mod in modules:
        name = module_name(mod["path"])
        out.append(
            f"| [`{name}`](#{_anchor(name)}) | {summary_line(mod['doc'])} | {mod['lines']} |"
        )
    out.append("")
    for mod in modules:
        name = module_name(mod["path"])
        rel = mod["path"].relative_to(REPO).as_posix()
        out += ["---", "", f"## {name}", "", f"Source: [`{rel}`](../../{rel})", ""]
        out += [docstring_to_markdown(mod["doc"]), ""]
        if mod["constants"]:
            out += ["### Constants", "", "| Name | Value | Meaning |", "|---|---|---|"]
            for cname, value, comment in mod["constants"]:
                safe = value.replace("|", "\\|")
                out.append(f"| `{cname}` | `{safe}` | {inline_markup(comment)} |")
            out.append("")
        if mod["classes"]:
            out += ["### Classes", ""]
            for cls in mod["classes"]:
                out += render_member(cls, 4)
        if mod["functions"]:
            out += ["### Functions", ""]
            for fn in mod["functions"]:
                out += render_member(fn, 4)
    return "\n".join(out).rstrip() + "\n"


def parse_cli(path: Path) -> List[dict]:
    """``add_argument`` calls of a script: flags, default, type, choices, help."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    options = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_argument"
        ):
            flags = [a.value for a in node.args if isinstance(a, ast.Constant)]
            kw = {k.arg: ast.unparse(k.value) for k in node.keywords if k.arg}
            help_node = next((k.value for k in node.keywords if k.arg == "help"), None)
            help_text = ""
            if isinstance(help_node, ast.Constant):
                help_text = str(help_node.value)
            elif help_node is not None:  # implicit concatenation of literals
                try:
                    help_text = str(ast.literal_eval(help_node))
                except ValueError:
                    help_text = ast.unparse(help_node)
            options.append({**kw, "flags": flags, "help": help_text})
    return options


def render_cli(scripts: Sequence[Path]) -> str:
    """The command-line reference page."""
    out = [
        GENERATED,
        "",
        "# Command-line reference",
        "",
        "Every pipeline step is a script in `scripts/` that parses arguments and calls the "
        "`anpr` package. Run `python scripts/<name>.py --help` for the same information.",
        "",
        "| Script | Purpose |",
        "|---|---|",
    ]
    parsed = []
    for path in scripts:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        doc = ast.get_docstring(tree)
        parsed.append((path, doc))
        out.append(f"| [`{path.name}`](#{_anchor(path.stem)}) | {summary_line(doc)} |")
    out.append("")
    for path, doc in parsed:
        rel = path.relative_to(REPO).as_posix()
        out += ["---", "", f"## {path.stem}", "", f"Source: [`{rel}`](../../{rel})", ""]
        out += [docstring_to_markdown(doc), ""]
        options = parse_cli(path)
        if options:
            out += ["**Options**", "", "| Option | Default | Description |", "|---|---|---|"]
            for opt in options:
                flags = ", ".join(f"`{f}`" for f in opt["flags"])
                default = opt.get("default", "")
                if opt.get("action") in ("'store_true'", '"store_true"'):
                    default = "off (flag)"
                extra = []
                if "choices" in opt:
                    extra.append(f"choices: `{opt['choices']}`")
                if "nargs" in opt:
                    extra.append(f"nargs: `{opt['nargs']}`")
                if opt.get("required") == "True":
                    extra.append("required")
                desc = " ".join(
                    [inline_markup(opt.get("help", "")).replace("|", "\\|")]
                    + [f"({', '.join(extra)})"] * bool(extra)
                ).strip()
                dflt = f"`{default}`".replace("|", "\\|") if default else ""
                out.append(f"| {flags} | {dflt} | {desc} |")
            out.append("")
    return "\n".join(out).rstrip() + "\n"


def render_index(by_package: Dict[str, List[dict]], scripts: Sequence[Path]) -> str:
    """``docs/api/README.md``: every package and module with its summary."""
    n_modules = sum(len(v) for v in by_package.values())
    n_members = sum(
        len(m["classes"]) + len(m["functions"]) for mods in by_package.values() for m in mods
    )
    out = [
        GENERATED,
        "",
        "# API reference",
        "",
        f"Code reference for the `anpr` package: {n_modules} modules, {n_members} public classes "
        f"and functions, and {len(scripts)} command-line scripts. Every entry is the docstring of "
        "the code itself (Google style), with the exact signature. Packages are listed in "
        "data-flow order.",
        "",
        "Regenerate after any code change: `python scripts/build_api_docs.py`.",
        "",
    ]
    for package, modules in by_package.items():
        dotted = "anpr" + (f".{package}" if package else "")
        page = f"{dotted}.md"
        out += [
            f"## [`{dotted}`]({page})",
            "",
            PACKAGES[package],
            "",
            "| Module | Summary |",
            "|---|---|",
        ]
        for mod in modules:
            name = module_name(mod["path"])
            out.append(f"| [`{name}`]({page}#{_anchor(name)}) | {summary_line(mod['doc'])} |")
        out.append("")
    out += [
        "## [Command-line scripts](cli.md)",
        "",
        "One script per pipeline step; options tables generated from `argparse`.",
        "",
    ]
    return "\n".join(out).rstrip() + "\n"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--out", type=Path, default=REPO / "docs" / "api", help="Output folder.")
    return p.parse_args()


def main() -> None:
    """Parse every package module and script and write the reference pages."""
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    by_package: Dict[str, List[dict]] = {}
    for package in PACKAGES:
        folder = PACKAGE / package if package else PACKAGE
        files = sorted(
            p
            for p in folder.glob("*.py")
            if p.name != "__init__.py" and "third_party" not in p.parts
        )
        by_package[package] = [parse_module(p) for p in files]
    for package, modules in by_package.items():
        dotted = "anpr" + (f".{package}" if package else "")
        (args.out / f"{dotted}.md").write_text(render_package(package, modules), encoding="utf-8")
    scripts = sorted((REPO / "scripts").glob("*.py"))
    (args.out / "cli.md").write_text(render_cli(scripts), encoding="utf-8")
    (args.out / "README.md").write_text(render_index(by_package, scripts), encoding="utf-8")
    print(f"wrote {len(by_package) + 2} pages to {args.out.relative_to(REPO)}")


if __name__ == "__main__":
    main()
