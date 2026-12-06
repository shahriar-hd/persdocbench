"""Table tree distance and page Markdown scores."""

from __future__ import annotations

import html
import re
from collections import defaultdict
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import Any

from rapidfuzz.distance import Levenshtein

from .text_metrics import VARIANTS, Contribution, chrf3, digit_swaps, normalize

TABLE_HTML = re.compile(r"<table\b.*?</table\s*>", re.I | re.S)
PIPE_RULE = re.compile(r"^\s*\|?\s*:?-{3,}:?(?:\s*\|\s*:?-{3,}:?)+\s*\|?\s*$")


@dataclass(frozen=True)
class Cell:
    row: int
    col: int
    rowspan: int
    colspan: int
    text: str
    tag: str = "td"


Table = list[Cell]


class TableParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.cells: Table = []
        self.occupied: set[tuple[int, int]] = set()
        self.row = -1
        self.col = 0
        self.pending: list[str] | None = None
        self.span = (1, 1)
        self.tag = ""
        self.started = False
        self.finished = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "table":
            if self.started:
                raise ValueError("Nested table")
            self.started = True
        elif tag == "tr":
            self.finish_cell()
            self.row += 1
            self.col = 0
        elif tag in ("td", "th"):
            self.finish_cell()
            if self.row < 0:
                raise ValueError("Table cell outside a row")
            values = dict(attrs)
            self.span = (int(values.get("rowspan") or 1), int(values.get("colspan") or 1))
            if not all(1 <= value <= 100 for value in self.span):
                raise ValueError("Invalid table span")
            self.tag = tag
            self.pending = []
        elif tag == "br" and self.pending is not None:
            self.pending.append(" ")

    def handle_endtag(self, tag: str) -> None:
        if tag in ("td", "th", "tr", "table"):
            self.finish_cell()
        if tag == "table":
            self.finished = True

    def handle_data(self, data: str) -> None:
        if self.pending is not None:
            self.pending.append(data)

    def finish_cell(self) -> None:
        if self.pending is None:
            return
        rowspan, colspan = self.span
        while (self.row, self.col) in self.occupied:
            self.col += 1
        positions = {
            (row, col)
            for row in range(self.row, self.row + rowspan)
            for col in range(self.col, self.col + colspan)
        }
        if positions & self.occupied:
            raise ValueError("Overlapping table cells")
        self.cells.append(
            Cell(self.row, self.col, rowspan, colspan, "".join(self.pending), self.tag)
        )
        self.occupied.update(positions)
        self.col += colspan
        self.pending = None


def pipe_cells(line: str) -> list[str]:
    return [
        value.replace(r"\|", "|").strip()
        for value in re.split(r"(?<!\\)\|", line.strip().strip("|"))
    ]


def markdown_tables(text: str) -> tuple[list[Table], str, int]:
    tables: list[Table] = []
    parse_failures = 0
    found = list(TABLE_HTML.finditer(text))
    for match in found:
        parser = TableParser()
        try:
            parser.feed(match[0])
            parser.close()
            if not parser.finished or not parser.cells:
                raise ValueError("Empty or incomplete table")
            tables.append(parser.cells)
        except ValueError:
            parse_failures += 1
    text_without_html = TABLE_HTML.sub("\n", text)
    parse_failures += len(re.findall(r"<table\b", text_without_html, re.I))
    lines = text_without_html.splitlines()
    remaining = []
    index = 0
    while index < len(lines):
        if (
            index + 1 < len(lines)
            and "|" in lines[index]
            and PIPE_RULE.fullmatch(lines[index + 1])
        ):
            rows = [pipe_cells(lines[index])]
            index += 2
            while index < len(lines) and "|" in lines[index] and lines[index].strip():
                rows.append(pipe_cells(lines[index]))
                index += 1
            tables.append(
                [
                    Cell(row, col, 1, 1, value, "th" if row == 0 else "td")
                    for row, values in enumerate(rows)
                    for col, value in enumerate(values)
                ]
            )
        else:
            remaining.append(lines[index])
            index += 1
    return tables, "\n".join(remaining), parse_failures


def sidecar_tables(data: list[dict[str, Any]]) -> list[Table]:
    return [
        [
            Cell(
                cell["row"],
                cell.get("column", cell.get("col")),
                cell.get("rowspan", 1),
                cell.get("colspan", 1),
                cell.get("text_raw", ""),
                "th" if cell.get("is_header") else "td",
            )
            for cell in record["cells"]
        ]
        for record in data
    ]


Node = tuple[str, int, int, str]


def tree(table: Table, variant: str) -> tuple[list[Node], list[int]]:
    """Produce a postorder tree with one-based leftmost-descendant indexes."""
    by_row: dict[int, Table] = defaultdict(list)
    for cell in sorted(table, key=lambda value: (value.row, value.col)):
        by_row[cell.row].append(cell)
    nodes: list[Node] = [("", 0, 0, "")]
    leftmost = [0]
    for row in sorted(by_row):
        first = len(nodes)
        for cell in by_row[row]:
            leftmost.append(len(nodes))
            nodes.append(
                (cell.tag, cell.rowspan, cell.colspan, normalize(cell.text, variant))
            )
        nodes.append(("tr", 0, 0, ""))
        leftmost.append(first)
    nodes.append(("table", 0, 0, ""))
    leftmost.append(1)
    return nodes, leftmost


def teds(reference: Table, prediction: Table, variant: str, *, structure: bool) -> float:
    """Ordered tree edit distance with unit insertion/deletion and TEDS rename costs."""
    ref, left = tree(reference, variant)
    pred, right = tree(prediction, variant)
    distances = [[0.0] * len(pred) for _ in ref]
    ref_roots = sorted(
        {value: index for index, value in enumerate(left) if index}.values()
    )
    pred_roots = sorted(
        {value: index for index, value in enumerate(right) if index}.values()
    )
    for root_i in ref_roots:
        start_i = left[root_i]
        for root_j in pred_roots:
            start_j = right[root_j]
            forest = [[float(x) for x in range(root_j - start_j + 2)]]
            forest.extend(
                [float(y), *([0.0] * (root_j - start_j + 1))]
                for y in range(1, root_i - start_i + 2)
            )
            for i in range(start_i, root_i + 1):
                y = i - start_i + 1
                for j in range(start_j, root_j + 1):
                    x = j - start_j + 1
                    step = min(forest[y - 1][x] + 1, forest[y][x - 1] + 1)
                    if left[i] == start_i and right[j] == start_j:
                        cost = float(ref[i][:3] != pred[j][:3])
                        if not structure and cost == 0:
                            a, b = ref[i][3], pred[j][3]
                            cost = Levenshtein.distance(a, b) / max(1, len(a), len(b))
                        distances[i][j] = forest[y][x] = min(
                            step, forest[y - 1][x - 1] + cost
                        )
                    else:
                        forest[y][x] = min(
                            step,
                            forest[left[i] - start_i][right[j] - start_j]
                            + distances[i][j],
                        )
    return max(0.0, 1 - distances[-1][-1] / (max(len(ref), len(pred)) - 1))


def cell_keys(table: Table, variant: str) -> set[tuple[int, int, int, int, str]]:
    return {
        (cell.row, cell.col, cell.rowspan, cell.colspan, normalize(cell.text, variant))
        for cell in table
    }


def table_metrics(
    references: list[Table],
    predictions: list[Table],
    failures: int,
) -> dict[str, Contribution]:
    count = max(len(references), len(predictions) + failures)
    result: dict[str, Contribution] = {"table_parse_failures": (failures, 1)}
    for variant in VARIANTS:
        ted = structural = jaccard = 0.0
        for ref, pred in zip(references, predictions, strict=False):
            ted += teds(ref, pred, variant, structure=False)
            if variant == "strict":
                structural += teds(ref, pred, variant, structure=True)
            left, right = cell_keys(ref, variant), cell_keys(pred, variant)
            jaccard += len(left & right) / max(1, len(left | right))
        result[f"TEDS/{variant}/macro"] = (ted / count if count else 1, 1)
        result[f"cell_jaccard/{variant}/macro"] = (jaccard / count if count else 1, 1)
        if variant == "strict":
            result["S-TEDS/macro"] = (structural / count if count else 1, 1)
    swaps = 0.0
    digits = 0
    for index, table in enumerate(references):
        guessed = (
            {(cell.row, cell.col): cell.text for cell in predictions[index]}
            if index < len(predictions)
            else {}
        )
        for cell in table:
            numerator, denominator = digit_swaps(
                cell.text, guessed.get((cell.row, cell.col), "")
            )
            swaps += numerator
            digits += denominator
    result["table_digit_swap_rate/L2_digits/micro"] = (swaps, digits)
    return result


def markdown_text(markdown: str, variant: str) -> str:
    text = html.unescape(re.sub(r"<[a-z/][^>]*>", " ", markdown, flags=re.I))
    text = re.sub(r"!?(?:\[)([^\]]+)(?:\])\([^)]*\)", r"\1", text)
    text = re.sub(r"(?m)^\s{0,3}(?:#{1,6}\s+|>\s*|[-*+]\s+)", "", text)
    text = re.sub(
        r"<\|[^>]+\|>|(?m:^\s*```[^\n]*$)|\*\*|__|(?<!\w)[*_]|[*_](?!\w)", "", text
    )
    return normalize(text, variant)


def markdown_metrics(
    reference: str,
    prediction: str,
    order_error: float | None,
) -> dict[str, Contribution]:
    ref_tables, ref_text, ref_errors = markdown_tables(reference)
    pred_tables, pred_text, pred_errors = markdown_tables(prediction)
    if ref_errors:
        raise ValueError("Invalid table in Markdown reference")
    tables = table_metrics(ref_tables, pred_tables, pred_errors)
    result = {}
    for variant in VARIANTS:
        # chrF ignores whitespace, including paragraph boundaries.
        text = chrf3(markdown_text(ref_text, variant), markdown_text(pred_text, variant))
        table_score = tables[f"TEDS/{variant}/macro"][0]
        result[f"KITAB MARS/{variant}/macro"] = ((text + table_score) / 2, 1)
        if order_error is not None:
            score = 0.4 * text + 0.3 * table_score + 0.3 * (1 - order_error)
            result[f"PersDocBench Markdown/{variant}/macro"] = (score, 1)
    return result
