from __future__ import annotations

import argparse
import base64
import re
from pathlib import Path

import fitz
from openai import OpenAI, OpenAIError

from financial_assistant.config import Settings

_NO_FIGURE = "NO_RELEVANT_FIGURE"


class FigureSummaryError(RuntimeError):
    """Raised when a figure summary cannot be safely generated or saved."""


def _existing_source_pages(output_dir: Path) -> dict[tuple[str, int], Path]:
    entries: dict[tuple[str, int], Path] = {}
    for path in output_dir.glob("fig_*.txt"):
        text = path.read_text(encoding="utf-8")
        source = re.search(r"(?im)^Source:\s*(.+)$", text)
        page = re.search(r"(?im)^Page:\s*(\d+)\s*$", text)
        if source and page:
            entries[(source.group(1).strip(), int(page.group(1)))] = path
    return entries


def _next_figure_number(output_dir: Path) -> int:
    numbers = [
        int(match.group(1))
        for path in output_dir.glob("fig_*.txt")
        if (match := re.fullmatch(r"fig_(\d+)\.txt", path.name))
    ]
    return max(numbers, default=0) + 1


def summarize_pages(
    pdf_path: Path,
    pages: list[int],
    settings: Settings,
    force: bool = False,
) -> list[Path]:
    if not settings.openrouter_api_key:
        raise FigureSummaryError(
            "OPENROUTER_API_KEY is not configured; no figure request was sent."
        )
    if not settings.openrouter_vision_model:
        raise FigureSummaryError("OPENROUTER_VISION_MODEL must be configured.")
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    settings.figure_summaries_dir.mkdir(parents=True, exist_ok=True)
    existing = _existing_source_pages(settings.figure_summaries_dir)
    figure_number = _next_figure_number(settings.figure_summaries_dir)
    client = OpenAI(
        api_key=settings.openrouter_api_key,
        base_url=settings.openrouter_base_url,
        timeout=120.0,
        max_retries=2,
    )
    created: list[Path] = []

    with fitz.open(pdf_path) as document:
        for page_number in pages:
            if page_number < 1 or page_number > len(document):
                raise ValueError(
                    f"Page {page_number} is outside {pdf_path.name} "
                    f"(1-{len(document)})."
                )
            source_page = (pdf_path.name, page_number)
            existing_path = existing.get(source_page)
            if existing_path and not force:
                print(f"Skipping {pdf_path.name} page {page_number}: already summarized.")
                continue

            page = document[page_number - 1]
            image_bytes = page.get_pixmap(
                matrix=fitz.Matrix(1.5, 1.5),
                alpha=False,
            ).tobytes("png")
            image_data = base64.b64encode(image_bytes).decode("ascii")
            try:
                response = client.chat.completions.create(
                    model=settings.openrouter_vision_model,
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "text",
                                    "text": (
                                        "Inspect this rendered page from a consumer "
                                        "financial education PDF. If it contains a "
                                        "meaningful chart, diagram, or other figure, "
                                        "describe only what is visibly shown in 2-4 "
                                        "sentences, including readable labels and the "
                                        "main relationship. Do not infer missing facts. "
                                        "If there is no meaningful figure, reply with "
                                        f"exactly {_NO_FIGURE}."
                                    ),
                                },
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:image/png;base64,{image_data}"
                                    },
                                },
                            ],
                        }
                    ],
                    max_tokens=300,
                )
            except OpenAIError as exc:
                raise FigureSummaryError(
                    f"OpenRouter figure-summary request failed for "
                    f"{pdf_path.name} page {page_number}: {exc}"
                ) from exc

            if not response.choices:
                raise FigureSummaryError(
                    f"OpenRouter returned no response choices for "
                    f"{pdf_path.name} page {page_number}."
                )
            summary = response.choices[0].message.content
            if not summary or not summary.strip():
                raise FigureSummaryError(
                    f"OpenRouter returned an empty summary for "
                    f"{pdf_path.name} page {page_number}."
                )
            summary = summary.strip()
            if summary.upper() == _NO_FIGURE:
                print(f"No meaningful figure found on {pdf_path.name} page {page_number}.")
                continue

            figure_id = existing_path.stem if existing_path else f"fig_{figure_number:02d}"
            output_path = (
                existing_path
                if existing_path
                else settings.figure_summaries_dir / f"{figure_id}.txt"
            )
            output_path.write_text(
                f"Figure: {figure_id}\n"
                f"Source: {pdf_path.name}\n"
                f"Page: {page_number}\n"
                f"Summary:\n{summary}\n",
                encoding="utf-8",
            )
            created.append(output_path)
            if not existing_path:
                figure_number += 1
            existing[source_page] = output_path

    return created


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create one-time OpenRouter vision summaries for selected PDF pages."
    )
    parser.add_argument("pdf", type=Path, help="PDF to inspect")
    parser.add_argument(
        "--pages",
        type=int,
        nargs="+",
        required=True,
        help="1-based page numbers to inspect (one request per selected page)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-summarize source pages that already have a saved figure summary",
    )
    args = parser.parse_args()

    created = summarize_pages(args.pdf, args.pages, Settings.from_env(), args.force)
    if created:
        print("Created figure summaries:")
        for path in created:
            print(f"  {path}")
    else:
        print("No new figure summaries were created.")


if __name__ == "__main__":
    main()
