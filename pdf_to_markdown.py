#!/usr/bin/env python3
"""
PDF to Markdown Converter for Thesis Document
Converts the thesis PDF to a readable markdown format.
"""

import fitz  # PyMuPDF
import re
import sys
from pathlib import Path


def extract_text_from_pdf(pdf_path: str) -> str:
    """Extract text content from a PDF file."""
    doc = fitz.open(pdf_path)
    full_text = []

    for page_num, page in enumerate(doc, 1):
        text = page.get_text("text")
        full_text.append(f"\n<!-- Page {page_num} -->\n")
        full_text.append(text)

    doc.close()
    return "".join(full_text)


def clean_and_format_text(text: str) -> str:
    """Clean and format the extracted text for better markdown output."""

    # Fix common OCR/extraction issues
    text = re.sub(r'\s+', ' ', text)  # Normalize whitespace
    text = re.sub(r'(?<=[a-z])(?=[A-Z])', ' ', text)  # Add space between camelCase

    # Split back into lines based on page markers
    lines = text.split('<!-- Page')

    formatted_lines = []
    for line in lines:
        if line.strip():
            # Restore page marker
            if not line.startswith('\n'):
                line = '<!-- Page' + line
            formatted_lines.append(line)

    return '\n'.join(formatted_lines)


def convert_to_markdown(text: str) -> str:
    """Convert extracted text to proper markdown format."""

    lines = text.split('\n')
    markdown_lines = []

    for line in lines:
        line = line.strip()

        if not line:
            markdown_lines.append('')
            continue

        # Preserve page markers as comments
        if line.startswith('<!-- Page'):
            markdown_lines.append('\n' + line + '\n')
            continue

        # Chapter headings (all caps, standalone)
        if re.match(r'^CHAPTER\s+(ONE|TWO|THREE|FOUR|FIVE|SIX|SEVEN|EIGHT|NINE|TEN|\d+)$', line):
            markdown_lines.append(f'\n# {line}\n')
            continue

        # Main section titles (all caps)
        if line.isupper() and len(line) > 3 and len(line) < 100:
            markdown_lines.append(f'\n## {line.title()}\n')
            continue

        # Numbered sections like "1.1 Background"
        if re.match(r'^\d+\.\d+\s+[A-Z]', line):
            markdown_lines.append(f'\n### {line}\n')
            continue

        # Lettered subsections like "a) Something"
        if re.match(r'^[a-z]\)\s+', line):
            markdown_lines.append(f'\n- **{line}**\n')
            continue

        # Regular paragraph text
        markdown_lines.append(line)

    return '\n'.join(markdown_lines)


def pdf_to_markdown(pdf_path: str, output_path: str = None) -> str:
    """
    Main function to convert PDF to Markdown.

    Args:
        pdf_path: Path to the input PDF file
        output_path: Optional path for the output markdown file

    Returns:
        The markdown content as a string
    """
    print(f"Reading PDF: {pdf_path}")

    # Extract text from PDF
    raw_text = extract_text_from_pdf(pdf_path)
    print(f"Extracted {len(raw_text)} characters from PDF")

    # Convert to markdown
    markdown_content = convert_to_markdown(raw_text)

    # Generate output path if not provided
    if output_path is None:
        pdf_name = Path(pdf_path).stem
        output_path = Path(pdf_path).parent / f"{pdf_name}.md"

    # Write markdown file
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(markdown_content)

    print(f"Markdown saved to: {output_path}")
    return markdown_content


if __name__ == "__main__":
    # Default PDF path
    pdf_path = "CHAPTER ONE new.pdf"

    if len(sys.argv) > 1:
        pdf_path = sys.argv[1]

    output_path = "thesis_chapters_1_to_3.md"

    if len(sys.argv) > 2:
        output_path = sys.argv[2]

    pdf_to_markdown(pdf_path, output_path)
    print("\nConversion complete!")
