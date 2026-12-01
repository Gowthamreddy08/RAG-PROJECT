"""
Document text and table extraction.

Pulls raw text AND table data out of an uploaded PDF or Word (.docx)
file. Text goes into the existing summarization/generation pipeline
unchanged; tables are passed separately to lab_analysis.py, since a
real hospital report's lab results are usually structured as a table
rather than plain sentences, and that structure is exactly what makes
reliable value/unit/range extraction possible.
"""

import pdfplumber
from pypdf import PdfReader
from docx import Document


def extract_text_from_pdf(file_obj):
    reader = PdfReader(file_obj)
    pages_text = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            pages_text.append(text)
    return "\n".join(pages_text).strip()


def extract_tables_from_pdf(file_obj):
    """
    Returns a list of tables, each table a list of rows (list of cell
    strings). Uses pdfplumber, which is much better at detecting table
    structure than pypdf's plain text extraction.
    """
    file_obj.seek(0)  # pdfplumber needs to read from the start
    tables = []
    with pdfplumber.open(file_obj) as pdf:
        for page in pdf.pages:
            for table in page.extract_tables():
                if table:
                    tables.append(table)
    return tables


def extract_text_from_docx(file_obj):
    document = Document(file_obj)
    paragraphs = [p.text for p in document.paragraphs if p.text.strip()]
    return "\n".join(paragraphs).strip()


def extract_tables_from_docx(file_obj):
    """
    Returns a list of tables, each table a list of rows (list of cell
    strings), from a Word document's native tables.
    """
    file_obj.seek(0)
    document = Document(file_obj)
    tables = []
    for table in document.tables:
        rows = []
        for row in table.rows:
            rows.append([cell.text.strip() for cell in row.cells])
        if rows:
            tables.append(rows)
    return tables


def extract_text(uploaded_file):
    """
    Dispatches based on file extension. Returns (text, tables, error_message).
    On success, error_message is None. On failure, text is empty, tables
    is an empty list, and error_message explains what went wrong.
    """
    filename = uploaded_file.name.lower()

    try:
        if filename.endswith(".pdf"):
            text = extract_text_from_pdf(uploaded_file)
            tables = extract_tables_from_pdf(uploaded_file)
        elif filename.endswith(".docx"):
            text = extract_text_from_docx(uploaded_file)
            tables = extract_tables_from_docx(uploaded_file)
        else:
            return "", [], f"Unsupported file type: {filename}. Please upload a PDF or .docx file."

        if not text and not tables:
            return "", [], (
                "No text or tables could be extracted from this file. If this is "
                "a scanned or image-only PDF, text extraction will not work -- "
                "please paste the report text directly instead."
            )

        return text, tables, None

    except Exception as e:
        return "", [], f"Failed to read file: {e}"