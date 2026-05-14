"""
Handles text extraction from uploaded PDF files or plain-text resumes.
Uses PyPDF2 for PDF parsing with graceful error handling.
"""

import io
import PyPDF2
from utils.logger import get_logger
import re

logger = get_logger("PDFParser")


def extract_text_from_pdf(file) -> str:
    """
    Extract all text from a Streamlit UploadedFile (PDF).

    Args:
        file: Streamlit UploadedFile object pointing to a PDF.

    Returns:
        Extracted text as a single string.

    Raises:
        ValueError: If the PDF cannot be read or yields no text.
    """
    try:
        file_bytes = file.read()
        reader = PyPDF2.PdfReader(io.BytesIO(file_bytes))

        pages_text = []
        for page_num, page in enumerate(reader.pages):
            page_text = page.extract_text()
            if page_text:
                pages_text.append(page_text)
                logger.debug(f"  Page {page_num + 1}: extracted {len(page_text)} chars")

        full_text = "\n".join(pages_text).strip()

        if not full_text:
            raise ValueError("PDF parsed successfully but no text could be extracted. "
                             "The PDF might be image-based or encrypted.")

        logger.info(f"PDF extraction complete – {len(full_text)} total characters, "
                    f"{len(reader.pages)} pages")
      
        text = full_text.replace("/ne+91", "+91")
        text = re.sub(r'\.com/+(gtb)?(?=github\.com)', '.com ', text)
        text = re.sub(r'\bin/(?=\w)', 'linkedin.com/in/', text)
        text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)
        text = re.sub(r'[•|]', ' ', text)
        text = re.sub(r' +', ' ', text)
        
        return text.strip()


    except PyPDF2.errors.PdfReadError as e:
        logger.error(f"PyPDF2 could not read PDF: {e}")
        raise ValueError(f"Invalid or corrupted PDF file: {e}") from e

    except Exception as e:
        logger.error(f"Unexpected error during PDF extraction: {e}")
        raise ValueError(f"PDF extraction failed: {e}") from e


def extract_text_from_string(text: str) -> str:
    """
    Sanitise and return plain-text resume input.

    Args:
        text: Raw resume text pasted by the user.

    Returns:
        Cleaned text string.
    """
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("Resume text is empty. Please paste your resume content.")
    logger.info(f"Plain-text resume received – {len(cleaned)} characters")
    return cleaned