import pytesseract

from src.clasifier import classify_with_openai


# Main processing function
def process_image(image):
    """Extracts text from image

    Args:
        image (_type_): _description_

    Returns:
        str: extracted text
    """
    if image is None:
        return "No image uploaded.", "N/A"

    # OCR: extract text
    extracted_text = pytesseract.image_to_string(image)

    # Classify via OpenAI
    category = classify_with_openai(extracted_text)

    return extracted_text.strip(), category
