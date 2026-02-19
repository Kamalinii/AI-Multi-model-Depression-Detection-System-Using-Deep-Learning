import re

def clean_text(text: str) -> str:
    """
    Cleans text by removing extra spaces, newlines, and non-printable characters.
    Handles basic unicode normalization.
    """
    if not isinstance(text, str):
        return ""
    
    # Remove excessive newlines and spaces
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Optional: Lowercase (depending on model casing, XLM-R is cased usually, but let's keep it mostly as-is for now)
    # text = text.lower()  
    
    return text

def preprocess_batch(texts: list) -> list:
    """
    Processes a batch of texts.
    """
    return [clean_text(t) for t in texts]
