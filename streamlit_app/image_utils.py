from PIL import Image
import streamlit as st
from streamlit.runtime.uploaded_file_manager import UploadedFile

# image preprocessing
@st.cache_data
def process_image(image:UploadedFile):
    """
    Resizes image to 1024 x 1024.

    Args:
        image (BytesIO): The image bytes uploaded by st.file_uploader()
    
    Returns:
        image (PIL.Image.Image): A PIL Image object ready for model inference
    """
    img = Image.open(image)
    image.seek(0)
    img.thumbnail((1024, 1024))

    return image