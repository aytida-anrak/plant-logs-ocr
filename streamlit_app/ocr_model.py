import streamlit as st
from transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoProcessor, Qwen3VLForConditionalGeneration, BitsAndBytesConfig

import outlines
from outlines import models, generator
from outlines.inputs import Image as OutlinesImage

from data_model import Entry, DailyLogs



# model definition (model from Kaggle Hub)
@st.cache_resource(show_spinner=False)
def ocr_model():
    """
    Initializes the VLM model for OCR and the corresponding AutoProcessor. Quantizes the model to 8-bit using BitsAndBytes.

    Args:
        None
    
    Returns:
        llm: An outlines.models.transformers.TransformersMultiModal object configured for constrained generation.
        processor: A transformers.AutoProcessor object to handle image/text tokenization.
    """
    quant_config = BitsAndBytesConfig(load_in_8bit=True,)

    model_id = "Qwen/Qwen3-VL-8B-Instruct"
    model_path = r"/kaggle/input/models/qwen-lm/qwen-3-vl/transformers/8b-instruct/1"
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_id,        # comment this out if using KaggleHub
        # model_path,    # uncomment this if using KaggleHub
        quantization_config=quant_config,
        torch_dtype="auto",
        attn_implementation="sdpa",
        device_map="auto",
    )

    processor = AutoProcessor.from_pretrained(model_id, max_pixels=720 * 720)

    llm = models.from_transformers(
        model,
        processor,
    )

    return llm, processor


# prompt processing
def process_prompt(processor, image, prompt=None):
    """
    Applies chat template to the text in the prompt content.

    Args:
        processor (transformers.models.qwen3_vl.processing_qwen3_vl.Qwen3VLProcessor): An AutoProcessor object to handle image/text tokenization.
        image (PIL.JpegImagePlugin.JpegImageFile): A PIL Image (of the logs).
        prompt (str|None): An alternative prompt with correct tags.
    
    Returns:
        str: The text in the prompt with chat template applied.
    """

    prompt = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {
                    "type": "text",
                    "text": (
                        "Perform a literal character-by-character extraction of the plant log table in the image.\n\n"
                        "Fill the fields as follows:\n"
                        "1. Header_Info: Look at the handwritten date at the very top of the page. Copy whatever characters are written there exactly as they appear. Do not change, reformat, or add hyphens. The slashes are very vertical and may look like the number 1. The date is in DD/MM/YY format.\n"
                        "2. Row_Time: Copy the text in the first column of the row exactly as written (e.g., '9:00 AM' or '10:00'). Do NOT convert to a 24-hour timestamp.\n"
                        "3. Description: Copy the text detailing the activity done.\n"
                        "4. Remarks: Copy any notes in the final column, or leave empty if blank.\n\n"
                        "Ensure you extract every single row sequentially from top to bottom without skipping any entries."
                    )
                },
            ]
        }
    ]

    return processor.apply_chat_template(prompt, tokenize=False,add_generation_prompt=True,)


# inference
def inference(llm, text_prompt, image, output_type=DailyLogs, max_new_tokens=1024):
    """
    Performs inference on the VLM to extract log data in a structured format.

    Args:
        llm (outlines.models.Transformers): The outlines model configured for constrained generation.
        text_prompt (str): The text prompt with chat template applied.
        image (PIL.Image.Image): A PIL Image of the log.
        output_type (pydantic.BaseModel): The dataclass defining the output structure.
        max_new_tokens (int): Max number of extra tokens generated during inference.
    
    Returns:
        str: JSON output from the VLM.

    """
    return llm(
        [text_prompt, OutlinesImage(image)],
        output_type=output_type,
        max_new_tokens=max_new_tokens,
    )

    return result