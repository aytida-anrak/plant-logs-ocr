# Human-in-Loop OCR for Industrial Plant Logs

This repository implements a multimodal OCR pipeline to digitize handwritten operations logs from an industrial plant. 

The pipeline arose out of necessity during an internship project, where I needed to analyze daily operations from a crushing plant to optimize its throughput. Instead of manual data entry, this tool runs inference on a locally hosted Vision-Language Model (VLM) to extract tabular data from images, strictly validates it, and appends it directly to an Excel spreadsheet.

## What it does?
* **Strict Structured Output:** Enforces reliable JSON generation using `outlines` so the LLM output perfectly matches a predefined data schema.
* **Data Validation:** Uses `pydantic` to ensure data types (dates, times, descriptions) are correctly formatted before processing.
* **Human-in-the-Loop UI:** Features a custom Streamlit dashboard allowing operators to review the OCR outputs against the original images side-by-side, edit typos, and approve the data before final export.
* **Memory Efficient:** Quantized to 8-bit using `bitsandbytes` to allow a heavy 8B parameter model to run comfortably on consumer/free-tier GPUs (like Kaggle T4s).

## What I used?
* **Model:** Qwen 3 (VL, Instruct, 8B)
* **Interface:** Streamlit (`app.py`)
* **Data Validation:** Pydantic
* **Response Structuring:** Outlines
* **Data Processing:** Pandas, OpenPyXL
* **Quantization:** BitsAndBytes (8-bit)

## How you can run it?

### Prerequisites
You will need a GPU with at least 15GB of VRAM to load the 8-bit quantized model, or an environment like Kaggle/Google Colab.

### Installation
1. Clone the repository:
   ```bash
   git clone [https://github.com/aytida-anrak/plant-logs-ocr.git](https://github.com/aytida-anrak/plant-logs-ocr.git)
   cd plant-logs-ocr
   ```
2. Install the required dependencies:
   ```
   pip install -r requirements.txt
   ```
3. Run the Streamlit app locally:
   ```
   streamlit run app.py
   ```
   - Upload your master Excel spreadsheet (template provided in [/sample_data](https://github.com/aytida-anrak/plant-logs-ocr/tree/main/sample_data)).
   - Upload one or multiple .jpg or .png images of handwritten logs.
   - Wait for the pipeline to extract the data.
   - Use the UI to review the extracted text, make any necessary corrections, and click Download Updated Excel.
4. **Extend it**: You may change the model for a better one, change the data model to suit your needs or implement a more general version!

## Demo
![Demo of App](demo.png)

## License
This project is licensed under the [MIT License](https://github.com/aytida-anrak/plant-logs-ocr/blob/main/LICENSE).