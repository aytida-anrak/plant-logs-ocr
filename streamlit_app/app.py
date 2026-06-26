import streamlit as st
st.set_page_config(page_title="Plant Log OCR", layout="wide")
from stqdm import stqdm
import tqdm, tqdm.auto

# tqdm.tqdm = stqdm
tqdm.auto.tqdm = stqdm

from data_model import *
from image_utils import *
from ocr_model import *
from df_utils import *


st.title("Plant Log OCR Pipeline")

# input Excel sheet
uploaded_excel = st.file_uploader("Upload the log spreadsheet", type=["xlsx", "xls"])

# input images
image_list = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"], accept_multiple_files=True)

if "current_image_index" not in st.session_state:
    st.session_state.current_image_index = 0
if "raw_dataframes" not in st.session_state:
    st.session_state.raw_dataframes = []
if "final_dataframes" not in st.session_state:
    st.session_state.final_dataframes = []
if "processed_image_list" not in st.session_state:
    st.session_state.processed_image_list = []

# display image
if image_list and uploaded_excel is not None:
    current_image_names = [img.name for img in image_list]

    if (st.session_state.get("last_image_names") != current_image_names or 
        st.session_state.get("last_wb") != uploaded_excel.name):
        
        # Reset everything for the new batch
        st.session_state.current_image_index = 0
        st.session_state.raw_dataframes = []
        st.session_state.final_dataframes = []
        
        # Process images
        processed_image_list = [process_image(image) for image in image_list]
        st.session_state.processed_image_list = processed_image_list

        with st.status("Loading Model...", expanded=True) as status:
            st.write("Loading model weights into GPU")
            llm, processor = ocr_model()
            status.update(label="Model loaded successfully.", state="complete", expanded=False)
    
        with st.spinner("Extracting logs from all images..."):
            for i, image in enumerate(processed_image_list):
                text_prompt = process_prompt(processor, image)
                result = inference(llm, text_prompt, image)
                
                # Convert straight to DataFrame and store in state
                df = dataframing(result)
                st.session_state.raw_dataframes.append(df)
                st.session_state.final_dataframes.append(df)
                st.write(f"Extracted image {i + 1}/{len(processed_image_list)}")
            
        # Update memory trackers
        st.session_state.last_image_names = current_image_names
        st.session_state.last_wb = uploaded_excel.name

    
    # pagination and review
    st.subheader("Review and Edit")
    st.markdown(f"**Viewing Image {st.session_state.current_image_index + 1} of {len(image_list)}**")
    
    col1, col2 = st.columns([2, 3])
    curr_idx = st.session_state.current_image_index
    
    with col1:
        st.image(st.session_state.processed_image_list[curr_idx], use_container_width=True)
        
        if curr_idx > 0:
            if st.button("Previous Image"):
                st.session_state.current_image_index -= 1
                st.rerun()
            
    with col2:
        st.session_state.final_dataframes[curr_idx] = st.data_editor(
            st.session_state.raw_dataframes[curr_idx],
            num_rows="dynamic",
            key=f"editor_{curr_idx}",
            use_container_width=True
        )
        
        if curr_idx < len(st.session_state.processed_image_list) - 1:
            if st.button("Next Image"):
                st.session_state.current_image_index += 1
                st.rerun()

    # final updates
    st.divider()
    st.write("### Ready to Export?")
    st.info("Ensure you have reviewed all images before downloading. All edits are saved automatically.")
    
    # Generate the combined Excel bytes using the entire list of edited dataframes
    updated_excel_bytes = write_to_excel(uploaded_excel, st.session_state.final_dataframes)

    st.download_button(
        label="Download Updated Excel File",
        data=updated_excel_bytes,
        file_name="plant_logs_updated.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True
    )