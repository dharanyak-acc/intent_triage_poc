"""Text extraction module for processing images using OCR and classification."""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import time
import zipfile

import numpy as np
import pandas as pd
import pytesseract
from PIL import Image

from src import clasifier, constants, search, utils

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

# Prevent propagation to root logger (important!)
logger.propagate = False

# Console handler
ch = logging.StreamHandler()
ch.setLevel(logging.DEBUG)  # show all levels
formatter = logging.Formatter("%(levelname)s - %(message)s")
ch.setFormatter(formatter)

logger.addHandler(ch)


# Main processing function
def process_image(
    image: Image.Image, model_name: str = None, technique: str = None
) -> tuple[str, str, str, str, str, str, str, str, str, float, int]:
    """Extract text from image.

    Args:
        image (_type_): _description_.

    Returns:
        _type_: _description_

    """
    logger.debug("Processing image")

    try:
        if image is None:
            return "No image uploaded.", "N/A"

        # pytesseract.pytesseract.tesseract_cmd = "/usr/bin/tesseract"

        # OCR: extract text
        extracted_text = pytesseract.image_to_string(image)
        logger.debug("extracted_text: %s", extracted_text)

        # sanitize text
        sanitized_text = utils.sanitize_letter_text(extracted_text)
        logger.debug("sanitized_text: %s", sanitized_text)

        # create intent for sanitized text
        intent_details = utils.create_intent(
            sanitized_text,
            model_name or constants.LLM_MODEL,
        )
        logger.debug("intent: %s", intent_details)

        intent = intent_details.get("intent")
        internt_cost = intent_details.get("cost")

        # To find latency of search & prompt engineering
        start_time = time.time()

        # search extracted text in vector DB based on technique
        if technique == "embedding-llm":
            search_result: dict = search.embeddings_search(intent)
        elif technique == "intent-embedding-llm":
            search_result: dict = search.intent_embeddings_search(intent)
        else:
            search_result: dict = search.embeddings_search(intent)  # default
        top_3_categories = search_result["top_3_results"]
        final_category_vector_db = search_result["category"]
        search_cost = search_result["search_cost"]

        # Classify via OpenAI
        response_from_llm = clasifier.analyse_with_openai(extracted_text)

        # Remove markdown formatting like ```json ... ```
        cleaned_response = re.sub(
            r"^```json|```$",
            "",
            response_from_llm.get("llm_output").strip(),
            flags=re.IGNORECASE,
        ).strip()

        llm_analyse_cost = response_from_llm.get("cost")

        logger.debug("cleaned_response: %s", cleaned_response)
        parsed_response = json.loads(cleaned_response)
        logger.debug("parsed_response: %s", parsed_response)
        logger.debug("topic: %s", parsed_response["topic"])

        category_llm = parsed_response["topic"]
        one_line_summary = parsed_response["summary"]
        vulnerability = "yes" if parsed_response["vulnerability"] else "no"
        vulnerability_reason = parsed_response["vulnerability_reason"]
        urgency = parsed_response["urgency"]
        bereavement = "yes" if parsed_response["bereavement"] else "no"

        end_time = time.time()
        response_time = int(end_time - start_time) * 1000
        logger.debug("Response time: %s ms", end_time - start_time)
        final_cost = round(search_cost + llm_analyse_cost + internt_cost, 6)

    except (KeyError, ValueError) as e:
        return f"Processing Error: {e!s}"
    else:
        logger.debug(
            "Returning values: \n"
            "extracted_text=%s\n"
            "sanitized_text=%s\n"
            "top_3_categories=%s\n"
            "final_category_vector_db=%s\n"
            "category_llm=%s\n"
            "one_line_summary=%s\n"
            "vulnerability=%s\n"
            "vulnerability_reason=%s\n"
            "bereavement=%s\n"
            "urgency=%s\n"
            "final_cost=%s\n"
            "response_time=%s",
            extracted_text.strip(),
            sanitized_text,
            top_3_categories,
            final_category_vector_db,
            category_llm,
            one_line_summary,
            vulnerability,
            vulnerability_reason,
            bereavement,
            urgency,
            final_cost,
            response_time,
        )
    return (
        # extracted_text.strip(),  # Stripped extracted text from OCR
        intent,  # Sanitized version of extracted text
        top_3_categories,  # Top 3 categories from vector DB search
        final_category_vector_db,  # Final category from vector DB
        category_llm,  # Category determined by LLM
        one_line_summary,  # One line summary of text
        vulnerability,  # Yes/no vulnerability flag
        vulnerability_reason,  # Reason for vulnerability assessment
        bereavement,  # Yes/no bereavement flag
        urgency,  # Urgency level
        final_cost,  # Total processing cost
        response_time,  # Processing time in milliseconds
    )


# batch upload
def process_batch(zip_file, model_name=None, technique=None):
    logger.debug("Process batch here.")

    if zip_file is None:
        logger.error("No zip file provided.")
        return None

    temp_dir = "temp_batch"
    if os.path.exists(temp_dir):
        shutil.rmtree(temp_dir)
    os.makedirs(temp_dir, exist_ok=True)

    logger.info(f"Extracting ZIP to {temp_dir} without top-level folder...")

    # Open ZIP and check for common top-level folder
    with zipfile.ZipFile(zip_file, "r") as z:
        all_files = z.namelist()
        # Detect common prefix
        prefixes = [f.split("/")[0] for f in all_files if f.strip()]
        common_prefix = os.path.commonprefix(prefixes)
        logger.info(
            f"Detected common top-level folder: '{common_prefix}'"
            if common_prefix
            else "No common top-level folder detected."
        )

        for f in all_files:
            target_path = f
            if common_prefix and f.startswith(common_prefix + "/"):
                target_path = f[len(common_prefix) + 1 :]  # strip prefix
            target_path_full = os.path.join(temp_dir, target_path)
            target_dir = os.path.dirname(target_path_full)
            os.makedirs(target_dir, exist_ok=True)
            if not f.endswith("/"):  # skip directories
                with z.open(f) as source, open(target_path_full, "wb") as target:
                    target.write(source.read())

    # Locate manifest.csv
    manifest_path = os.path.join(temp_dir, "manifest.csv")
    if not os.path.exists(manifest_path):
        logger.error("manifest.csv not found in ZIP.")
        return "manifest.csv not found in ZIP."

    df = pd.read_csv(manifest_path)

    logger.info(f"Processing {len(df)} images from manifest.csv...")

    for idx, row in df.iterrows():
        logger.debug(
            "----------------------------------%s--------------------------------",
            row["image_path"],
        )
        image_path = os.path.join(temp_dir, row["image_path"])
        if not os.path.exists(image_path):
            logger.warning(f"Image not found: {image_path}, skipping...")
            continue
        pil_img = Image.open(image_path)
        response = process_image(pil_img, model_name, technique)
        logger.debug("Process image response---> %s", response)

        tech_model: str = technique + model_name

        df.at[idx, "predicted_classification" + tech_model] = response[2]
        df.at[idx, "predicted_vulnerable" + tech_model] = response[5]
        df.at[idx, "predicted_bereavement" + tech_model] = response[7]
        df.at[idx, "predicted_cost" + tech_model] = (
            round(float(response[9]), 6)
            if str(response[9]).replace(".", "", 1).isdigit()
            else np.nan
        )

        df.at[idx, "predicted_latency" + tech_model] = f"{ response[10]}"

        logger.info(
            f"Processed {row['image_path']}: category={response[2]}, "
            f"vulnerable={response[5]}, "
            f"bereavement={response[7]}, "
            f"latency={response[10]}ms"
        )

    # Save output CSV
    out_path = os.path.join(temp_dir, "batch_output.csv")
    df.to_csv(out_path, index=False)
    logger.info(f"Batch processing complete. Output saved to {out_path}")

    return out_path
