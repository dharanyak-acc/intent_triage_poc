"""Utility functions for cost estimation and category selection."""

import json
import logging
import os

import openai
from dotenv import load_dotenv

from src.constants import EMBEDDING_MODEL, LLM_MODEL, model_prices

load_dotenv()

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


client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

total_cost = 0

import re
from rapidfuzz import fuzz, process

# Predefined phrases (can be extended)
SALUTATIONS = [
    "dear sir",
    "dear madam",
    "dear team",
    "dear manager",
    "respected sir",
    "to whom it may concern",
]

CLOSINGS = [
    "yours faithfully",
    "yours sincerely",
    "thanks",
    "thank you",
    "best regards",
    "regards",
    "sincerely",
]

UNWANTED = ["please find attached", "kindly note", "enclosed herewith"]

ADDRESS_PATTERNS = [
    r"^to:?",
    r"^from:?",
    r"^address:?",
    r"^\d+.*street",
    r"^\d+.*road",
    r"^\d+.*avenue",
]
SIGNATURE_PATTERNS = [
    r"^signature",
    r"^signed",
    r"^\[signature\]",
    r"^name:?",
    r"^title:?",
]

# Combine all unwanted phrases
REMOVE_PHRASES = SALUTATIONS + CLOSINGS + UNWANTED


def sanitize_letter_text(text: str, threshold: int = 80) -> str:
    """Extract only the main content of the letter.

    - Removes everything before salutation
    - Removes salutations, closings, signatures
    - Returns only the actual letter content
    """
    lines = [line.strip() for line in text.split("\n") if line.strip()]

    # Find start (after salutation) and end (before closing/signature)
    start_idx = 0
    end_idx = len(lines)

    # Find salutation and start after it
    for i, line in enumerate(lines):
        line_lower = line.lower()
        for salutation in SALUTATIONS:
            if fuzz.partial_ratio(salutation, line_lower) >= threshold:
                start_idx = i + 1
                break

    # Find closing/signature and end before it
    for i in range(len(lines) - 1, -1, -1):
        line_lower = lines[i].lower()
        # Check closings
        for closing in CLOSINGS:
            if fuzz.partial_ratio(closing, line_lower) >= threshold:
                end_idx = i
                break
        # Check signature patterns
        for pattern in SIGNATURE_PATTERNS:
            if re.match(pattern, line_lower):
                end_idx = i
                break
        if end_idx < len(lines):
            break

    # Extract content between salutation and closing
    content_lines = lines[start_idx:end_idx]

    # Remove any remaining unwanted phrases
    filtered_lines = []
    for line in content_lines:
        line_lower = line.lower()
        should_remove = any(
            fuzz.partial_ratio(phrase, line_lower) >= threshold for phrase in UNWANTED
        )
        if not should_remove:
            filtered_lines.append(line)

    return re.sub(r"\s+", " ", " ".join(filtered_lines)).strip()


def estimate_openai_cost(
    input_tokens: int,
    output_tokens: int,
    model: str = LLM_MODEL,
) -> float:
    """Estimate the cost of OpenAI API usage.

    Args:
        input_tokens (int): Number of input tokens
        output_tokens (int): Number of output tokens
        model (str): Model name (default: LLM_MODEL)

    Returns:
        float: Estimated cost in dollars

    """
    if model not in model_prices:
        raise ValueError(f"Model {model} not supported")

    input_price = model_prices[model]["input"]
    output_price = model_prices[model]["output"]

    cost = (input_tokens / 1000) * input_price + (output_tokens / 1000) * output_price
    return round(cost, 6)


def select_best_category(user_query: str, top_categories: list[str]) -> dict:
    """Select the best category from top categories using LLM.

    Args:
        user_query (str): The user's query text
        top_categories (list[str]): List of top matching categories

    Returns:
        dict: Dictionary containing best_category_index and cost

    """
    # Build prompt
    prompt = f"""You are a helpful assistant that classifies user queries into categories.
    User Query: "{user_query}"
    Below are the top 3 matching categories:
    """

    for i, cat in enumerate(top_categories, 1):
        prompt += f"""{i}. {cat}\n"""

    prompt += """
    From the above 3 categories, choose the single most relevant one for the query.
    Return JSON only, like this:
    {{"best_category": 1}}

    Important: The value must be an integer, not a string. Do not put quotes around the number.
    """
    # Call the LLM
    client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        # temperature=0,  # make it deterministic
    )

    # logger.debug("Response from LLM: ------------------------------> %s", response)
    output_json = response.choices[0].message.content
    result = json.loads(output_json)
    logger.debug(
        "VERIFY ------------------------------> %s",
        response.choices[0].message.content,
    )
    # Calculate usage
    logger.debug(
        "Usage in response & choice: ------------------------------> %s, %s",
        result,
        result["best_category"],
    )
    usage = response.usage
    input_tokens = usage.prompt_tokens
    output_tokens = usage.completion_tokens

    cost = estimate_openai_cost(input_tokens, output_tokens, model=LLM_MODEL)
    logger.debug("Cost of finding best category is: %s", cost)

    return {
        "best_category_index": int(result["best_category"]) - 1,  # convert to index,
        "cost": cost,
    }


def create_intent(sanitized_text: str, model: str = LLM_MODEL) -> dict:
    """Create intent from sanitized letter text using LLM.

    Args:
        sanitized_text (str): The sanitized letter content

    Returns:
        dict: Dictionary containing intent and cost

    """
    prompt = f"""Analyze the following letter content and identify the main intent or purpose.

Letter content: "{sanitized_text}"

Return JSON with the intent in one clear sentence:
    {{"intent": "Brief description of what the customer wants or needs"}}"""

    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
    )

    result = json.loads(response.choices[0].message.content)
    cost = estimate_openai_cost(
        response.usage.prompt_tokens,
        response.usage.completion_tokens,
        model,
    )

    return {"intent": result["intent"], "cost": cost}


# def create_embeddings(text: str) -> list[float]:
#     """Generate an embedding for the given text using OpenAI's API.

#     Args:
#         text (str): The text to generate an embedding for
#         model (str): The OpenAI embedding model to use

#     Returns:
#         list[float]: The embedding vector

#     """
#     logger.debug("Creating embeddings")
#     try:
#         response = openai.embeddings.create(input=text, model=EMBEDDING_MODEL)
#         embedding: list[float] = response.data[0].embedding
#     except (openai.APIError, openai.RateLimitError, openai.AuthenticationError) as e:
#         return f"OpenAI API Error: {e!s}"
#     except (KeyError, ValueError) as e:
#         return f"Processing Error: {e!s}"
#     else:
#         return embedding
