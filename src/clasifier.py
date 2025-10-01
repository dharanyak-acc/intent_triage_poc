"""Classification module for analyzing customer letters using OpenAI."""

import logging
import os

import openai

from src import constants, utils

# 🔐 Set your OpenAI API key here or use environment variables
openai.api_key = os.getenv("OPENAI_API_KEY")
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

# Classification taxonomy
categories = [
    "Account Servicing & Administration",
    "Contributions & Payments",
    "Withdrawals & Redemptions",
    "Product Information Requests",
    "Investment Performance & Market Queries",
    "Charges, Fees & Costs",
    "Advice & Guidance Requests",
    "Adviser & Intermediary Support",
    "Transfers & Portability",
    "Retirement Planning & Options",
    "Taxation & Allowances",
    "Complaints & Service Issues",
    "Regulatory & Compliance Disclosures",
    "Corporate & Workplace Schemes",
    "Digital Access & Platform Queries",
]


def analyse_with_openai(text: str) -> dict:
    """Find the one line summary, vulnerability, urency using LLM.

    Args:
        text (_type_): text extracted from letter

    Returns:
        _type_: _description_

    """
    logger.debug("in analyse_with_openai")
    classifications = [
        "Account Servicing & Administration",
        "Contributions & Payments",
        "Withdrawals & Redemptions",
        "Product Information Requests",
        "Investment Performance & Market Queries",
        "Charges, Fees & Costs",
        "Advice & Guidance Requests",
        "Adviser & Intermediary Support",
        "Transfers & Portability",
        "Retirement Planning & Options",
        "Taxation & Allowances",
        "Complaints & Service Issues",
        "Regulatory & Compliance Disclosures",
        "Corporate & Workplace Schemes",
        "Digital Access & Platform Queries",
    ]
    system_prompt = """
        You are an intelligent language processing system for a financial services bank.
        Your task is to analyze customer letters and extract structured insights to support internal classification and prioritization.

        Given a customer letter, provide the following structured output in **valid JSON format**:

        1. `summary`: A one-line summary of the letter content, written in professional language.
        Keep it concise and informative. Limit to 200 words maximum.
        2. `urgency`: Classify the urgency of the letter as one of: `"high"`, `"medium"`,
        or `"low"`, based on the tone, request type, or time sensitivity.
        3. `vulnerability_detected`: A boolean (`true` or `false`) indicating whether
        the customer shows signs of vulnerability (e.g., financial hardship,
        mental health concerns, bereavement, disability, or distressing language).
        4. `vulnerability_reason`: A short explanation (1 sentence max) describing
        why vulnerability was detected. If `vulnerability_detected` is `false`, return `null`.
        5. `bereavement`: A boolean (`true` or `false`) indicating whether
        the lettershows signs bereavement (e.g., death, passed away, funeral, passed away, widow, widower etc.,).

        Return **only** the JSON object. Do not include explanations or preamble. Use the following JSON format:

        ```json
        {
       "topic": "<Best-matching classification category from the list>",
        "summary": "<One-line professional summary>",
        "vulnerability": <true | false>,
        "vulnerability_reason": "<Short reason if true, otherwise null>",
        "urgency": <urgency level>
        "bereavement": <true | false>
        }

        """

    user_prompt = f"""
    You are a helpful assistant trained to analyze customer letters for a financial services bank.

    Below is a customer letter followed by a list of possible classification categories.
    {text}

    Your task is to:
    - Read and understand the letter.
    - Determine the most appropriate classification category(`topic`) from the provided list {classifications}.
    - Provide a one-line summary of the letter (max 200 words).
    - Identify if the letter suggests customer vulnerability (e.g., financial hardship,
      mental or physical health issues, bereavement, distress, disability, or other sensitive circumstances).
    - If vulnerability is present, briefly explain the reason in `vulnerability_reason` field.
    - Identify **urgency** — if the letter involves time-sensitive, critical,
      or emotionally distressed requests (based on tone, deadlines, or critical needs).
    - Check if letter is related to bereavement, such as the death of the account holder or someone related to the account?


    Return only a structured JSON object in the following format:

    ```json
    {{
    "topic": "<Best-matching classification category from the list>",
    "summary": "<One-line professional summary>",
    "vulnerability": <true | false>,
    "vulnerability_reason": "<Short reason if true, otherwise null>",
    "urgency":  <urgency level>,
    "bereavement": <true | false>
    }}
    """
    client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    try:
        response = client.chat.completions.create(
            model=constants.LLM_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            # temperature=0,
        )

        llm_output = (response.choices[0].message.content).strip()
        logger.debug("llm_output: %s", llm_output)

        # Calculate usage
        logger.debug("Usage in response: -> %s", response.usage)
        usage = response.usage
        input_tokens = usage.prompt_tokens
        output_tokens = usage.completion_tokens

        cost = utils.estimate_openai_cost(
            input_tokens, output_tokens, model=constants.LLM_MODEL
        )
        logger.debug("Cost for this API call: $%s", cost)
        response = {
            "llm_output": llm_output,
            "cost": cost,
        }
    except (openai.APIError, openai.RateLimitError, openai.AuthenticationError) as e:
        return f"OpenAI API Error: {e!s}"
    except (KeyError, ValueError) as e:
        return f"Processing Error: {e!s}"
    else:
        return response
