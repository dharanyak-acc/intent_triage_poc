import os
import openai
from dotenv import load_dotenv

# 🔐 Set your OpenAI API key here or use environment variables
openai.api_key = os.getenv("OPENAI_API_KEY")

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


# Function to classify text using OpenAI GPT
def classify_with_openai(text):
    """Classifies the input based on defined taxonomy

    Args:
        text (str): text extracted from image

    Returns:
        str: Classification

    """
    system_prompt = (
        "You are a helpful assistant that classifies financial service inquiries into one of the following categories:\n\n"
        + "\n".join(f"- {cat}" for cat in categories)
        + "\n\nGiven the user's message, respond ONLY with the most appropriate category name from the list."
    )

    user_prompt = f"User's message:\n{text}\n\nWhat category does this belong to?"
    client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    try:
        response = client.chat.completions.create(
            model="gpt-4",  # Use "gpt-3.5-turbo" if preferred or to reduce cost
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0,
        )

        category = (response.choices[0].message.content).strip()
        return category

    except Exception as e:
        return f"Error: {str(e)}"
