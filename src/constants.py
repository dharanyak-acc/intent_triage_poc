"""Constants and configuration values for the triage application."""

VECTOR_SIZE: int = 1536
COLLECTION_NAME_EMBEDDING: str = "classifications"
COLLECTION_NAME_INTENT_EMBEDDING: str = "intent_classifications"
LLM_MODEL = "gpt-4o-mini"  # Default model
EMBEDDING_MODEL = "text-embedding-ada-002"

# Define pricing per 1K tokens (as of 2025, double-check on OpenAI site)
model_prices = {
    "gpt-4o": {
        "input": 0.002500,  # $ per 1K input tokens
        "output": 0.010000,  # $ per 1K output tokens
    },
    "text-embedding-ada-002": {
        "input": 0.0001,
        "output": 0,  # There's no separate output token charge in the way generation
        # models have (because embeddings are just transforming input).
    },
    "gpt-4o-mini": {
        "input": 0.000150,
        "output": 0.000600,
    },
    "gpt-3.5-turbo": {
        "input": 0.000500,
        "output": 0.001500,
    },
}

categories = [
    {
        "text": "Account Servicing & Administration",
        "metadata": {
            "description": "Requests to update details, beneficiaries, or access account records.",
            "date": "09-15-2025",
            "tags": [],
        },
    },
    {
        "text": "Contributions & Payments",
        "metadata": {
            "description": "Queries on adding funds, missed contributions, or payment processing.",
            "date": "09-15-2025",
            "tags": [],
        },
    },
    {
        "text": "Withdrawals & Redemptions",
        "metadata": {
            "description": "Instructions or issues around taking money out of products.",
            "date": "09-15-2025",
            "tags": [],
        },
    },
    {
        "text": "Product Information Requests",
        "metadata": {
            "description": "Customers seeking details or comparisons of available products.",
            "date": "09-15-2025",
            "tags": [],
        },
    },
    {
        "text": "Investment Performance & Market Queries",
        "metadata": {
            "description": "Questions about fund returns, benchmarks, or market impacts.",
            "date": "09-15-2025",
            "tags": [],
        },
    },
    {
        "text": "Charges, Fees & Costs",
        "metadata": {
            "description": "Clarification or disputes regarding product or advice-related charges.",
            "date": "09-15-2025",
            "tags": [],
        },
    },
    {
        "text": "Advice & Guidance Requests",
        "metadata": {
            "description": "Requests for regulated advice or help distinguishing guidance from advice.",
            "date": "09-15-2025",
            "tags": [],
        },
    },
    {
        "text": "Adviser & Intermediary Support",
        "metadata": {
            "description": "Correspondence from adviser firms on client servicing and remuneration.",
            "date": "09-15-2025",
            "tags": [],
        },
    },
    {
        "text": "Transfers & Portability",
        "metadata": {
            "description": "Pension, ISA, or investment transfer and re-registration requests.",
            "date": "09-15-2025",
            "tags": [],
        },
    },
    {
        "text": "Retirement Planning & Options",
        "metadata": {
            "description": "Queries on retirement income choices, annuities, and forecasts.",
            "date": "09-15-2025",
            "tags": [],
        },
    },
    {
        "text": "Taxation & Allowances",
        "metadata": {
            "description": "Questions on allowances, limits, or tax treatment of products.",
            "date": "09-15-2025",
            "tags": [],
        },
    },
    {
        "text": "Complaints & Service Issues",
        "metadata": {
            "description": "Expressions of dissatisfaction or formal complaints about service.",
            "date": "09-15-2025",
            "tags": [],
        },
    },
    {
        "text": "Regulatory & Compliance Disclosures",
        "metadata": {
            "description": "Data requests, AML checks, or regulatory communications.",
            "date": "09-15-2025",
            "tags": [],
        },
    },
    {
        "text": "Corporate & Workplace Schemes",
        "metadata": {
            "description": "Employer or trustee correspondence on scheme setup and servicing.",
            "date": "09-15-2025",
            "tags": [],
        },
    },
    {
        "text": "Digital Access & Platform Queries",
        "metadata": {
            "description": "Issues with portals, online transactions, or digital document access.",
            "date": "09-15-2025",
            "tags": [],
        },
    },
]

intent_categories = [
    {
        "category": "Account Servicing & Administration",
        "metadata": {
            "description": "Requests to update details, beneficiaries, or access account records.",
            "date": "09-15-2025",
            "tags": [],
            "intents": [
                "Update customer's personal details",
                "Change customer's correspondence address",
                "Confirm customer's nominated beneficiary details",
                "Provide documents for address verification",
                "Send updated summary of customer's account holdings",
                "Request for account record correction",
                "Report of inaccuracies in account records",
                "Seeking clarification on account records",
                "Request for detailed account statement",
                "Expressing concern over account management",
                "Identify inaccuracies in account records",
                "Request for account record correction",
                "Inquire about recent account activities",
                "Seek explanation for account discrepancies",
                "Request for detailed account statement",
                "Intent to report inaccuracies in account records",
                "Intent to seek assistance in correcting account records",
                "Intent to understand the cause of inaccuracies",
                "Intent to prevent future inaccuracies in account",
                "Intent to ensure accurate financial record keeping",
                "Update customer's residential address",
                "Correct inaccuracies in customer's account records",
                "Correct spelling of customer's surname",
                "Ensure customer receives important documents promptly",
                "Confirm changes to customer's account details",
            ],
        },
    },
    {
        "category": "Contributions & Payments",
        "metadata": {
            "description": "Queries on adding funds, missed contributions, or payment processing.",
            "date": "09-15-2025",
            "tags": [],
            "intents": [
                "Check status of October pension contribution",
                "Confirm receipt of payment from employer",
                "Provide guidance on rectifying missing payment",
                "Inquire about making a manual payment and its tax implications",
                "Confirm total pension contributions for the current tax year",
                "Increase monthly contribution from £200 to £400",
                "Clarify if a new direct debit mandate is required",
                "Investigate why employer's contribution was not reflected in the account",
                "Confirm that the payroll was sent",
                "Ensure contributions are allocated correctly without any further delays",
            ],
        },
    },
    #     {
    #         "category": "Withdrawals & Redemptions",
    #         "metadata": {
    #             "description": "Instructions or issues around taking money out of products.",
    #             "date": "09-15-2025",
    #             "tags": [],
    #             "intents": [
    #                 "Request for withdrawal from Stocks & Shares ISA",
    #                 "Inquiry about transaction processing time",
    #                 "Clarification on impact of withdrawal on ISA allowance",
    #                 "Query about possibility of reinvestment within the tax year",
    #                 "Request for information on withdrawal authorization process",
    #                 "Intent to withdraw funds from ISA account",
    #                 "Intent to use funds for household expenses",
    #                 "Intent to transfer funds to registered bank account",
    #                 "Intent to know the expected settlement timeline",
    #                 "Intent to inquire about potential fees or penalties",
    #                 "Intent to withdraw funds from ISA account",
    #                 "Intent to use funds for urgent housing needs",
    #                 "Intent to inform about ongoing cancer treatment",
    #                 "Intent to communicate about deteriorating health situation",
    #                 "Intent to request for expedited processing due to health condition",
    #             ],
    #         },
    #     },
    #     {
    #         "category": "Product Information Requests",
    #         "metadata": {
    #             "description": "Customers seeking details or comparisons of available products.",
    #             "date": "09-15-2025",
    #             "tags": [],
    #             "intents": [
    #                 "Request for Personal Pension Plan details",
    #                 "Inquiry about lifestyle or default investment funds",
    #                 "Question on minimum contribution levels and employer contributions",
    #                 "Request for consolidation of workplace arrangements",
    #                 "Request for a detailed explanation of all fees",
    #                 "Provide information about Global Equity Fund",
    #                 "Send recent Key Investor Information Document",
    #                 "Provide factsheet and performance summaries for the past three years",
    #                 "Explain the risk profile of Global Equity Fund",
    #                 "Detail annual management charges and ongoing costs of Global Equity Fund",
    #             ],
    #         },
    #     },
    #     {
    #         "category": "Investment Performance & Market Queries",
    #         "metadata": {
    #             "description": "Questions about fund returns, benchmarks, or market impacts.",
    #             "date": "09-15-2025",
    #             "tags": [],
    #             "intents": [
    #                 "Request for latest year-to-date performance figures for Global Equity Fund",
    #                 "Request for comparison against the fund’s stated benchmark",
    #                 "Request for returns over one, three, and five-year periods",
    #                 "Request for fund factsheet with details of portfolio holdings and investment manager’s commentary",
    #                 "Seeking advice on whether to remain invested in the fund or consider reallocating to another option",
    #                 "Provide latest performance commentary for the Emerging Markets Fund",
    #                 "Explain reasons for the underperformance of the Emerging Markets Fund",
    #                 "Assess if the current allocation is still suitable for a medium-risk tolerance profile",
    #                 "Discuss the significant decline in portfolio value",
    #                 "Address customer's concerns about the declining trend in portfolio value",
    #                 "Request for portfolio performance update",
    #                 "Inquiry about Emerging Markets Fund underperformance",
    #                 "Request for explanation on fund underperformance",
    #                 "Advice request on current allocation suitability",
    #                 "Assessment request for medium-risk tolerance profile",
    #                 "Request for portfolio performance update",
    #                 "Inquiry about Emerging Markets Fund underperformance",
    #                 "Request for explanation on portfolio value decline",
    #                 "Seeking advice on current allocation suitability",
    #                 "Confirmation of risk tolerance profile",
    #                 "Request for portfolio performance update",
    #                 "Inquiry about Emerging Markets Fund underperformance",
    #                 "Request for advice on current allocation suitability",
    #                 "Concern about declining portfolio value",
    #                 "Need for financial management assistance due to health issues",
    #             ],
    #         },
    #     },
    #     {
    #         "category": "Charges, Fees & Costs",
    #         "metadata": {
    #             "description": "Clarification or disputes regarding product or advice-related charges.",
    #             "date": "09-15-2025",
    #             "tags": [],
    #             "intents": [
    #                 "Request for detailed breakdown of charges on Balanced Portfolio Fund",
    #                 "Inquiry about ongoing charges figure (OCF) for the fund",
    #                 "Question about platform fees and adviser remuneration",
    #                 "Seeking information on frequency and impact of charges on investment performance",
    #                 "Request for a sample illustration of charges over a 5-10 year period",
    #                 "Request for detailed breakdown of charges",
    #                 "Inquiry about duplicate charges",
    #                 "Request for refund of unjustified fees",
    #                 "Seeking assistance in handling deceased's investment accounts",
    #                 "Need help in managing deceased's estate",
    #                 "Customer wants to discuss annual statement",
    #                 "Customer noticed multiple charges",
    #                 "Customer seeks explanation for charges",
    #                 "Customer requests review of account activity",
    #                 "Customer may want to dispute charges",
    #             ],
    #         },
    #     },
    #     {
    #         "category": "Advice & Guidance Requests",
    #         "metadata": {
    #             "description": "Requests for regulated advice or help distinguishing guidance from advice.",
    #             "date": "09-15-2025",
    #             "tags": [],
    #             "intents": [
    #                 "Request for information on retirement investment options",
    #                 "Seeking guidance on choosing between annuity and income drawdown",
    #                 "Inquiry about access to a panel of financial advisers",
    #                 "Request for a comparison of annuity versus drawdown",
    #                 "Desire for long-term financial security advice",
    #                 "Request for advice on increasing pension contributions",
    #                 "Inquiry about investing more into ISA",
    #                 "Desire to save for a home purchase in three years",
    #                 "Need for preparation for long-term retirement needs",
    #                 "Request for a call with a financial adviser",
    #             ],
    #         },
    #     },
    #     {
    #         "category": "Adviser & Intermediary Support",
    #         "metadata": {
    #             "description": "Correspondence from adviser firms on client servicing and remuneration.",
    #             "date": "09-15-2025",
    #             "tags": [],
    #             "intents": [
    #                 "Request for updated pension plan valuation",
    #                 "Inquiry about current fund allocation details",
    #                 "Confirmation of adviser charge application",
    #                 "Notification of potential changes in adviser charge",
    #                 "Confirmation of adviser portal access",
    #                 "Intent to act as an adviser for Hannah Lee",
    #                 "Intent to communicate with support",
    #                 "Intent to request for client information",
    #                 "Intent to discuss client's financial situation",
    #                 "Intent to provide financial advice for client",
    #                 "Intent to confirm identity as appointed adviser",
    #                 "Intent to discuss client Hannah Lee's account",
    #                 "Intent to request for support from the financial service organization",
    #                 "Intent to communicate on behalf of client Hannah Lee",
    #                 "Intent to initiate a financial advisory process for client Hannah Lee",
    #             ],
    #         },
    #     },
    #     {
    #         "category": "Transfers & Portability",
    #         "metadata": {
    #             "description": "Pension, ISA, or investment transfer and re-registration requests.",
    #             "date": "09-15-2025",
    #             "tags": [],
    #             "intents": [
    #                 "Intent to transfer ISA to Bank of Accenture",
    #                 "Inquiry about required documentation for transfer",
    #                 "Question about method of transferring investments",
    #                 "Request for information on potential risks and mitigation during transfer",
    #                 "Inquiry about possible charges and need for contacting existing provider",
    #                 "Intent to transfer ISA account",
    #                 "Intent to switch financial service provider",
    #                 "Intent to seek assistance after a bereavement",
    #                 "Intent to manage inherited assets",
    #                 "Intent to update personal information",
    #             ],
    #         },
    #     },
    #     {
    #         "category": "Retirement Planning & Options",
    #         "metadata": {
    #             "description": "Queries on retirement income choices, annuities, and forecasts.",
    #             "date": "09-15-2025",
    #             "tags": [],
    #             "intents": [
    #                 "Provide retirement options pack",
    #                 "Show indicative income preciously released: Provide retirement options pack",
    #                 "Show indicative projections for potential income",
    #                 "Provide necessary forms for initiating retirement options",
    #                 "Assist in retirement planning",
    #             ],
    #         },
    #     },
    #     {
    #         "category": "Taxation & Allowances",
    #         "metadata": {
    #             "description": "Questions on allowances, limits, or tax treatment of products.",
    #             "date": "09-15-2025",
    #             "tags": [],
    #             "intents": [
    #                 "Request for confirmation of pension contributions for the current tax year",
    #                 "Request for breakdown of pension contributions including employer, personal contributions and tax relief",
    #                 "Inquiry about potential risk of exceeding annual pension allowance",
    #                 "Interest in availability of carry-forward allowances",
    #                 "Request for confirmation of available carry-forward allowances",
    #                 "Request for remaining ISA allowance information",
    #                 "Report of spouse's death",
    #                 "Request for financial management assistance",
    #                 "Seeking support for bereavement circumstances",
    #                 "Inquiry about changes in financial status due to spouse's death",
    #             ],
    #         },
    #     },
    #     {
    #         "category": "Complaints & Service Issues",
    #         "metadata": {
    #             "description": "Expressions of dissatisfaction or formal complaints about service.",
    #             "date": "09-15-2025",
    #             "tags": [],
    #             "intents": [
    #                 "Request for update on ISA transfer status",
    #                 "Seek explanation for delay in ISA transfer",
    #                 "Inquire about completion date for ISA transfer",
    #                 "Query about potential compensation for inconvenience",
    #                 "Express dissatisfaction over delayed ISA transfer",
    #                 "Express dissatisfaction with service received",
    #                 "Seek resolution for poor service",
    #                 "Communicate with complaints team",
    #                 "Report negative customer experience",
    #                 "Request for improved service",
    #             ],
    #         },
    #     },
    #     {
    #         "category": "Regulatory & Compliance Disclosures",
    #         "metadata": {
    #             "description": "Data requests, AML checks, or regulatory communications.",
    #             "date": "09-15-2025",
    #             "tags": [],
    #             "intents": [
    #                 "Request for personal data under GDPR",
    #                 "Inquiry about identity verification documents",
    #                 "Request for internal notes and correspondence",
    #                 "Inquiry about data delivery method",
    #                 "Inquiry about data delivery timeframe",
    #                 "Request for latest regulatory disclosures",
    #                 "Inquiry about best execution policy",
    #                 "Request for conflicts of interest statement",
    #                 "Inquiry about current privacy notice",
    #                 "Review of data protection rights under UK GDPR regulations",
    #                 "Request for latest copies of regulatory disclosures",
    #                 "Inform about recent job loss",
    #                 "Express inability to maintain regular payments",
    #                 "Seek financial advice due to redundancy",
    #                 "Inquire about possible financial relief options",
    #             ],
    #         },
    #     },
    #     {
    #         "category": "Corporate & Workplace Schemes",
    #         "metadata": {
    #             "description": "Employer or trustee correspondence on scheme setup and servicing.",
    #             "date": "09-15-2025",
    #             "tags": [],
    #             "intents": [
    #                 "Intent to enroll new employees into pension scheme",
    #                 "Intent to understand the process for submitting first contributions",
    #                 "Intent to confirm monthly contribution deadlines",
    #                 "Intent to know when new employees will receive their welcome pack and investment details",
    #                 "Intent to inquire about availability of quarterly trustee-level reporting",
    #                 "Intent to communicate with the financial service team",
    #                 "Intent to represent the company as the HR manager",
    #                 "Intent to prepare for employee-related tasks",
    #                 "Intent to seek financial services for employees",
    #                 "Intent to establish a relationship between the company and the financial service organization",
    #             ],
    #         },
    #     },
    #     {
    #         "category": "Digital Access & Platform Queries",
    #         "metadata": {
    #             "description": "Issues with portals, online transactions, or digital document access.",
    #             "date": "09-15-2025",
    #             "tags": [],
    #             "intents": [
    #                 "Resolve login issue for online portal",
    #                 "Reset and provide instructions for password update",
    #                 "Confirm if system updates are affecting access",
    #                 "Provide expected resolution date for system updates",
    #                 "Confirm restoration of access to online portal",
    #             ],
    #         },
    #     },
]
