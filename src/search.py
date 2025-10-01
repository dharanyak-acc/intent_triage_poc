"""Database operations module for vector storage and similarity search."""

import logging
import os
import uuid

import dotenv
import openai
from qdrant_client import QdrantClient
from qdrant_client.http import models
from qdrant_client.http.models import PointStruct

from src import constants, utils

qdrant_client: QdrantClient = QdrantClient(":memory:")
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
dotenv.load_dotenv()
client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


def create_embeddings(text: str) -> list[float]:
    """Generate an embedding for the given text using OpenAI's API.

    Args:
        text (str): The text to generate an embedding for
        model (str): The OpenAI embedding model to use

    Returns:
        list[float]: The embedding vector

    """
    # logger.debug("Creating embeddings")
    try:
        response = openai.embeddings.create(input=text, model=constants.EMBEDDING_MODEL)
        embedding: list[float] = response.data[0].embedding
        # logger.debug("Embedding created successfully")
    except (openai.APIError, openai.RateLimitError, openai.AuthenticationError) as e:
        return f"OpenAI API Error: {e!s}"
    except (KeyError, ValueError) as e:
        return f"Processing Error: {e!s}"
    else:
        return embedding


def flatten_category_json(categories: list[dict]) -> list[dict]:
    """Flatten JSON to embed intents, with category as metadata.

    Args:
        categories (list[dict]): List of category dictionaries with intents and metadata

    Returns:
        list[dict]: Flattened list of intent dictionaries with category metadata

    """
    logger.info("Converting category details to flattened structure")
    flattened_data = []
    for each_category in categories:
        logger.debug("Processing category: {each_category['category']}")
        # if "category" in each_category:
        category_name = each_category["category"]
        description = each_category["metadata"]["description"]
        intents = each_category["metadata"]["intents"]
        for intent in intents:
            flattened_data.append(
                {
                    "text": intent,
                    "metadata": {"category": category_name, "description": description},
                },
            )
        # logger.debug("Flattened_data", flattened_data)
    return flattened_data


def initialize_qdrant_db_add_docs(collection_name: str, categories: list[dict]) -> None:
    """Initialize the Qdrant client with an in-memory instance.

    Create a collection with the appropriate configuration for OpenAI embeddings.

    Args:
        collection_name (str): collection name
        categories (list[dict]): List of category dictionaries with intents and metadata

    Returns:
        _type_: _description_

    """
    logger.info("Initializing qdrantDB")
    try:
        # Create collection in qdrant
        existing_collections = [
            c.name for c in qdrant_client.get_collections().collections
        ]
        logger.debug("Existing collections: {existing_collections}")

        # Populate the embeddings to the collection - COLLECTION_NAME_EMBEDDING
        if collection_name == constants.COLLECTION_NAME_EMBEDDING:
            if collection_name not in existing_collections:
                logger.info("Collection not found. Creating...")
                # flattened_data = flatten_category_json(categories)
                # logger.debug("Flattened %s items", len(flattened_data))
                qdrant_client.recreate_collection(
                    collection_name=collection_name,
                    vectors_config=models.VectorParams(
                        size=constants.VECTOR_SIZE,
                        distance=models.Distance.COSINE,
                    ),
                )
            else:
                logger.info("Collection %s already exists.", collection_name)
            logger.info("%s collection created successfully", collection_name)
            points: list[PointStruct] = []

            for i, item in enumerate(categories):
                doc_id = str(uuid.uuid4())
                embedding = create_embeddings(item["text"])
                item["metadata"]["id"] = doc_id

                point = PointStruct(
                    id=i,
                    vector=embedding,
                    payload={"text": item["text"], **item["metadata"]},
                )

                points.append(point)
            logger.debug("Categories embedding: --> %s", points)
            logger.debug("Created %s embedding points", len(points))

            qdrant_client.upsert(collection_name=collection_name, points=points)
            logger.info("%s collection created successfully", collection_name)

        if collection_name == constants.COLLECTION_NAME_INTENT_EMBEDDING:
            # Always create flattened_data regardless of collection existence
            flattened_data = flatten_category_json(categories)

            if collection_name not in existing_collections:
                logger.info("Collection not found. Creating...")
                logger.debug("Flattened {len(flattened_data)} items")
                qdrant_client.recreate_collection(
                    collection_name=collection_name,
                    vectors_config=models.VectorParams(
                        size=constants.VECTOR_SIZE,
                        distance=models.Distance.COSINE,
                    ),
                )
            else:
                logger.info("Collection %s already exists.", collection_name)

            logger.info(
                "%s collection created successfully",
                constants.COLLECTION_NAME_INTENT_EMBEDDING,
            )

            # Populate the embeddings to the collection
            points: list[PointStruct] = []

            for i, item in enumerate(flattened_data):
                doc_id = str(uuid.uuid4())
                embedding = create_embeddings(item["text"])
                item["metadata"]["id"] = doc_id

                point = PointStruct(
                    id=i,
                    vector=embedding,
                    payload={"text": item["text"], **item["metadata"]},
                )

                points.append(point)
            logger.debug("Created %s embedding points", len(points))

            qdrant_client.upsert(collection_name=collection_name, points=points)
            logger.info("Collections inserted successfully")
    except (ValueError, KeyError) as e:
        return f"Data processing error: {e!s}"
    except ConnectionError as e:
        return f"Qdrant connection error: {e!s}"


def embeddings_search(query: str, k: int = 3) -> dict:
    """Search for similar categories in the vector database.

    Args:
        query (str): The query text to search for
        k (int): Number of results to return (default: 3)

    Returns:
        dict: Dictionary containing top_3_results and best category

    """
    try:

        logger.debug("Searching in embeddings_search")
        # create embedding for ectracted text
        extracted_text_embedding = create_embeddings(query)

        results = qdrant_client.query_points(
            collection_name=constants.COLLECTION_NAME_EMBEDDING,
            query=extracted_text_embedding,
            limit=k,
        )
        search_result_categories = []
        for result in results.points:
            logger.debug("Text check: %s", result)
            logger.debug("Category: %s", result.payload.get("text"))
            logger.debug("Score (Cosine similarity): %s", result.score)
            search_result_categories.append(result.payload.get("text"))

        logger.debug("top_categories: -> %s", search_result_categories)

        category_response = utils.select_best_category(query, search_result_categories)
        index = category_response["best_category_index"]
        cost = category_response.get("cost")
        best_category = search_result_categories[index]
        logger.debug("Output category: %s, %s", best_category, type(best_category))
        result: dict = {}
        result["top_3_results"] = search_result_categories
        result["category"] = best_category
        result["search_cost"] = cost
    except (ValueError, KeyError) as e:
        return f"Data processing error: {e!s}"
    else:
        logger.debug("Search completed successfully in embeddings_search: %s", result)
        return result


def intent_embeddings_search(query: str, k: int = 3) -> dict:
    """Search for similar categories in the vector database.

    Args:
        query (str): The query text to search for
        k (int): Number of results to return (default: 3)

    Returns:
        dict: Dictionary containing top_3_results and best category

    """
    try:

        logger.debug("Searching in intent_embeddings_search")
        # create embedding for ectracted text
        extracted_text_embedding = create_embeddings(query)

        results = qdrant_client.query_points(
            collection_name=constants.COLLECTION_NAME_INTENT_EMBEDDING,
            query=extracted_text_embedding,
            limit=k,
        )
        search_result_categories = []
        for result in results.points:
            logger.debug("Text check: %s", result)
            logger.debug("Text: %s", result.payload.get("category"))
            logger.debug("Score (Cosine similarity): %s", result.score)
            search_result_categories.append(result.payload.get("category"))

        logger.debug("top_categories: -> %s", search_result_categories)

        category_response = utils.select_best_category(query, search_result_categories)
        index = category_response["best_category_index"]
        cost = category_response.get("cost")
        best_category = search_result_categories[index]
        logger.debug("Output category: %s", best_category)
        result: dict = {}
        result["top_3_results"] = search_result_categories
        result["category"] = best_category
        result["search_cost"] = cost
    except (ValueError, KeyError) as e:
        return f"Data processing error: {e!s}"
    else:
        logger.debug(
            "Search completed successfully in intent_embeddings_search: %s", result
        )
        return result


def insert_categories_to_db() -> None:
    """Insert categories into the vector database.

    Args:
        categories: List of category dictionaries to insert

    """
    initialize_qdrant_db_add_docs(
        constants.COLLECTION_NAME_EMBEDDING, constants.categories
    )
    initialize_qdrant_db_add_docs(
        constants.COLLECTION_NAME_INTENT_EMBEDDING, constants.intent_categories
    )
    logger.info("Inserting categories to DB completed")
