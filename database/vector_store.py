"""
database/vector_store.py
------------------------
ChromaDB-backed vector store used by the JD Matcher agent to suggest
similar job roles based on the candidate's skill profile.

On first run, the collection is seeded with 12 pre-defined job role
descriptions. On subsequent runs the existing data is reused.
"""

import chromadb
from chromadb.utils import embedding_functions
from utils.logger import get_logger

logger = get_logger("VectorStore")

JOB_ROLES = [
    {
        "id": "role_01",
        "title": "Frontend Developer",
        "description": (
            "React, Vue, Angular, JavaScript, TypeScript, CSS, HTML, "
            "responsive design, web performance, UI/UX, accessibility"
        ),
    },
    {
        "id": "role_02",
        "title": "Backend Developer",
        "description": (
            "Python, Java, Node.js, Go, REST APIs, GraphQL, SQL, "
            "PostgreSQL, microservices, system design, server-side logic"
        ),
    },
    {
        "id": "role_03",
        "title": "Full Stack Developer",
        "description": (
            "React, Node.js, Python, Django, Flask, databases, REST APIs, "
            "full stack, cloud deployment, Docker, CI/CD"
        ),
    },
    {
        "id": "role_04",
        "title": "Data Scientist",
        "description": (
            "Python, R, pandas, numpy, scikit-learn, machine learning, "
            "statistics, data analysis, visualization, Jupyter, A/B testing"
        ),
    },
    {
        "id": "role_05",
        "title": "Machine Learning Engineer",
        "description": (
            "TensorFlow, PyTorch, deep learning, neural networks, model "
            "deployment, MLOps, Python, feature engineering, transformers, LLM"
        ),
    },
    {
        "id": "role_06",
        "title": "DevOps / Platform Engineer",
        "description": (
            "Docker, Kubernetes, Terraform, CI/CD, Jenkins, GitHub Actions, "
            "AWS, GCP, Azure, Linux, infrastructure as code, monitoring"
        ),
    },
    {
        "id": "role_07",
        "title": "Cloud Solutions Architect",
        "description": (
            "AWS, Azure, GCP, cloud architecture, microservices, serverless, "
            "security, scalability, cost optimisation, SLAs, Well-Architected"
        ),
    },
    {
        "id": "role_08",
        "title": "Data Engineer",
        "description": (
            "Apache Spark, Hadoop, Kafka, Airflow, ETL, data pipelines, "
            "data warehouse, Snowflake, BigQuery, dbt, Python, SQL"
        ),
    },
    {
        "id": "role_09",
        "title": "Security / Cybersecurity Engineer",
        "description": (
            "penetration testing, SIEM, SAST/DAST, network security, "
            "vulnerability assessment, compliance, OWASP, zero trust, IAM"
        ),
    },
    {
        "id": "role_10",
        "title": "Mobile Developer",
        "description": (
            "iOS, Android, React Native, Flutter, Swift, Kotlin, "
            "mobile UX, App Store, Play Store, push notifications, offline sync"
        ),
    },
    {
        "id": "role_11",
        "title": "QA / Automation Engineer",
        "description": (
            "Selenium, Playwright, pytest, unit testing, integration testing, "
            "test plans, CI integration, quality assurance, performance testing"
        ),
    },
    {
        "id": "role_12",
        "title": "AI / NLP Engineer",
        "description": (
            "LLMs, transformers, Hugging Face, LangChain, RAG, fine-tuning, "
            "prompt engineering, NLP, text classification, embeddings, OpenAI"
        ),
    },
]


class VectorStore:
    """
    Thin wrapper around ChromaDB.
    Usage:
        vs = VectorStore()
        roles = vs.find_similar_roles("Python machine learning scikit-learn", n=3)
    """

    def __init__(self, persist_directory: str = "./chroma_db"):
        """
        Initialise (or reopen) the persistent ChromaDB client.
        Seeds the job-roles collection if it is empty.
        """
        try:
            self.client = chromadb.PersistentClient(path=persist_directory)
            self.embedding_fn = embedding_functions.DefaultEmbeddingFunction()
            self.collection = self._get_or_create_collection()
            self._seed_job_roles()
            logger.info("VectorStore initialised successfully")
        except Exception as e:
            logger.error(f"VectorStore init failed: {e}")
            self.collection = None  

    def _get_or_create_collection(self):
        """Get existing 'job_roles' collection or create a fresh one."""
        return self.client.get_or_create_collection(
            name="job_roles",
            embedding_function=self.embedding_fn,
            metadata={"hnsw:space": "cosine"}, 
        )

    def _seed_job_roles(self):
        """Populate the collection with pre-defined job roles (once only)."""
        try:
            existing_count = self.collection.count()
            if existing_count >= len(JOB_ROLES):
                logger.info(f"ChromaDB already seeded ({existing_count} roles)")
                return

            self.collection.upsert(
                ids=[role["id"] for role in JOB_ROLES],
                documents=[role["description"] for role in JOB_ROLES],
                metadatas=[{"title": role["title"]} for role in JOB_ROLES],
            )
            logger.info(f"Seeded {len(JOB_ROLES)} job roles into ChromaDB")
        except Exception as e:
            logger.error(f"Failed to seed ChromaDB: {e}")


    def find_similar_roles(self, profile_text: str, n: int = 3) -> list[str]:
        """
        Query ChromaDB with the candidate's skill profile and return
        the titles of the most similar job roles.

        Args:
            profile_text: A string summarising the candidate's skills.
            n:            Number of results to return.

        Returns:
            List of job title strings (e.g. ["Data Scientist", "ML Engineer"]).
            Returns [] if the store is unavailable or the query fails.
        """
        if self.collection is None:
            logger.warning("VectorStore unavailable – skipping role suggestion")
            return []

        try:
            results = self.collection.query(
                query_texts=[profile_text],
                n_results=min(n, len(JOB_ROLES)),
            )
            titles = [meta["title"] for meta in results["metadatas"][0]]
            logger.info(f"ChromaDB suggested roles: {titles}")
            return titles
        except Exception as e:
            logger.error(f"ChromaDB query failed: {e}")
            return []