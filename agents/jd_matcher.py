"""
Agent 2 – JD Matcher Agent
Responsibilities:
  • Compare the candidate's extracted profile against a Job Description.
  • Identify matching skills, missing skills, and similarity percentage.
  • Generate 3 targeted improvement suggestions.
  • Use ChromaDB to suggest 2-3 similar job roles the candidate fits.
"""

from typing import Any

from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage

from schema.models import CandidateProfile, JDMatchResult
from database.vector_store import VectorStore
from utils.logger import get_logger
from utils.json_helper import _safe_list, _safe_float, _parse_json

logger = get_logger("JDMatcher")

MAX_RETRIES = 2

SYSTEM_PROMPT = """
You are a senior technical recruiter performing a precise skill-gap analysis.
Read the candidate profile and job description, then return a single valid JSON
object that follows this EXACT structure.
No markdown fences, no extra keys, no prose — only the JSON object.

Required JSON structure example:
{
  "similarity_percentage": x%,
  "matching_skills": ["Python", "PostgreSQL", "Docker",...],
  "missing_skills": ["Kubernetes", "AWS Lambda", "Terraform",...],
  "improvement_suggestions": [
    "Learn Kubernetes by completing the CKA certification to address the container orchestration gap.",
    "Build a small project using AWS Lambda and API Gateway to demonstrate serverless experience.",
    "Add Terraform to your Infrastructure-as-Code toolkit by following HashiCorp's official tutorials."
  ]
}
Rules (read carefully):
1. Return ONLY the JSON object. No markdown (no ```json), no explanation.
2. similarity_percentage: float between 0.0 and 100.0.
   Weight: skills overlap 40%, experience level alignment 40%, domain match 20%.
3. matching_skills: skills the candidate HAS that are explicitly required or
   preferred by the JD. Only include real technical skills, not soft skills.
4. missing_skills: skills the JD explicitly requires or strongly prefers that
   the candidate does NOT have in their profile.
5. improvement_suggestions: EXACTLY 3 items.
   - Each must start with an action verb (Learn, Build, Add, Complete, etc.).
   - Each must be specific and directly address a gap from missing_skills.
   - Include a concrete resource or method where possible.
6. Do NOT hallucinate skills — only compare what is present in both texts.
7. if the candidate doesnt have enough experience or skills to match the JD, similarity_percentage can be low but improvement_suggestions should still be actionable and encouraging.
"""

USER_PROMPT_TEMPLATE = """
Candidate Profile:
  Name:              {name}
  Experience Level:  {level}
  Years of Exp:      {years}
  Technical Skills:  {skills}
  Domain Expertise:  {domains}
  Key Achievements:  {achievements}

Job Description:
{jd_text}

Perform the skill-gap analysis and return the JSON object.
"""

RETRY_PROMPT_TEMPLATE = """
Your previous response could not be parsed. Error: {error}

Return ONLY the corrected JSON object. No markdown, no prose, no explanation.
"""

def _build_result(
    data: dict[str, Any],
    suggested_roles: list[str],
) -> JDMatchResult:
    """Map the parsed dict onto JDMatchResult with safe coercions."""
    suggestions = _safe_list(data.get("improvement_suggestions"))

    while len(suggestions) < 3:
        suggestions.append("Review the job description for additional skill gaps.")
    suggestions = suggestions[:3]

    return JDMatchResult(
        similarity_percentage=_safe_float(data.get("similarity_percentage", 0.0)),
        matching_skills=_safe_list(data.get("matching_skills")),
        missing_skills=_safe_list(data.get("missing_skills")),
        improvement_suggestions=suggestions,
        suggested_roles=suggested_roles,
    )

class JDMatcherAgent:
    """
    Matches a CandidateProfile against a Job Description.
    Also queries ChromaDB to find similar roles for the candidate.
    """

    def __init__(
        self,
        model: str = "qwen2.5:7b",
        base_url: str = "http://localhost:11434",
        vector_store: VectorStore = None,
    ):
        self.llm = ChatOllama(
            model=model,
            base_url=base_url,
            temperature=0.1,
            num_predict=1500,
            format="json",          
        )
        self.vector_store = vector_store or VectorStore()
        logger.info(f"JDMatcherAgent initialised (model={model})")

    def run(self, profile: CandidateProfile, jd_text: str) -> JDMatchResult:
        logger.info("── Agent 2: JD Matcher – START ──")

        user_prompt = USER_PROMPT_TEMPLATE.format(
            name=profile.full_name,
            level=profile.experience_level,
            years=profile.years_of_experience,
            skills=", ".join(profile.technical_skills) or "Not specified",
            domains=", ".join(profile.domain_expertise) or "Not specified",
            achievements="; ".join(profile.key_achievements[:3]) or "None listed",
            jd_text=jd_text[:2500],     
        )

        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ]

        profile_query = " ".join(
            profile.technical_skills + profile.domain_expertise
        )
        try:
            suggested_roles = self.vector_store.find_similar_roles(
                profile_query, n=3
            )
        except Exception as e:
            logger.warning(f"ChromaDB role lookup failed (non-fatal): {e}")
            suggested_roles = []

        last_error: Exception | None = None
        raw_response: str = ""

        for attempt in range(1 + MAX_RETRIES):
            try:
                logger.info(
                    f"Calling Ollama (attempt {attempt + 1} / {1 + MAX_RETRIES})…"
                )
                ai_msg = self.llm.invoke(messages)
                raw_response = ai_msg.content

                logger.debug(
                    f"Raw model output ({len(raw_response)} chars): "
                    f"{raw_response[:200]}…"
                )

                data   = _parse_json(raw_response)
                result = _build_result(data, suggested_roles)

                logger.info(
                    f"JD match complete: {result.similarity_percentage:.1f}% | "
                    f"Matching={len(result.matching_skills)} | "
                    f"Missing={len(result.missing_skills)} | "
                    f"Roles={len(result.suggested_roles)}"
                )
                logger.info("── Agent 2: JD Matcher – DONE ──")
                return result

            except (ValueError, Exception) as exc:
                last_error = exc
                logger.warning(f"Attempt {attempt + 1} failed: {exc}")

                if attempt < MAX_RETRIES:
                    messages.append(HumanMessage(content=raw_response))
                    messages.append(
                        HumanMessage(
                            content=RETRY_PROMPT_TEMPLATE.format(error=str(exc))
                        )
                    )

        logger.error(f"All {1 + MAX_RETRIES} attempts failed.")
        raise RuntimeError(
            f"JD matching failed after {1 + MAX_RETRIES} attempts. "
            f"Last error: {last_error}"
        ) from last_error