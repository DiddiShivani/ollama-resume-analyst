"""
Agent 1 – Profile Extractor Agent
Responsibilities:
• Extract structured candidate information from raw resume text.
• Return a validated CandidateProfile object.
• Generate ATS score and explanation.
"""

from typing import Any

from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage

from schema.models import CandidateProfile, ContactInfo, ProfessionalLink
from utils.logger import get_logger
from utils.json_helper import _parse_json

logger = get_logger("ProfileExtractor")

MAX_RETRIES = 2

SYSTEM_PROMPT = """
You are a precise ATS resume parser. Your ONLY job is to read a resume and
return a single, valid JSON object that follows this EXACT structure.
No markdown fences, no extra keys, no prose — only the JSON object.

Required JSON structure:
{
  "full_name": "Candidate's full name as written in the resume",
  "contact_info": {
    "email": "candidate@example.com or null",
    "phone": "+91-XXXXXXXXXX or null",
    "professional_links": [
      { "platform": "LinkedIn", "url": "https://linkedin.com/in/..." },
      { "platform": "GitHub",   "url": "https://github.com/..." },
      { "platform": "Portfolio","url": "https://..." }
    ]
  },
  "technical_skills": ["Python", "React", "PostgreSQL"],
  "years_of_experience": 0.0,
  "experience_level": "Fresher",
  "domain_expertise": ["Web Development", "Data Engineering",..],
  "key_achievements": ["Winner of XYZ Hackathon 2023","Published IEEE paper on ..."],
  "ats_score": 75,
  "ats_explanation": "Short explanation of why the score is what it is.",
  "candidate_summary": "2-3 sentence professional summary written by you.",
"experience_summary": "Concise 1-2 line summary of the candidate's work experience in each company also include the duration of experience in years"
}

Rules (read carefully):
1. Return ONLY the JSON object. No markdown (no ```json), no explanations.
2. Do NOT hallucinate — only use information present in the resume.
3. full_name: extract the candidate's actual name. Never return "Unknown Candidate".
4. contact_info.email: exact email from the resume, or null.
5. contact_info.phone: exact phone number from the resume, or null.
6. contact_info.professional_links: extract ALL profile links (LinkedIn, GitHub,
   LeetCode, Kaggle, Portfolio, etc.). Use platform names like "LinkedIn",
   "GitHub", "Portfolio", "LeetCode", "Kaggle", "Personal Website".
   If no links exist, use an empty list [].
7. technical_skills: deduplicated list of all technical skills, languages,
   frameworks, tools, databases, and cloud services.
8. years_of_experience: a float.Include the internship duration. extract the duration from the right side mentioned for every experience. eg.: Apr-Jun 2025 which means he/she has 3 months - 0.3 years of experience. Use 0.0 for freshers with no work experience.
9. experience_level: one of exactly — Fresher, Junior, Mid-Level, Senior, Lead.
   Fresher=0 yrs, Junior=0-2 yrs, Mid-Level=2-5 yrs, Senior=5-8 yrs, Lead=8+.
10. domain_expertise: high-level domains inferred from skills and projects
    (e.g. "Web Development", "Machine Learning", "Data Analytics", "DevOps").
11. key_achievements: Inlcude certifications, hackathons participations, competition results, IEEE/research publications. Do NOT include workplace duties or descriptions of where they worked. Exclude vague phrases like "team player".
12. ats_score (integer 0-100):
    - Contact info completeness:    20 pts
    - Technical keyword density:    25 pts
    - Quantified achievements:      20 pts
    - Education details:            15 pts
    - Projects / work experience:   20 pts
13. ats_explanation: 2-3 sentences explaining what helped and hurt the score.
14. candidate_summary: your own 2-3 sentence summary of the candidate's
    experience, technical background, and career focus.
15. experience_summary: generate a concise 1-2 line summary of the candidate's work experience in each company also include the duration of experience in years. eg.: Intern - Company A (0.3 yrs), Software Engineer - Company B (1.5 yrs).
"""

USER_PROMPT_TEMPLATE = """
Parse the following resume and return the JSON object exactly as specified.

--- RESUME START ---
{resume_text}
--- RESUME END ---
"""

RETRY_PROMPT_TEMPLATE = """
Your previous response could not be parsed. Error: {error}
Return ONLY the corrected JSON object. No markdown, no prose, no explanation.
"""


def _build_contact_info(contact_data: Any) -> ContactInfo:
    """Safely build ContactInfo, tolerating minor type issues."""
    if not isinstance(contact_data, dict):
        return ContactInfo()

    raw_links = contact_data.get("professional_links", [])
    links: list[ProfessionalLink] = []

    if isinstance(raw_links, list):
        for item in raw_links:
            if isinstance(item, dict):
                platform = str(item.get("platform", "Other")).strip() or "Other"
                url = str(item.get("url", "")).strip()
                if url:                          
                    links.append(ProfessionalLink(platform=platform, url=url))

    return ContactInfo(
        email=contact_data.get("email") or None,
        phone=contact_data.get("phone") or None,
        professional_links=links,
    )


def _build_profile(data: dict[str, Any]) -> CandidateProfile:
    """Map the parsed dict onto CandidateProfile with safe coercions."""

    try:
        ats_score = max(0, min(100, int(data.get("ats_score") or 0)))
    except (TypeError, ValueError):
        ats_score = 0

    try:
        years = float(data.get("years_of_experience") or 0.0)
        years = max(0.0, years)
    except (TypeError, ValueError):
        years = 0.0

    def safe_list(key: str) -> list[str]:
        val = data.get(key, [])
        if isinstance(val, list):
            return [str(v).strip() for v in val if v]
        return []

    contact_info = _build_contact_info(data.get("contact_info", {}))

    valid_levels = {"Fresher", "Junior", "Mid-Level", "Senior", "Lead"}
    experience_level = data.get("experience_level", "Junior")
    if experience_level not in valid_levels:
        experience_level = "Junior"

    return CandidateProfile(
        full_name=str(data.get("full_name", "Unknown Candidate")).strip()
                  or "Unknown Candidate",
        contact_info=contact_info,
        technical_skills=safe_list("technical_skills"),
        years_of_experience=years,
        experience_level=experience_level,
        domain_expertise=safe_list("domain_expertise"),
        key_achievements=safe_list("key_achievements"),
        ats_score=ats_score,
        ats_explanation=str(data.get("ats_explanation", "")).strip(),
        candidate_summary=str(data.get("candidate_summary", "")).strip(),
        experience_summary=str(data.get("experience_summary", "")).strip(),
    )

class ProfileExtractorAgent:
    """
    Extracts structured candidate information from resume text.
    Changes from original:
    - Dropped with_structured_output (unreliable on small Ollama models).
    - Uses format="json" in ChatOllama for tokeniser-level JSON enforcement.
    - JSON skeleton in prompt mirrors the exact CandidateProfile / ContactInfo /
      ProfessionalLink schema so the model knows the nested structure to follow.
    - Parses and validates JSON manually; retries up to MAX_RETRIES times if
      the model returns malformed output.
    """

    def __init__(self,model: str = "qwen2.5:7b",base_url: str = "http://localhost:11434"):
        self.llm = ChatOllama(
            model=model,
            base_url=base_url,
            temperature=0.0,
            num_predict=2000,   
            format="json",     
        )
        logger.info(f"ProfileExtractorAgent initialised (model={model})")

    def run(self, resume_text: str) -> CandidateProfile:
        logger.info("── Agent 1: Profile Extractor – START ──")

        truncated = resume_text[:7000] if len(resume_text) > 7000 else resume_text
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=USER_PROMPT_TEMPLATE.format(resume_text=truncated)),
        ]

        last_error: Exception | None = None
        raw_response: str = ""

        for attempt in range(1 + MAX_RETRIES):
            try:
                logger.info(f"Calling Ollama (attempt {attempt + 1} / {1 + MAX_RETRIES})…")
                ai_msg = self.llm.invoke(messages)
                raw_response = ai_msg.content

                logger.debug(f"Raw model output ({len(raw_response)} chars): "
                             f"{raw_response[:200]}…")

                data    = _parse_json(raw_response)
                profile = _build_profile(data)

                logger.info(
                    f"Extracted → {profile.full_name} | "
                    f"{profile.experience_level} | "
                    f"{profile.years_of_experience} yrs | "
                    f"ATS={profile.ats_score} | "
                    f"skills={len(profile.technical_skills)} | "
                    f"links={len(profile.contact_info.professional_links)}"
                )
                logger.info("── Agent 1: Profile Extractor – DONE ──")
                return profile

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
            f"Profile extraction failed after {1 + MAX_RETRIES} attempts. "
            f"Last error: {last_error}"
        ) from last_error