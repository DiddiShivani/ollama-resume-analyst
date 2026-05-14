"""
Agent 3 – Final Recommendation Agent
- takes the candidate profile and JD match result as input
- produces a final hire/maybe/no-hire recommendation with reasoning
- also generates a concise candidate summary for the hiring manager

"""

from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage

from schema.models import CandidateProfile, JDMatchResult, FinalRecommendation
from utils.logger import get_logger
from utils.json_helper import _safe_float, _safe_list, _extract_json_robust

logger = get_logger("RecommenderAgent")

def _safe_float(value, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_list(value) -> list:
    if isinstance(value, list):
        return [str(v) for v in value if v]
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return []


SYSTEM_PROMPT = """You are a senior hiring manager. You MUST respond with a single JSON object — no explanation, no markdown, no extra text.

Every field below is REQUIRED. Do not leave any field empty or as an empty list.

JSON schema you must fill:
{
  "final_decision": "<one of: Strong Hire | Hire | Maybe | No Hire>",
  "confidence_score": <number 0-100>,
  "candidate_summary": "<2-3 sentences about THIS candidate's background and fit>",
  "strengths": ["<specific strength 1>", "<specific strength 2>", "<specific strength 3>"],
  "risks": ["<specific gap or risk 1>", "<specific gap or risk 2>"],
  "interview_focus_areas": ["<topic 1>", "<topic 2>", "<topic 3>"],
  "next_steps": ["<concrete action 1>", "<concrete action 2>", "<concrete action 3>"]
}

Decision rules (follow strictly):
- JD match 70%+              → Strong Hire or Hire
- JD match 40-69%, ATS 75+  → Hire
- JD match 40-69%, ATS < 75 → Maybe
- JD match < 35%, ATS < 60  → No Hire
- NEVER return No Hire for a candidate with ATS score above 75

Field rules:
- strengths: reference the candidate's actual matched skills and experience
- risks: reference the actual missing skills from the JD
- next_steps: be specific, e.g. "Learn Kubernetes to close the DevOps gap" or "Add quantified project metrics to improve ATS score"
- Every list must contain 2 to 4 non-empty strings
- candidate_summary must be 2-3 complete sentences, not empty"""

USER_PROMPT_TEMPLATE = """Candidate: {name}
Experience Level: {level}
Years of Experience: {years}
Technical Skills: {skills}
Domain Expertise: {domains}
ATS Score: {ats_score}/100
ATS Explanation: {ats_explanation}
Key Achievements: {achievements}
Profile Summary: {candidate_summary}

JD Match: {similarity}%
Skills candidate HAS: {matching_skills}
Skills candidate LACKS: {missing_skills}
JD Improvement Suggestions: {suggestions}
Similar Roles: {suggested_roles}

Return the JSON hiring recommendation now."""


class RecommenderAgent:

    def __init__(self,model: str = "qwen2.5:7b",base_url: str = "http://localhost:11434"):
        self.llm = ChatOllama(
            model=model,
            base_url=base_url,
            temperature=0.1,      
            num_predict=1500,     
            format="json",        
        )
        logger.info(f"RecommenderAgent initialised (model={model})")

    def run(self,profile: CandidateProfile,jd_result: JDMatchResult) -> FinalRecommendation:
        logger.info("── Agent 3: Recommender – START ──")

        user_prompt = USER_PROMPT_TEMPLATE.format(
            name=profile.full_name,
            level=profile.experience_level,
            years=profile.years_of_experience,
            skills=", ".join(profile.technical_skills)              or "None listed",
            domains=", ".join(profile.domain_expertise)             or "None listed",
            ats_score=profile.ats_score,
            ats_explanation=profile.ats_explanation                 or "Not provided",
            achievements=", ".join(profile.key_achievements)        or "None listed",
            candidate_summary=profile.candidate_summary             or "Not provided",
            similarity=jd_result.similarity_percentage,
            matching_skills=", ".join(jd_result.matching_skills)    or "None",
            missing_skills=", ".join(jd_result.missing_skills)      or "None",
            suggestions=", ".join(jd_result.improvement_suggestions) or "None",
            suggested_roles=", ".join(jd_result.suggested_roles)    or "None",
        )

        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ]

        try:
            logger.info("Calling LLM for recommendation...")
            response = self.llm.invoke(messages)
            raw_text = response.content

            logger.info(f"[RAW LLM OUTPUT]\n{raw_text}\n[END RAW OUTPUT]")

            data = _extract_json_robust(raw_text)

            if not data:
                logger.error(
                    "JSON extraction failed — falling back to rule-based recommendation. "
                    f"Raw LLM output was:\n{raw_text}"
                )
                return self._fallback_recommendation(profile, jd_result)

            logger.info(f"Parsed JSON keys: {list(data.keys())}")

            result = FinalRecommendation(
                final_decision    = data.get("final_decision", "No Hire"),
                confidence_score  = _safe_float(data.get("confidence_score", 0.0)),
                candidate_summary = data.get("candidate_summary", ""),
                strengths         = _safe_list(data.get("strengths")),
                risks             = _safe_list(data.get("risks")),
                interview_focus_areas = _safe_list(data.get("interview_focus_areas")),
                next_steps        = _safe_list(data.get("next_steps")),
            )

            if not result.candidate_summary and not result.strengths:
                logger.warning("LLM returned JSON but fields are empty — using fallback")
                return self._fallback_recommendation(profile, jd_result)

            logger.info(
                f"Decision={result.final_decision} | "
                f"Confidence={result.confidence_score} | "
                f"Strengths={len(result.strengths)} | "
                f"Risks={len(result.risks)}"
            )
            logger.info("── Agent 3: Recommender – DONE ──")
            return result

        except Exception as e:
            logger.error(f"RecommenderAgent failed: {e}", exc_info=True)
            raise RuntimeError(f"Recommendation generation failed: {e}") from e

    def _fallback_recommendation(self,profile: CandidateProfile,jd_result: JDMatchResult) -> FinalRecommendation:

        pct = jd_result.similarity_percentage
        ats = profile.ats_score

        if pct >= 70:
            decision, confidence = "Strong Hire", 78.0
        elif pct >= 55:
            decision, confidence = "Hire", 65.0
        elif pct >= 35:
            if ats >= 85:
                decision, confidence = "Hire", 58.0
            else:
                decision, confidence = "Maybe", 45.0
        else:
            decision, confidence = "No Hire", 35.0

        top_matching = jd_result.matching_skills[:3]
        top_missing  = jd_result.missing_skills[:3]

        strengths = (
            [f"Strong JD alignment on: {', '.join(top_matching)}"]
            + ([f"High ATS score of {ats}/100 indicates well-structured resume"] if ats >= 75 else [])
            + ([f"{profile.years_of_experience} years of experience as {profile.experience_level}"])
        ) or ["Solid foundational profile"]

        risks = (
            ([f"Missing key JD skills: {', '.join(top_missing)}"] if top_missing else [])
            + ([f"JD match is only {pct:.0f}% — significant skill gaps remain"] if pct < 55 else [])
        ) or ["Verify depth of technical skills in interview"]

        interview_topics = (
            [f"Technical depth on {s}" for s in top_missing[:2]]
            + ["System design and problem-solving approach"]
        ) or ["General technical assessment"]

        next_steps = (
            [f"Upskill in: {s}" for s in top_missing[:2]]
            + (
                [f"Improve ATS score from {ats} to 85+ by adding quantified metrics"]
                if ats < 85 else []
            )
            + [f"Schedule technical screening focused on {', '.join(top_missing[:1]) or 'core skills'}"]
        ) or ["Proceed to technical screening"]

        return FinalRecommendation(
            final_decision    = decision,
            confidence_score  = confidence,
            candidate_summary = profile.candidate_summary or (
                f"{profile.full_name} is a {profile.experience_level} professional "
                f"with {profile.years_of_experience} years of experience in "
                f"{', '.join(profile.domain_expertise[:2]) or 'software development'}. "
                f"The resume scored {ats}/100 on ATS and shows a {pct:.0f}% match "
                f"against the target job description."
            ),
            strengths             = strengths[:4],
            risks                 = risks[:4],
            interview_focus_areas = interview_topics[:4],
            next_steps            = next_steps[:4],
        )