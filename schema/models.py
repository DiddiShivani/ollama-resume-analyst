"""
Pydantic models that define the structured output contracts for every agent.
All agents MUST return data that conforms to these models.
"""

from pydantic import BaseModel, Field
from typing import List, Optional
from pydantic import EmailStr, ConfigDict

class ProfessionalLink(BaseModel):
    """
    Professional profile or portfolio links found in the resume.
    """
    platform: str = Field(
        default="Other",
        description="Platform name such as LinkedIn, GitHub, Portfolio, LeetCode, Kaggle, or Personal Website."
    )
    url: str = Field(
        default="",
        description="Full URL to the professional profile."
    )

class ContactInfo(BaseModel):
    """
    Candidate contact details extracted from the resume.
    """
    email: Optional[EmailStr] = Field(
        default=None,
        description="Primary email address of the candidate."
    )
    phone: Optional[str] = Field(
        default=None,
        description="Candidate phone number including country code if available."
    )
    professional_links: List[ProfessionalLink] = Field(
        default_factory=list,
        description="Professional profile links and portfolio URLs."
    )

class CandidateProfile(BaseModel):
    """
    Structured candidate profile extracted from a resume.
    Produced by the Profile Extractor Agent.
    """
    model_config = ConfigDict(extra="ignore")
    full_name: str = Field(
        default="Unknown Candidate",
        description="Candidate's full name."
    )
    contact_info: ContactInfo = Field(
        default_factory=ContactInfo,
        description="Candidate contact information and professional links."
    )
    technical_skills: List[str] = Field(
        default_factory=list,
        description="Technical skills including programming languages, frameworks, tools, databases, and cloud technologies."
    )
    years_of_experience: float = Field(
        default=0.0,
        ge=0.0,
        description="Estimated total years of professional experience."
    )
    experience_level: str = Field(
        default="Junior",
        description="Candidate seniority level: Fresher, Junior, Mid-Level, Senior, or Lead."
    )
    domain_expertise: List[str] = Field(
        default_factory=list,
        description="Primary domains such as Machine Learning, Data Engineering, Backend Development, DevOps, or Web Development."
    )

    key_achievements: List[str] = Field(
        default_factory=list,
        description="Important achievements,certifications, licenses or completed courses, awards"
    )
    ats_score: int = Field(
        default=0,
        ge=0,
        le=100,
        description="Estimated ATS resume quality score between 0 and 100."
    )
    ats_explanation: str = Field(
        default="",
        description="Short explanation of the ATS score including formatting, keyword usage, and resume structure quality."
    )
    experience_summary: str = Field(
        default="",
        description="Concise 1-2 line summary of the candidate's work experience in each company also include the duration of experience in years"
    )
    candidate_summary: str = Field(
        default="",
        description="Concise 2-3 lines professional summary describing experience, technical background, and career focus."
    )

class JDMatchResult(BaseModel):
    """
    Skill-gap analysis between candidate profile and job description.
    Produced by the JD Matcher agent.
    """
    similarity_percentage: float = Field(
        default=0.0, ge=0.0, le=100.0,
        description="Overall match percentage between resume and JD"
    )
    matching_skills: List[str] = Field(
        default_factory=list,
        description="Skills the candidate HAS that are required by the JD"
    )
    missing_skills: List[str] = Field(
        default_factory=list,
        description="Skills required by the JD that the candidate LACKS"
    )
    improvement_suggestions: List[str] = Field(
        default_factory=list,
        description="3 actionable suggestions to improve the match"
    )
    suggested_roles: List[str] = Field(
        default_factory=list,
        description="2-3 similar job titles the candidate might suit (from ChromaDB)"
    )

class FinalRecommendation(BaseModel):
    """
    Consolidated hire / no-hire / maybe decision.
    Produced by the Recommender agent.
    """
    final_decision: str = Field(
        default="No Hire",
        description="Final decision: Strong Hire | Hire | Maybe | No Hire"
    )
    confidence_score: float = Field(
        default=0.0, ge=0.0, le=100.0,
        description="Confidence in the decision (0.0–100.0)"
    )
    candidate_summary: str = Field(
        default="",
        description="Short professional summary of the candidate"
    )
    strengths: List[str] = Field(default_factory=list)
    risks: List[str] = Field(default_factory=list)
    ats_improvements: List[str] = Field(
        default_factory=list,
        description="Exactly 3 suggestions to improve ATS score"
    )
    skill_gap_actions: List[str] = Field(
        default_factory=list,
        description="Exactly 3 suggestions to close the JD skill gaps"
    )
    interview_focus_areas: List[str] = Field(default_factory=list)