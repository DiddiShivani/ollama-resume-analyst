
"""
AI Resume Analyzer – Streamlit App
Agents: Profile Extractor | JD Matcher | Recommendation
"""

import streamlit as st

from agents.profile_extractor import ProfileExtractorAgent
from agents.jd_matcher import JDMatcherAgent
from agents.recommender import RecommenderAgent
from schema.models import CandidateProfile, JDMatchResult, FinalRecommendation
from utils.pdf_parser import extract_text_from_pdf
from utils.logger import get_logger

logger = get_logger("APP")

st.set_page_config(
    page_title="AI Resume Analyzer",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)


st.markdown("""
<style>

/* ── Base ── */
.stApp {
    background: linear-gradient(135deg, #0b1020 0%, #111827 45%, #0f172a 100%);
    color: #f8fafc;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: #0f172a;
    border-right: 1px solid #1e293b;
    width: 250px !important;
}
section[data-testid="stSidebar"] * { color: #f8fafc !important; }

/* ── Typography ── */
h1, h2, h3, h4          { color: #ffffff !important; font-weight: 700; }
p, span, label, div      { color: #cbd5e1; }

/* ── Buttons ── */
.stButton > button {
    width: 100%;
    background: linear-gradient(90deg, #4f46e5, #2563eb);
    color: white; border: none; border-radius: 12px;
    padding: 0.7rem 1rem; font-weight: 600; transition: all 0.3s ease;
}
.stButton > button:hover {
    transform: translateY(-1px);
    background: linear-gradient(90deg, #4338ca, #1d4ed8);
    color: white;
}

/* ── Radio ── */
.stRadio > div { gap: 12px; }
.stRadio label {
    background: #172033; padding: 12px 16px; border-radius: 12px;
    border: 1px solid #263041; margin-bottom: 10px;
    display: flex; align-items: center; font-weight: 500; transition: 0.2s ease;
}
.stRadio label:hover { border: 1px solid #4f46e5; background: #1e293b; }

/* ── Tabs ── */
.stTabs [data-baseweb="tab"] {
    background: #172033; color: #f8fafc;
    border-radius: 12px 12px 0 0; padding: 10px 18px; margin-right: 8px;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(90deg, #4f46e5, #2563eb) !important;
    color: white !important;
}

/* ── Cards ── */
.custom-card {
    background: rgba(17, 24, 39, 0.9); border: 1px solid #263041;
    border-radius: 18px; padding: 24px; margin-bottom: 20px;
    box-shadow: 0 4px 20px rgba(0,0,0,0.25);
}
.summary-card {
    background: linear-gradient(135deg, #1e293b, #0f172a);
    border-left: 5px solid #6366f1; padding: 24px;
    border-radius: 18px; margin-bottom: 20px;
}

/* ── Decision badge ── */
.decision-strong-hire {
    background: linear-gradient(135deg, #064e3b, #065f46);
    border: 2px solid #059669; border-radius: 16px;
    padding: 20px 28px; text-align: center;
}
.decision-hire {
    background: linear-gradient(135deg, #1e3a5f, #1e3a8a);
    border: 2px solid #2563eb; border-radius: 16px;
    padding: 20px 28px; text-align: center;
}
.decision-maybe {
    background: linear-gradient(135deg, #451a03, #78350f);
    border: 2px solid #d97706; border-radius: 16px;
    padding: 20px 28px; text-align: center;
}
.decision-no-hire {
    background: linear-gradient(135deg, #4c0519, #7f1d1d);
    border: 2px solid #e11d48; border-radius: 16px;
    padding: 20px 28px; text-align: center;
}

/* ── Skill chips ── */
.chip-row  { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }
.chip-match {
    background: #064e3b; color: #6ee7b7; border: 1px solid #059669;
    border-radius: 20px; padding: 4px 14px; font-size: 0.82rem; font-weight: 600;
}
.chip-miss {
    background: #4c0519; color: #fda4af; border: 1px solid #e11d48;
    border-radius: 20px; padding: 4px 14px; font-size: 0.82rem; font-weight: 600;
}
.chip-skill {
    background: #1e3a5f; color: #93c5fd; border: 1px solid #2563eb;
    border-radius: 20px; padding: 4px 14px; font-size: 0.82rem; font-weight: 600;
}
.chip-domain {
    background: #1e1b4b; color: #a5b4fc; border: 1px solid #4f46e5;
    border-radius: 20px; padding: 4px 14px; font-size: 0.82rem; font-weight: 600;
}
.chip-role {
    background: #1c1917; color: #d4b483; border: 1px solid #a16207;
    border-radius: 20px; padding: 4px 14px; font-size: 0.82rem; font-weight: 600;
}

/* ── List items ── */
.suggestion-item {
    background: #172033; border-left: 3px solid #4f46e5;
    border-radius: 10px; padding: 12px 16px; margin-bottom: 10px;
    color: #e2e8f0; font-size: 0.9rem;
}
.achievement-item {
    background: #172033; border-left: 3px solid #f59e0b;
    border-radius: 10px; padding: 12px 16px; margin-bottom: 10px;
    color: #e2e8f0; font-size: 0.9rem;
}
.strength-item {
    background: #052e16; border-left: 3px solid #22c55e;
    border-radius: 10px; padding: 12px 16px; margin-bottom: 10px;
    color: #bbf7d0; font-size: 0.9rem;
}
.risk-item {
    background: #2d0a0a; border-left: 3px solid #ef4444;
    border-radius: 10px; padding: 12px 16px; margin-bottom: 10px;
    color: #fca5a5; font-size: 0.9rem;
}
.focus-item {
    background: #1c1917; border-left: 3px solid #f59e0b;
    border-radius: 10px; padding: 12px 16px; margin-bottom: 10px;
    color: #fde68a; font-size: 0.9rem;
}
.step-item {
    background: #0f172a; border-left: 3px solid #818cf8;
    border-radius: 10px; padding: 12px 16px; margin-bottom: 10px;
    color: #c7d2fe; font-size: 0.9rem;
}

/* ── Metrics ── */
[data-testid="metric-container"] {
    background: #111827; border: 1px solid #263041;
    padding: 20px; border-radius: 18px;
}

/* ── File uploader ── */
[data-testid="stFileUploader"] {
    background: #111827; border: 1px solid #263041;
    border-radius: 14px; padding: 10px;
}

/* ── Text area ── */
.stTextArea textarea {
    background: #111827 !important; color: #f8fafc !important;
    border: 1px solid #263041 !important; border-radius: 12px !important;
    font-size: 0.88rem !important; line-height: 1.6 !important;
}
.stTextArea label { color: #94a3b8 !important; font-size: 0.8rem !important; }

/* ── Divider ── */
hr { border-color: #1e293b !important; margin: 24px 0; }

/* ── Pipeline steps ── */
.pipeline-step {
    display: flex; align-items: center; gap: 12px;
    background: #111827; border: 1px solid #263041;
    border-radius: 12px; padding: 14px 18px; margin-bottom: 10px;
}
.pipeline-step .step-icon { font-size: 1.3rem; }
.pipeline-step .step-label { font-size: 0.9rem; color: #e2e8f0; font-weight: 500; }
.pipeline-step .step-status { margin-left: auto; font-size: 0.78rem; }
.step-done   { color: #6ee7b7; }
.step-pending { color: #64748b; }

</style>
""", unsafe_allow_html=True)

for key in ("profile", "jd_result", "rec_result"):
    if key not in st.session_state:
        st.session_state[key] = None

with st.sidebar:
    st.markdown('<div class="sidebar-title">🤖 AI Resume Analyzer</div>',
                unsafe_allow_html=True)
    navigation = st.radio(
        "Navigation", ["Platform Overview", "AI Agents"],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown("**Pipeline Status**")

    p_done = st.session_state.profile is not None
    j_done = st.session_state.jd_result is not None
    r_done = st.session_state.rec_result is not None

    def _step(icon, label, done):
        status_cls  = "step-done" if done else "step-pending"
        status_text = "✓ Done"   if done else "Pending"
        st.markdown(
            f'<div class="pipeline-step">'
            f'  <span class="step-icon">{icon}</span>'
            f'  <span class="step-label">{label}</span>'
            f'  <span class="step-status {status_cls}">{status_text}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

    _step("📄", "Profile Extractor", p_done)
    _step("🔍", "JD Matcher",        j_done)
    _step("🏆", "Recommender",       r_done)

st.markdown('<div class="main-title">AI Resume Analyzer</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Multi-Agent AI system for resume analysis, ATS evaluation, '
    'candidate screening, and hiring recommendations.</div>',
    unsafe_allow_html=True,
)

if navigation == "Platform Overview":

    st.markdown("## 🚀 About The Platform")
    st.markdown("""
<div class="custom-card">
This platform uses multiple AI agents powered by Ollama, LangChain, Streamlit,
and local LLMs. The system analyzes resumes and generates ATS compatibility
scores, candidate summaries, technical skill extraction, job description
matching, and final hiring recommendations.
</div>
""", unsafe_allow_html=True)

    st.markdown("## 🤖 AI Agents")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""<div class="custom-card"><h3>📄 Profile Extractor Agent</h3>
Extracts personal details, technical skills, certifications, domain expertise,
ATS score, and candidate summary from a PDF resume.</div>""", unsafe_allow_html=True)

        st.markdown("""<div class="custom-card"><h3>🔍 JD Matcher Agent</h3>
Compares the extracted candidate profile against a job description. Identifies
match percentage, missing skills, improvement suggestions, and similar roles.
Uses the Profile Extractor output directly — no re-upload needed.</div>""",
unsafe_allow_html=True)

    with col2:
        st.markdown("""<div class="custom-card"><h3>🏆 Recommendation Agent</h3>
Combines the Profile Extractor and JD Matcher outputs to produce a final
hiring decision (Strong Hire / Hire / Maybe / No Hire), confidence score,
strengths, risks, interview focus areas, and actionable next steps.</div>""",
unsafe_allow_html=True)

else:
    st.markdown("## 🤖 AI Agents")
    agent_tabs = st.tabs([
        "📄 Profile Extractor",
        "🔍 JD Matcher",
        "🏆 Recommendation",
    ])

    with agent_tabs[0]:

        st.markdown("""<div class="custom-card">
Upload a resume PDF to extract structured candidate information including
technical skills, ATS score, domain expertise, and a professional summary.
</div>""", unsafe_allow_html=True)

        resume_file = st.file_uploader("Upload Resume PDF", type=["pdf"],
                                       key="profile_upload")
        analyze_btn = st.button("Analyze Resume", key="analyze_resume")

        if analyze_btn:
            if not resume_file:
                st.error("Please upload a resume PDF.")
                st.stop()
            try:
                with st.spinner("Extracting resume text…"):
                    resume_text = extract_text_from_pdf(resume_file)
                with st.spinner("Running AI analysis…"):
                    profile = ProfileExtractorAgent().run(resume_text)
                st.session_state.profile = profile
                st.session_state.jd_result  = None
                st.session_state.rec_result = None
                st.success("Resume analysis completed!")
            except Exception as e:
                logger.error(f"Profile extraction error: {e}")
                st.error(f"Analysis failed: {e}")
                st.stop()

        profile: CandidateProfile | None = st.session_state.profile
        if profile:

            c1, c2 = st.columns([1, 2])
            with c1:
                st.markdown(f"""
<div class="custom-card" style="text-align:center;">
<div style="font-size:0.78rem;color:#94a3b8;margin-bottom:6px;">ATS SCORE</div>
<div style="font-size:2.6rem;font-weight:800;color:#6366f1;">
  {profile.ats_score}<span style="font-size:1rem;color:#64748b;">/100</span>
</div>
</div>""", unsafe_allow_html=True)
            with c2:
                st.markdown(f"""
<div class="custom-card">
<div style="font-size:0.78rem;color:#94a3b8;margin-bottom:8px;">ATS EXPLANATION</div>
<div style="color:#e2e8f0;font-size:0.9rem;">{profile.ats_explanation or "—"}</div>
</div>""", unsafe_allow_html=True)

            st.markdown(f"""
<div class="summary-card">
<div style="font-size:0.78rem;color:#94a3b8;margin-bottom:8px;">PROFESSIONAL SUMMARY</div>
<div style="color:#e2e8f0;">{profile.candidate_summary or "No summary generated."}</div>
</div>""", unsafe_allow_html=True)

            contact   = profile.contact_info
            links_html = " &nbsp;|&nbsp; ".join(
                f'<a href="{l.url}" style="color:#818cf8;">{l.platform}</a>'
                for l in contact.professional_links
            ) if contact.professional_links else "Not Available"

            st.markdown(f"""
<div class="custom-card">
<div style="font-size:0.78rem;color:#94a3b8;margin-bottom:14px;">PERSONAL DETAILS</div>
<b>Full Name:</b>&nbsp; {profile.full_name}<br><br>
<b>Email:</b>&nbsp; {contact.email or "Not Available"}<br><br>
<b>Phone:</b>&nbsp; {contact.phone or "Not Available"}<br><br>
<b>Professional Links:</b>&nbsp; {links_html}
</div>""", unsafe_allow_html=True)

            st.markdown(f"""
<div class="custom-card">
<div style="font-size:0.78rem;color:#94a3b8;margin-bottom:14px;">EXPERIENCE</div>
<b>Years of Experience:</b>&nbsp; {profile.years_of_experience}<br><br>
<b>Experience Level:</b>&nbsp; {profile.experience_level}<br><br>
<b>Summary:</b>&nbsp; {profile.experience_summary or "—"}
</div>""", unsafe_allow_html=True)

            st.markdown(f"""
<div class="custom-card">
<div style="font-size:0.78rem;color:#94a3b8;margin-bottom:12px;">TECHNICAL SKILLS</div>
{"".join(f'<span class="chip-skill">{s}</span>' for s in profile.technical_skills)
  if profile.technical_skills
  else '<span style="color:#64748b;">No skills extracted.</span>'}
</div>""", unsafe_allow_html=True)

            st.markdown(f"""
<div class="custom-card">
<div style="font-size:0.78rem;color:#94a3b8;margin-bottom:12px;">DOMAIN EXPERTISE</div>
{"".join(f'<span class="chip-domain">{d}</span>' for d in profile.domain_expertise)
  if profile.domain_expertise
  else '<span style="color:#64748b;">No domains extracted.</span>'}
</div>""", unsafe_allow_html=True)

            if profile.key_achievements:
                items = "".join(
                    f'<div class="achievement-item">🏆 {a}</div>'
                    for a in profile.key_achievements
                )
            else:
                items = '<span style="color:#64748b;">No achievements extracted.</span>'
            st.markdown(f"""
<div class="custom-card">
<div style="font-size:0.78rem;color:#94a3b8;margin-bottom:12px;">KEY ACHIEVEMENTS</div>
{items}
</div>""", unsafe_allow_html=True)

    with agent_tabs[1]:
        profile_in_session: CandidateProfile | None = st.session_state.profile

        if not profile_in_session:
            st.warning(
                "⚠️ No resume analyzed yet. "
                "Please go to the **Profile Extractor** tab, upload a resume, "
                "and run the analysis first."
            )
            st.stop()
        st.markdown(f"""
<div class="custom-card" style="border-left: 4px solid #6366f1;">
<div style="font-size:0.78rem;color:#94a3b8;margin-bottom:6px;">LOADED CANDIDATE</div>
<div style="font-size:1rem;font-weight:700;color:#e2e8f0;">
  {profile_in_session.full_name}
</div>
<div style="font-size:0.82rem;color:#64748b;margin-top:4px;">
  {profile_in_session.experience_level} · {profile_in_session.years_of_experience} yrs ·
  ATS {profile_in_session.ats_score}/100
</div>
<div style="font-size:0.78rem;color:#4f46e5;margin-top:8px;">
  ✅ Profile loaded from Profile Extractor — no re-upload needed.
</div>
</div>""", unsafe_allow_html=True)

        st.markdown("#### 📋 Paste the Job Description")

        jd_text: str = st.text_area(
            label="Job Description",
            height=300,
            placeholder=(
                "Paste the full job description here…\n\n"
                "Example:\n"
                "We are looking for a Python Backend Engineer with 2+ years of "
                "experience in FastAPI, PostgreSQL, Docker, and AWS. "
                "The candidate should have strong knowledge of REST API design, "
                "CI/CD pipelines, and microservices architecture…"
            ),
            key="jd_text_input",
            label_visibility="collapsed",
        )

        char_count   = len(jd_text.strip())
        counter_color = "#6ee7b7" if char_count >= 200 else "#fda4af"
        st.markdown(
            f'<div style="text-align:right;font-size:0.75rem;color:{counter_color};">'
            f'{char_count} characters'
            f'{"  ✓ Ready" if char_count >= 200 else "  (paste more for better results)"}'
            f'</div>',
            unsafe_allow_html=True,
        )

        st.markdown("<br>", unsafe_allow_html=True)
        match_btn = st.button("🔍 Run JD Match Analysis", key="run_jd_match")

        if match_btn:
            if not jd_text.strip():
                st.error("Please paste a job description before running the analysis.")
                st.stop()

            try:
                with st.spinner("Running JD match analysis… this may take a moment"):
                    result = JDMatcherAgent().run(profile_in_session, jd_text)
                st.session_state.jd_result  = result
                st.session_state.rec_result = None  # reset downstream
                st.success("JD match analysis completed!")
            except Exception as e:
                logger.error(f"JD Matcher error: {e}")
                st.error(f"JD matching failed: {e}")
                st.stop()

        result: JDMatchResult | None = st.session_state.jd_result

        if result:
            st.markdown("---")
            pct = result.similarity_percentage

            c_ring, c_stats = st.columns([1, 2], gap="large")

            with c_ring:
                ring_color = (
                    "#22c55e" if pct >= 70
                    else "#f59e0b" if pct >= 45
                    else "#ef4444"
                )
                st.markdown(f"""
<div class="custom-card" style="text-align:center;">
<div style="font-size:0.78rem;color:#94a3b8;margin-bottom:14px;">MATCH SCORE</div>
<div style="
  background: conic-gradient({ring_color} {pct:.1f}%, #1e293b 0);
  border-radius:50%; width:130px; height:130px;
  display:flex; align-items:center; justify-content:center; margin:0 auto 14px;">
  <div style="
    background:#0f172a; border-radius:50%;
    width:96px; height:96px;
    display:flex; align-items:center; justify-content:center;
    font-size:1.55rem; font-weight:800; color:#ffffff;">
    {pct:.0f}%
  </div>
</div>
<div style="color:#94a3b8;font-size:0.82rem;">Overall Compatibility</div>
</div>""", unsafe_allow_html=True)

            with c_stats:
                st.markdown(f"""
<div class="custom-card">
<div style="font-size:0.78rem;color:#94a3b8;margin-bottom:14px;">ANALYSIS SUMMARY</div>
<div style="display:grid;grid-template-columns:1fr 1fr;gap:16px;">
  <div>
    <div style="font-size:0.7rem;color:#64748b;margin-bottom:4px;">CANDIDATE</div>
    <div style="font-weight:600;color:#e2e8f0;">{profile_in_session.full_name}</div>
  </div>
  <div>
    <div style="font-size:0.7rem;color:#64748b;margin-bottom:4px;">LEVEL</div>
    <div style="font-weight:600;color:#e2e8f0;">{profile_in_session.experience_level}</div>
  </div>
  <div>
    <div style="font-size:0.7rem;color:#64748b;margin-bottom:4px;">MATCHING SKILLS</div>
    <div style="font-weight:700;font-size:1.4rem;color:#6ee7b7;">{len(result.matching_skills)}</div>
  </div>
  <div>
    <div style="font-size:0.7rem;color:#64748b;margin-bottom:4px;">MISSING SKILLS</div>
    <div style="font-weight:700;font-size:1.4rem;color:#fda4af;">{len(result.missing_skills)}</div>
  </div>
</div>
</div>""", unsafe_allow_html=True)

            if result.matching_skills:
                chips = "".join(f'<span class="chip-match">✓ {s}</span>' for s in result.matching_skills)
                st.markdown(f"""
<div class="custom-card">
<div style="font-size:0.78rem;color:#94a3b8;margin-bottom:12px;">
  ✅ MATCHING SKILLS
  <span style="color:#6ee7b7;font-weight:700;margin-left:6px;">({len(result.matching_skills)})</span>
</div>
<div class="chip-row">{chips}</div>
</div>""", unsafe_allow_html=True)

            if result.missing_skills:
                chips = "".join(f'<span class="chip-miss">✗ {s}</span>' for s in result.missing_skills)
                st.markdown(f"""
<div class="custom-card">
<div style="font-size:0.78rem;color:#94a3b8;margin-bottom:12px;">
  ❌ MISSING SKILLS
  <span style="color:#fda4af;font-weight:700;margin-left:6px;">({len(result.missing_skills)})</span>
</div>
<div class="chip-row">{chips}</div>
</div>""", unsafe_allow_html=True)

            if result.improvement_suggestions:
                items = "".join(f'<div class="suggestion-item">💡 {s}</div>' for s in result.improvement_suggestions)
                st.markdown(f"""
<div class="custom-card">
<div style="font-size:0.78rem;color:#94a3b8;margin-bottom:12px;">🎯 IMPROVEMENT SUGGESTIONS</div>
{items}
</div>""", unsafe_allow_html=True)

            if result.suggested_roles:
                chips = "".join(f'<span class="chip-role">🔖 {r}</span>' for r in result.suggested_roles)
                st.markdown(f"""
<div class="custom-card">
<div style="font-size:0.78rem;color:#94a3b8;margin-bottom:12px;">🔎 SIMILAR ROLES YOU MIGHT FIT</div>
<div class="chip-row">{chips}</div>
</div>""", unsafe_allow_html=True)

    with agent_tabs[2]:

        profile_r:   CandidateProfile | None = st.session_state.profile
        jd_result_r: JDMatchResult    | None = st.session_state.jd_result

        if not profile_r:
            st.warning(
                "⚠️ No resume analyzed yet. "
                "Complete **Step 1** in the Profile Extractor tab first."
            )
            st.stop()

        if not jd_result_r:
            st.warning(
                "⚠️ No JD match found. "
                "Complete **Step 2** in the JD Matcher tab first."
            )
            st.stop()

        st.markdown(f"""
<div class="custom-card" style="border-left: 4px solid #6366f1;">
<div style="font-size:0.78rem;color:#94a3b8;margin-bottom:10px;">PIPELINE INPUTS</div>
<div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:16px;">
  <div>
    <div style="font-size:0.7rem;color:#64748b;margin-bottom:4px;">CANDIDATE</div>
    <div style="font-weight:600;color:#e2e8f0;">{profile_r.full_name}</div>
  </div>
  <div>
    <div style="font-size:0.7rem;color:#64748b;margin-bottom:4px;">ATS SCORE</div>
    <div style="font-weight:700;color:#6366f1;">{profile_r.ats_score}/100</div>
  </div>
  <div>
    <div style="font-size:0.7rem;color:#64748b;margin-bottom:4px;">JD MATCH</div>
    <div style="font-weight:700;color:#6ee7b7;">{jd_result_r.similarity_percentage:.0f}%</div>
  </div>
</div>
</div>""", unsafe_allow_html=True)

        rec_btn = st.button("🏆 Generate Final Recommendation", key="run_recommender")

        if rec_btn:
            try:
                with st.spinner("Generating hiring recommendation… this may take a moment"):
                    rec = RecommenderAgent().run(profile_r, jd_result_r)
                st.session_state.rec_result = rec
                st.success("Recommendation generated!")
            except Exception as e:
                logger.error(f"Recommender error: {e}")
                st.error(f"Recommendation failed: {e}")
                st.stop()

        rec: FinalRecommendation | None = st.session_state.rec_result

        if rec:
            st.markdown("---")

            decision_clean = rec.final_decision.strip().lower().replace(" ", "-")
            badge_class = {
                "strong-hire": "decision-strong-hire",
                "hire":        "decision-hire",
                "maybe":       "decision-maybe",
                "no-hire":     "decision-no-hire",
            }.get(decision_clean, "decision-maybe")

            decision_emoji = {
                "strong-hire": "🟢",
                "hire":        "🔵",
                "maybe":       "🟡",
                "no-hire":     "🔴",
            }.get(decision_clean, "⚪")

            c_dec, c_conf = st.columns([1, 1], gap="large")

            with c_dec:
                st.markdown(f"""
<div class="{badge_class}">
<div style="font-size:0.78rem;color:#94a3b8;margin-bottom:8px;">FINAL DECISION</div>
<div style="font-size:2rem;font-weight:800;color:#ffffff;margin-bottom:4px;">
  {decision_emoji} {rec.final_decision}
</div>
</div>""", unsafe_allow_html=True)

            with c_conf:
                conf     = rec.confidence_score
                conf_col = "#22c55e" if conf >= 70 else "#f59e0b" if conf >= 45 else "#ef4444"
                st.markdown(f"""
<div class="custom-card" style="text-align:center;">
<div style="font-size:0.78rem;color:#94a3b8;margin-bottom:8px;">CONFIDENCE SCORE</div>
<div style="font-size:2.6rem;font-weight:800;color:{conf_col};">
  {conf:.0f}<span style="font-size:1rem;color:#64748b;">%</span>
</div>
</div>""", unsafe_allow_html=True)

            st.markdown(f"""
<div class="summary-card">
<div style="font-size:0.78rem;color:#94a3b8;margin-bottom:8px;">CANDIDATE SUMMARY</div>
<div style="color:#e2e8f0;">{rec.candidate_summary or "No summary generated."}</div>
</div>""", unsafe_allow_html=True)

            col_s, col_r = st.columns(2, gap="large")

            with col_s:
                if rec.strengths:
                    items = "".join(f'<div class="strength-item">✅ {s}</div>' for s in rec.strengths)
                    st.markdown(f"""
<div class="custom-card">
<div style="font-size:0.78rem;color:#94a3b8;margin-bottom:12px;">💪 STRENGTHS</div>
{items}
</div>""", unsafe_allow_html=True)

            with col_r:
                if rec.risks:
                    items = "".join(f'<div class="risk-item">⚠️ {r}</div>' for r in rec.risks)
                    st.markdown(f"""
<div class="custom-card">
<div style="font-size:0.78rem;color:#94a3b8;margin-bottom:12px;">🚩 RISKS / GAPS</div>
{items}
</div>""", unsafe_allow_html=True)

            if rec.interview_focus_areas:
                items = "".join(
                    f'<div class="focus-item">🎯 {f}</div>'
                    for f in rec.interview_focus_areas
                )
                st.markdown(f"""
<div class="custom-card">
<div style="font-size:0.78rem;color:#94a3b8;margin-bottom:12px;">🎤 INTERVIEW FOCUS AREAS</div>
{items}
</div>""", unsafe_allow_html=True)

            if rec.ats_improvements:
                items = "".join(
                    f'<div class="step-item">→ {s}</div>'
                    for s in rec.ats_improvements
                )
                st.markdown(f"""
<div class="custom-card">
<div style="font-size:0.78rem;color:#94a3b8;margin-bottom:12px;">🗺️ ATS IMPROVEMENTS</div>
{items}
</div>""", unsafe_allow_html=True)
                
            if rec.skill_gap_actions:
                items = "".join(
                    f'<div class="step-item">→ {s}</div>'
                    for s in rec.skill_gap_actions
                )
                st.markdown(f"""
<div class="custom-card">
<div style="font-size:0.78rem;color:#94a3b8;margin-bottom:12px;">🗺️ SKILL GAP ACTIONS</div>
{items}
</div>""", unsafe_allow_html=True)