# Multi-Agent Resume Analyser

This project is a multi-agent resume analyser that uses Local Large Language Models (LLMs) and Vector Databases to transform raw resumes into structured hiring insights. By orchestrating multiple specialized AI agents, the system performs deep resume parsing, skill-gap analysis, and final hiring recommendations.

---

## 🚀 What This Project Is About
The system automates the manual effort of screening candidates. It takes a PDF resume and a Job Description (JD) as input and provides:
- **Structured Profiles:** Extracts technical skills, experience levels, and achievements.
- **ATS Scoring:** Evaluates resume quality based on formatting and keyword density.
- **Skill Gap Analysis:** Directly compares candidate data against JD requirements.
- **Smart Recommendations:** Suggests alternative career paths and provides a "Hire/Maybe/No-Hire" decision with professional reasoning.

---

## 🤖 The Agents & Their Roles

The system uses a **pipelined multi-agent architecture** where the output of one agent serves as the context for the next.

### 1. Agent 1: Profile Extractor
- **Responsibility:** Acts as a precise ATS parser.
- **Function:** Reads the raw text (via `PyPDF2`), identifies contact info, deduplicates technical skills, and calculates total years of experience.
- **Key Output:** A structured `CandidateProfile` and an initial ATS quality score.

### 2. Agent 2: JD Matcher
- **Responsibility:** Technical gap analyst.
- **Function:** Compares the extracted profile against the specific JD. It identifies exactly which "Must-have" skills are missing.
- **Vector Search:** Queries **ChromaDB** to find 2-3 other roles the candidate is a semantic match for (e.g., suggesting a "DevOps" role to a "Backend Engineer" with strong infra skills).

### 3. Agent 3: Final Recommendation Agent
- **Responsibility:** Senior Hiring Manager persona.
- **Function:** Synthesizes the profile and the match results. It applies strict logic rules (e.g., JD match > 70% = Strong Hire) to generate a summary for human recruiters.
- **Key Output:** Final decision, confidence score, and specific areas to focus on during an interview.

---

## 🛠️ Tech Stack
- **LLM Engine:** [Ollama](https://ollama.com/) (running `Qwen 2.5 7B`)
- **Orchestration:** [LangChain](https://www.langchain.com/) (for prompt templates and message handling)
- **Database:** [ChromaDB](https://www.trychroma.com/) (Vector store for semantic role matching)
- **Data Validation:** [Pydantic](https://docs.pydantic.dev/) (Ensures strict JSON contracts between agents)
- **UI Framework:** [Streamlit](https://streamlit.io/) (For the web interface)
- **PDF Processing:** [PyPDF2](https://pypdf2.readthedocs.io/) & [Regex](https://docs.python.org/3/library/re.html) (For text extraction and cleaning)