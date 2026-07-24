import io
import json
import os
import re

import numpy as np
import pandas as pd
import streamlit as st
import pdfplumber
import docx
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer

load_dotenv()

st.set_page_config(
    page_title="Smart Resume & Candidate Ranking Tool",
    page_icon="🧑‍💼",
    layout="wide",
)

CUSTOM_CSS = """
<style>
    .stApp {
        background: linear-gradient(180deg, #f7f8fc 0%, #eef1fa 100%);
    }
    .hero {
        background: linear-gradient(120deg, #4f46e5 0%, #7c3aed 60%, #a855f7 100%);
        padding: 2.2rem 2.5rem;
        border-radius: 18px;
        color: white;
        margin-bottom: 1.8rem;
        box-shadow: 0 10px 30px rgba(79, 70, 229, 0.25);
    }
    .hero h1 {
        margin: 0;
        font-size: 2.1rem;
        font-weight: 800;
    }
    .hero p {
        margin-top: 0.5rem;
        font-size: 1.02rem;
        opacity: 0.92;
    }
    .section-card {
        background: white;
        border-radius: 16px;
        padding: 1.5rem 1.6rem;
        box-shadow: 0 4px 18px rgba(30, 30, 60, 0.06);
        border: 1px solid #eceefc;
        height: 100%;
    }
    .section-title {
        font-weight: 700;
        font-size: 1.05rem;
        margin-bottom: 0.6rem;
        color: #312e81;
    }
    div.stButton > button {
        background: linear-gradient(120deg, #4f46e5, #7c3aed);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.7rem 1rem;
        font-weight: 700;
        font-size: 1rem;
        box-shadow: 0 6px 16px rgba(124, 58, 237, 0.3);
    }
    div.stButton > button:hover {
        opacity: 0.92;
        color: white;
    }
    .score-pill {
        display: inline-block;
        padding: 0.25rem 0.8rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.95rem;
        color: white;
    }
    .pill-green { background: #16a34a; }
    .pill-amber { background: #d97706; }
    .pill-red { background: #dc2626; }

    .candidate-header {
        font-size: 1.05rem;
        font-weight: 700;
        color: #1e1b4b;
    }
    [data-testid="stExpander"] {
        border-radius: 14px;
        border: 1px solid #eceefc;
        background: white;
        box-shadow: 0 2px 10px rgba(30, 30, 60, 0.04);
    }
    .footer-note {
        text-align: center;
        color: #6b7280;
        font-size: 0.85rem;
        margin-top: 2rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

st.markdown(
    """
    <div class="hero">
        <h1>🧑‍💼 Smart Resume and Candidate Ranking Tool</h1>
        <p>Upload a job description and a batch of resumes. Candidates are extracted,
        semantically matched, and ranked with AI-generated reasoning — powered by a
        free Groq LLM and local embeddings.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

def get_groq_api_key() -> str:
    key = os.getenv("GROQ_API_KEY")
    if not key:
        try:
            key = st.secrets["GROQ_API_KEY"]
        except Exception:
            key = None
    return key


GROQ_API_KEY = get_groq_api_key()
CHAT_MODEL = "llama-3.3-70b-versatile"


@st.cache_resource(show_spinner=False)
def get_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

with st.sidebar:
    st.header("⚙️ Settings")
    st.caption("Model: **Groq Llama 3.3 70B** (free) · Embeddings: **local, on-device**")

    st.subheader("Ranking weights")
    llm_weight = st.slider(
        "LLM fit score weight",
        min_value=0.0,
        max_value=1.0,
        value=0.6,
        step=0.05,
        help="Remaining weight is given to embedding-based semantic similarity.",
    )
    embed_weight = round(1 - llm_weight, 2)
    st.caption(f"Semantic similarity weight: **{embed_weight}**")

    st.divider()
    if GROQ_API_KEY:
        st.success("API connected ✅")
    else:
        st.error("No API key configured. Add GROQ_API_KEY to your .env file.")
    st.caption("No resume data leaves this session beyond the LLM calls needed to score it.")

def extract_text_from_pdf(file_bytes: bytes) -> str:
    text_parts = []
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)
    return "\n".join(text_parts)


def extract_text_from_docx(file_bytes: bytes) -> str:
    document = docx.Document(io.BytesIO(file_bytes))
    return "\n".join(p.text for p in document.paragraphs if p.text.strip())


def get_resume_text(uploaded_file) -> str:
    name = uploaded_file.name.lower()
    file_bytes = uploaded_file.read()
    if name.endswith(".pdf"):
        return extract_text_from_pdf(file_bytes)
    elif name.endswith(".docx"):
        return extract_text_from_docx(file_bytes)
    else:
        raise ValueError(f"Unsupported file type: {uploaded_file.name}")


EXTRACTION_PROMPT = """You are an expert HR data extraction assistant.
Extract structured information from the resume text below.

Return ONLY valid JSON with exactly this shape (no markdown, no commentary):
{{
  "name": "string or null",
  "email": "string or null",
  "phone": "string or null",
  "total_experience_years": "number (estimate if not explicit) or null",
  "skills": ["list", "of", "key", "skills"],
  "education": ["list of degrees / institutions"],
  "job_titles": ["list of past job titles held"],
  "summary": "2-3 sentence professional summary of this candidate"
}}

Resume text:
\"\"\"
{resume_text}
\"\"\"
"""

SCORING_PROMPT = """You are an expert technical recruiter evaluating a candidate
against a job description.

Job Description:
\"\"\"
{jd_text}
\"\"\"

Candidate Resume:
\"\"\"
{resume_text}
\"\"\"

Evaluate how well this candidate fits the job description.
Return ONLY valid JSON with exactly this shape (no markdown, no commentary):
{{
  "fit_score": "integer from 0 to 100",
  "strengths": ["list of 2-4 short bullet points"],
  "gaps": ["list of 2-4 short bullet points on missing/weak areas"],
  "recommendation": "one sentence hire recommendation"
}}
"""


def clean_json_response(raw_text: str) -> dict:
    """Strip markdown code fences if present and parse JSON safely."""
    cleaned = re.sub(r"^```(json)?|```$", "", raw_text.strip(), flags=re.MULTILINE).strip()
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
        cleaned = match.group(0)
    return json.loads(cleaned)


def extract_candidate_info(client: Groq, resume_text: str) -> dict:
    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": "You extract structured data from resumes and reply only with JSON."},
            {"role": "user", "content": EXTRACTION_PROMPT.format(resume_text=resume_text[:10000])},
        ],
        temperature=0,
    )
    return clean_json_response(response.choices[0].message.content)


def score_candidate(client: Groq, jd_text: str, resume_text: str) -> dict:
    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": "You are a fair, detail-oriented technical recruiter. Reply only with JSON."},
            {"role": "user", "content": SCORING_PROMPT.format(jd_text=jd_text[:5000], resume_text=resume_text[:10000])},
        ],
        temperature=0,
    )
    return clean_json_response(response.choices[0].message.content)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def score_pill(score: float) -> str:
    if score >= 75:
        cls = "pill-green"
    elif score >= 50:
        cls = "pill-amber"
    else:
        cls = "pill-red"
    return f'<span class="score-pill {cls}">{score:.1f}</span>'


col1, col2 = st.columns([1, 1])

with col1:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">1. Job Description</div>', unsafe_allow_html=True)
    jd_text = st.text_area(
        "Paste the job description here",
        height=260,
        label_visibility="collapsed",
        placeholder="e.g. We are looking for a Python developer with 3+ years "
        "of experience in machine learning, REST APIs, and cloud deployment...",
    )
    st.markdown("</div>", unsafe_allow_html=True)

with col2:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">2. Candidate Resumes</div>', unsafe_allow_html=True)
    uploaded_files = st.file_uploader(
        "Upload one or more resumes (PDF or DOCX)",
        type=["pdf", "docx"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )
    if uploaded_files:
        st.caption(f"📎 {len(uploaded_files)} resume(s) uploaded.")
    st.markdown("</div>", unsafe_allow_html=True)

st.write("")
run_button = st.button("🚀 Rank Candidates", type="primary", use_container_width=True)


if run_button:
    if not GROQ_API_KEY:
        st.error("No Groq API key found. Add GROQ_API_KEY to a .env file next to app.py and restart the app.")
        st.stop()
    if not jd_text.strip():
        st.error("Please paste a job description.")
        st.stop()
    if not uploaded_files:
        st.error("Please upload at least one resume.")
        st.stop()

    client = Groq(api_key=GROQ_API_KEY)
    embed_model = get_embedding_model()

    with st.spinner("Embedding job description..."):
        try:
            jd_embedding = embed_model.encode(jd_text)
        except Exception as e:
            st.error(f"Failed to compute embedding: {e}")
            st.stop()

    results = []
    progress = st.progress(0.0, text="Processing resumes...")

    for i, file in enumerate(uploaded_files):
        try:
            resume_text = get_resume_text(file)
            if not resume_text.strip():
                st.warning(f"Could not extract any text from {file.name}. Skipping.")
                continue

            info = extract_candidate_info(client, resume_text)
            evaluation = score_candidate(client, jd_text, resume_text)
            resume_embedding = embed_model.encode(resume_text)
            similarity = cosine_similarity(jd_embedding, resume_embedding)

            llm_score = float(evaluation.get("fit_score", 0))
            semantic_score = similarity * 100
            final_score = round(llm_weight * llm_score + embed_weight * semantic_score, 1)

            results.append(
                {
                    "file_name": file.name,
                    "name": info.get("name") or file.name,
                    "email": info.get("email"),
                    "phone": info.get("phone"),
                    "experience_years": info.get("total_experience_years"),
                    "skills": ", ".join(info.get("skills", []) or []),
                    "education": ", ".join(info.get("education", []) or []),
                    "summary": info.get("summary"),
                    "llm_fit_score": llm_score,
                    "semantic_score": round(semantic_score, 1),
                    "final_score": final_score,
                    "strengths": evaluation.get("strengths", []),
                    "gaps": evaluation.get("gaps", []),
                    "recommendation": evaluation.get("recommendation"),
                }
            )
        except Exception as e:
            st.warning(f"Error processing {file.name}: {e}")
        progress.progress((i + 1) / len(uploaded_files), text=f"Processed {file.name}")

    progress.empty()

    if not results:
        st.error("No candidates could be processed successfully.")
        st.stop()

    results_df = pd.DataFrame(results).sort_values("final_score", ascending=False).reset_index(drop=True)
    results_df.index = results_df.index + 1

    st.divider()
    st.subheader("🏆 Ranked Candidates")

    for rank, row in results_df.iterrows():
        medal = {1: "🥇", 2: "🥈", 3: "🥉"}.get(rank, f"#{rank}")
        header_html = (
            f'<div class="candidate-header">{medal}&nbsp;&nbsp;{row["name"]}'
            f'&nbsp;&nbsp;{score_pill(row["final_score"])}</div>'
        )
        with st.expander("", expanded=(rank <= 3)):
            st.markdown(header_html, unsafe_allow_html=True)
            c1, c2, c3 = st.columns(3)
            c1.metric("Final Score", f'{row["final_score"]:.1f}')
            c2.metric("LLM Fit Score", f'{row["llm_fit_score"]:.0f}')
            c3.metric("Semantic Score", f'{row["semantic_score"]:.1f}')

            st.markdown(f"**📧 Email:** {row['email'] or 'N/A'}  |  **📱 Phone:** {row['phone'] or 'N/A'}")
            st.markdown(f"**⏳ Experience:** {row['experience_years'] or 'N/A'} years")
            st.markdown(f"**🛠️ Skills:** {row['skills'] or 'N/A'}")
            st.markdown(f"**🎓 Education:** {row['education'] or 'N/A'}")
            st.markdown(f"**📝 Summary:** {row['summary'] or 'N/A'}")

            gcol, scol = st.columns(2)
            with gcol:
                st.markdown("**✅ Strengths**")
                for s in row["strengths"] or []:
                    st.markdown(f"- {s}")
            with scol:
                st.markdown("**⚠️ Gaps**")
                for g in row["gaps"] or []:
                    st.markdown(f"- {g}")

            st.info(f"**Recommendation:** {row['recommendation'] or 'N/A'}")

    st.divider()
    st.download_button(
        "⬇️ Download full results as CSV",
        data=results_df.drop(columns=["strengths", "gaps"]).to_csv(index=False),
        file_name="candidate_ranking_results.csv",
        mime="text/csv",
        use_container_width=True,
    )

else:
    st.info("Paste a job description, upload resumes, and click **Rank Candidates** to get started.")

st.markdown(
    '<div class="footer-note">Smart Resume &amp; Candidate Ranking Tool · '
    "Groq LLM + local embeddings, no data stored</div>",
    unsafe_allow_html=True,
)