import re
from collections import defaultdict
from typing import Any

from agent.analysis.numbers import confidence_for_count

SKILL_ALIASES: dict[str, str] = {
    "postgres": "postgresql",
    "postgre sql": "postgresql",
    "postgresql": "postgresql",
    "js": "javascript",
    "javascript": "javascript",
    "ts": "typescript",
    "typescript": "typescript",
    "py": "python",
    "python": "python",
    "ms excel": "excel",
    "microsoft excel": "excel",
    "excel": "excel",
    "powerbi": "power bi",
    "power bi": "power bi",
    "ms power bi": "power bi",
    "microsoft power bi": "power bi",
    "ml": "machine learning",
    "machine learning": "machine learning",
    "genai": "generative ai",
    "gen ai": "generative ai",
    "generative ai": "generative ai",
    "llm": "llms",
    "llms": "llms",
    "large language models": "llms",
    "gcp": "gcp",
    "google cloud": "gcp",
    "google cloud platform": "gcp",
    "aws": "aws",
    "amazon web services": "aws",
    "azure": "azure",
    "microsoft azure": "azure",
    "k8s": "kubernetes",
    "kubernetes": "kubernetes",
    "sklearn": "scikit-learn",
    "scikit learn": "scikit-learn",
    "ab testing": "a/b testing",
    "a b testing": "a/b testing",
    "data visualisation": "data visualization",
    "data modelling": "data modeling",
    "cicd": "ci/cd",
    "ci cd": "ci/cd",
    "restful api": "rest apis",
    "restful apis": "rest apis",
    "rest api": "rest apis",
}

DISPLAY_NAMES: dict[str, str] = {
    "sql": "SQL",
    "power bi": "Power BI",
    "python": "Python",
    "excel": "Excel",
    "tableau": "Tableau",
    "aws": "AWS",
    "gcp": "GCP",
    "azure": "Azure",
    "azure devops": "Azure DevOps",
    "a/b testing": "A/B Testing",
    "postgresql": "PostgreSQL",
    "mysql": "MySQL",
    "etl": "ETL",
    "elt": "ELT",
    "llms": "LLMs",
    "generative ai": "Generative AI",
    "machine learning": "Machine Learning",
    "nlp": "NLP",
    "pandas": "pandas",
    "numpy": "NumPy",
    "scikit-learn": "scikit-learn",
    "docker": "Docker",
    "kubernetes": "Kubernetes",
    "sap": "SAP",
    "erp": "ERP",
    "javascript": "JavaScript",
    "typescript": "TypeScript",
    "r": "R",
    "git": "Git",
    "go": "Go",
    "c#": "C#",
    "c++": "C++",
    "f#": "F#",
    "api": "APIs",
    "apis": "APIs",
    "bi": "BI",
    "ai": "AI",
    "looker": "Looker",
    "snowflake": "Snowflake",
    "databricks": "Databricks",
    "spark": "Spark",
    "hadoop": "Hadoop",
    "sas": "SAS",
    "spss": "SPSS",
    "ssrs": "SSRS",
    "ssis": "SSIS",
    "dax": "DAX",
    "vba": "VBA",
    "jira": "Jira",
    "cac": "CAC",
    "kpi": "KPI",
    "kpis": "KPIs",
    "roi": "ROI",
    "crm": "CRM",
    "saas": "SaaS",
    "b2b": "B2B",
    "b2c": "B2C",
    "mis": "MIS",
    "ui": "UI",
    "ux": "UX",
    "qa": "QA",
    "ci/cd": "CI/CD",
    "html": "HTML",
    "http": "HTTP",
    "json": "JSON",
    "rest": "REST",
    "rest apis": "REST APIs",
    "graphql": "GraphQL",
    "nosql": "NoSQL",
    "grpc": "gRPC",
    "oauth": "OAuth",
    "jwt": "JWT",
    "css": "CSS",
    "xml": "XML",
    "yaml": "YAML",
    "olap": "OLAP",
    "oltp": "OLTP",
}


def display_skill_name(canon: str) -> str:
    """Return proper display casing for a canonical skill name."""
    key = (canon or "").strip().lower()
    if not key:
        return ""
    if key in DISPLAY_NAMES:
        return DISPLAY_NAMES[key]
    if key.isalpha() and (2 <= len(key) <= 3 or (len(key) == 4 and not any(v in key for v in "aeiou"))):
        return key.upper()
    return key.title()

_PUNCT_EDGE_RE = re.compile(r"^[\s.,;:!?()\[\]{}\"']+|[\s.,;:!?()\[\]{}\"']+$")
_MULTI_SPACE_RE = re.compile(r"\s+")


def canonicalize_skill(raw: str) -> str:
    """Normalize a raw skill name (lowercase, strip edge punctuation, apply alias map)."""
    cleaned = _PUNCT_EDGE_RE.sub("", (raw or "").strip().lower())
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned)
    if not cleaned:
        return ""
    return SKILL_ALIASES.get(cleaned, cleaned)


def merge_skills(
    extracted_items: list[dict[str, Any]],
    total_postings: int,
    *,
    top_n: int = 10,
) -> dict[str, Any]:
    """Count each canonical skill at most once per posting and keep up to 3 sample posting IDs."""
    per_posting: dict[str, set[str]] = defaultdict(set)
    for item in extracted_items:
        pid = str(item.get("posting_id") or "").strip()
        if not pid:
            continue
        for raw_skill in item.get("skills") or []:
            canon = canonicalize_skill(str(raw_skill))
            if canon:
                per_posting[pid].add(canon)

    skill_postings: dict[str, list[str]] = defaultdict(list)
    for pid, skills_set in per_posting.items():
        for skill in sorted(skills_set):
            skill_postings[skill].append(pid)

    ranked = sorted(
        skill_postings.items(),
        key=lambda kv: (-len(kv[1]), kv[0]),
    )

    skills_summary = [
        {
            "skill": skill,
            "display_name": display_skill_name(skill),
            "count": len(pids),
            "share": round(len(pids) / total_postings, 4) if total_postings > 0 else 0.0,
            "sample_posting_ids": pids[:3],
        }
        for skill, pids in ranked[:top_n]
    ]

    return {
        "postings_with_skills": len(per_posting),
        "confidence": confidence_for_count(len(per_posting)),
        "top_skills": skills_summary,
    }
