from typing import Literal, Optional
from pydantic import BaseModel, Field


class HiringRequest(BaseModel):
    role: str = Field(..., description="Normalized job title or role, e.g. 'Data Analyst'.")
    location: str = Field(..., description="Target city, region, or country, e.g. 'Bangalore'.")
    country_code: str = Field(
        ...,
        description="Lowercase 2-letter ISO 3166-1 alpha-2 country code, e.g. 'in' for India, 'us' for US.",
    )
    seniority: Optional[str] = Field(
        default=None,
        description="Optional seniority level, e.g. 'junior', 'mid', 'senior', 'lead'.",
    )
    remote: Optional[bool] = Field(
        default=None,
        description="Optional remote preference (True for remote, False for onsite, None if unspecified).",
    )
    currency: Optional[str] = Field(
        default=None,
        description="Optional requested currency code, e.g. 'INR', 'USD'.",
    )


class IntakeResult(BaseModel):
    request: HiringRequest
    is_clear: bool = Field(
        ...,
        description="True if role and location are specific enough to search; False if clarifying questions are needed.",
    )
    questions: list[str] = Field(
        default_factory=list,
        max_length=3,
        description="Up to 3 targeted, specific clarifying questions when is_clear is False; empty when True.",
    )


class SearchPlan(BaseModel):
    title_variants: list[str] = Field(
        ...,
        min_length=1,
        max_length=6,
        description="2 to 4 realistic job title variants to search, starting with the primary role.",
    )
    location: str = Field(..., description="Target city, metro, state, or country for the search.")
    country_code: str = Field(
        ...,
        description="Lowercase 2-letter ISO 3166-1 alpha-2 country code, e.g. 'in', 'us'.",
    )
    date_posted: Literal["all", "today", "3days", "week", "month"] = Field(
        default="month",
        description="Recency filter for JSearch: 'month' by default, or 'all' when broadened.",
    )
    target_postings: int = Field(
        default=50,
        ge=10,
        le=200,
        description="Target number of postings to collect (typically 40-60).",
    )
    max_pages: int = Field(
        default=8,
        ge=1,
        le=20,
        description="Maximum JSearch pages to consume for this search plan.",
    )


class Posting(BaseModel):
    id: str
    title: str
    employer: Optional[str] = None
    city: Optional[str] = None
    state: Optional[str] = None
    country: Optional[str] = None
    posted_at: Optional[str] = None
    salary_min: Optional[float] = None
    salary_max: Optional[float] = None
    salary_period: Optional[str] = None
    salary_currency: Optional[str] = None
    salary_source: Optional[Literal["structured", "text"]] = None
    is_remote: Optional[bool] = None
    description: str = ""
    qualifications: list[str] = Field(default_factory=list)
    publisher: Optional[str] = None
    apply_url: Optional[str] = None


class PostingSkills(BaseModel):
    posting_id: str
    skills: list[str] = Field(default_factory=list)


class SkillBatchResult(BaseModel):
    items: list[PostingSkills] = Field(default_factory=list)


class Insight(BaseModel):
    text: str
    dimension: Literal["demand", "pay", "skills"]
    confidence: Literal["High", "Medium", "Low"]
    posting_count: int
    sample_posting_ids: list[str] = Field(default_factory=list)


class SalaryBand(BaseModel):
    currency: str
    period: str
    low: float
    high: float


class Recommendations(BaseModel):
    job_title: str
    salary_band: Optional[SalaryBand] = None
    top_skills: list[str] = Field(default_factory=list)


class HiringOutlook(BaseModel):
    label: Literal["Favourable", "Competitive", "Hard to fill"]
    reason: str


class OutlookScoreBreakdown(BaseModel):
    volume_per_page: int = 0
    employer_spread: int = 0
    recency_urgency: int = 0
    seniority_asks: int = 0
    pay_premium: int = 0
    thin_supply_after_broaden: int = 0
    total: int = 0


class RunNotes(BaseModel):
    location: str = ""
    questions_asked: list[str] = Field(default_factory=list)
    answers: list[str] = Field(default_factory=list)
    postings_analysed: int
    fetch_attempts: int
    page_budget: int = 8
    pages_used: int = 0
    outlook_score: Optional[OutlookScoreBreakdown] = None
    queries_run: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    preferences_used: list[str] = Field(default_factory=list)
    data_source: str = "JSearch /search-v2"


class MarketBrief(BaseModel):
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
