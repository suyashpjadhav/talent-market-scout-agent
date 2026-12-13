from typing import Optional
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
