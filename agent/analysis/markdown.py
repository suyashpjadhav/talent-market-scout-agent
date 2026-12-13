from typing import Any

from agent.schemas import MarketBrief


def _format_money(amount: float, currency: str) -> str:
    return f"{currency} {amount:,.0f}"


def render_brief_markdown(brief: MarketBrief | dict[str, Any]) -> str:
    """Render a MarketBrief JSON/model into a clean, plain Markdown report."""
    b = brief if isinstance(brief, MarketBrief) else MarketBrief.model_validate(brief)

    loc = (b.run_notes.location or "").strip()
    title = (
        f"# Talent Market Brief: {b.recommendations.job_title}, {loc}"
        if loc
        else f"# Talent Market Brief: {b.recommendations.job_title}"
    )

    lines: list[str] = [
        title,
        "",
        "## Summary",
        b.summary.strip(),
        "",
        "## Hiring Outlook",
        f"**{b.hiring_outlook.label}** — {b.hiring_outlook.reason.strip()}",
        "",
        "## Key Insights",
    ]

    for ins in b.insights:
        lines.append(
            f"- **{ins.dimension.capitalize()}** "
            f"(Confidence: {ins.confidence}, Postings: {ins.posting_count}): {ins.text.strip()}"
        )

    lines.extend(["", "## Recommendations", f"- **Job Title:** {b.recommendations.job_title}"])
    if b.recommendations.salary_band is not None:
        sb = b.recommendations.salary_band
        period_label = {"YEAR": "per year", "MONTH": "per month", "HOUR": "per hour"}.get(
            sb.period.upper(), f"per {sb.period.lower()}"
        )
        lines.append(
            f"- **Suggested band (middle 50% of disclosed pay):** "
            f"{sb.currency} {sb.low:,.0f} – {sb.high:,.0f} {period_label}"
        )
    else:
        lines.append("- **Suggested band (middle 50% of disclosed pay):** Not available (no pay data disclosed)")

    skills_str = ", ".join(b.recommendations.top_skills) if b.recommendations.top_skills else "None extracted"
    lines.append(f"- **Top Skills:** {skills_str}")

    rn = b.run_notes
    lines.extend(
        [
            "",
            "## Run Notes",
            f"- **Postings Analysed:** {rn.postings_analysed}",
            f"- **Page Budget:** {rn.page_budget} (Live pages used: {rn.pages_used})",
            f"- **Fetch Attempts:** {rn.fetch_attempts}",
            f"- **Data Source:** {rn.data_source}",
        ]
    )
    if rn.outlook_score is not None:
        bd = rn.outlook_score.model_dump()
        parts = ", ".join(f"{k}={v}" for k, v in bd.items())
        lines.append(f"- **Outlook Score Breakdown:** {parts}")

    if rn.questions_asked:
        lines.append("- **Clarifying Q&A:**")
        for q, a in zip(rn.questions_asked, rn.answers):
            lines.append(f"  - Q: {q} | A: {a or '(blank)'}")

    if rn.queries_run:
        lines.append("- **Queries Run:**")
        for q_note in rn.queries_run:
            lines.append(f"  - {q_note}")

    if rn.assumptions:
        lines.append("- **Assumptions:**")
        for item in rn.assumptions:
            lines.append(f"  - {item}")

    if rn.preferences_used:
        lines.append("- **Preferences Used:**")
        for pref in rn.preferences_used:
            lines.append(f"  - {pref}")

    return "\n".join(lines) + "\n"
