"""MarketBrief -> readable Markdown (the JSON is the model itself)."""

from __future__ import annotations

from talent_scout.schemas.brief import MarketBrief

BADGE = {"High": "🟢 High", "Medium": "🟡 Medium", "Low": "⚪ Low"}
OUTLOOK = {"Favourable": "🟢 Favourable", "Competitive": "🟠 Competitive", "Hard to fill": "🔴 Hard to fill"}


def render_markdown(b: MarketBrief) -> str:
    r = b.recommendations
    lines = [
        f"# Talent Market Brief: {b.role}, {b.location}",
        "",
        *(["> **Deterministic fallback brief:** the LLM wording failed validation, so all text below "
           "comes from fixed templates over the verified numbers.", ""]
          if b.run_notes.wording == "deterministic_fallback" else []),
        b.summary,
        "",
        f"**Hiring outlook: {OUTLOOK[b.outlook.rating]}** ({b.outlook.confidence} confidence"
        f"{', provisional' if b.outlook.provisional else ''}). {b.outlook.reason}"
        + (f"  \n_{b.outlook.caveat}_" if b.outlook.caveat else ""),
        "",
        "## Insights",
        "",
        "| Finding | Postings | Confidence |",
        "|---|---:|---|",
    ]
    for i in b.insights:
        lines.append(f"| {i.statement} | {i.n_postings} | {BADGE[i.confidence]} ({i.confidence_reason}) |")

    lines += ["", "## Recommendations", ""]
    if r.job_title is None:
        lines.append(f"- {r.note}")
    else:
        lines.append(f"- **Job title:** {r.job_title}")
        if r.salary_band:
            sb = r.salary_band
            lines.append(f"- **Salary band:** {sb.low:,.0f} to {sb.high:,.0f} {sb.currency} per year ({sb.basis}; "
                         f"{sb.confidence} confidence)" + (f". ⚠️ {sb.caveat}" if sb.caveat else ""))
        else:
            lines.append(f"- **Salary band:** not recommended. {r.salary_band_note}")
        lines.append(f"- **Lead the job description with:** {', '.join(r.top_skills) or 'no skills stated often enough'}")

    lines += ["", "## Outlook signals", ""] + [f"- {s}" for s in b.outlook.signals]

    n = b.run_notes
    lines += ["", "## Run notes", ""]
    if n.questions_and_answers:
        lines.append("**Clarifying questions**")
        lines += [f"- Q: {qa['question']}  \n  A: {qa['answer']}"
                  + (f" _({qa['status']}: {qa['issue']})_" if qa.get("status", "ok") != "ok" else "")
                  for qa in n.questions_and_answers]
        lines.append("")
    lines += [
        f"- Postings: {n.postings_fetched_unique} unique fetched, {n.postings_title_match} title-matched, "
        f"{n.postings_analysed} analysed in {n.batches} batch(es), {n.postings_relevant} relevant",
        f"- Search broadened {n.broaden_retries} time(s); {n.failed_batches} analysis batch(es) failed",
        *([f"- Funnel: {n.search_funnel.get('raw_fetched', 0)} fetched, "
           f"{n.search_funnel.get('duplicates_removed', 0)} duplicates, "
           f"{n.search_funnel.get('title_mismatch', 0)} off-role, "
           f"{n.search_funnel.get('seniority_mismatch', 0)} wrong seniority, "
           f"{n.llm_irrelevant} judged irrelevant by the LLM"] if n.search_funnel else []),
        f"- Searches run: {len(n.search_queries)}",
    ]
    lines += [f"  - `{q}`" for q in n.search_queries]
    for title, items in (("Assumptions", n.assumptions), ("Warnings", n.warnings), ("Limitations", n.limitations), ("Errors", n.errors)):
        if items:
            lines += ["", f"**{title}**"] + [f"- {x}" for x in items]
    lines += ["", f"_Model: {n.model} · generated {n.generated_at}_", ""]
    return "\n".join(lines)
