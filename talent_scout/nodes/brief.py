"""Step 5: build the market brief.

1. Code turns MarketStats into candidate insights (numbers, n, confidence, evidence ids)
   with plain template sentences.
2. ONE LLM call rewrites the sentences and the summary for a client (BriefNarrative).
3. A number guard checks every number the LLM wrote against that insight's facts.
   Any sentence with an unknown number is replaced by the template sentence.
4. Code adds recommendations, the outlook and run notes, then renders Markdown.

If the LLM call fails entirely, the template sentences are used: the brief is
plainer but still correct.
"""

from __future__ import annotations

import re
from collections import Counter
from datetime import datetime, timezone
from typing import Any

from talent_scout.analytics.confidence import coverage_caveats, pay_caveats, score_confidence
from talent_scout.analytics.outlook import LIMITATION, hiring_outlook
from talent_scout.config import get_settings
from talent_scout.llm import ask_structured
from talent_scout.nodes.analyse import relevant_postings
from talent_scout.prompts import NARRATIVE_SYSTEM
from talent_scout.render import render_markdown
from talent_scout.schemas.brief import (
    BriefNarrative,
    EvidenceRef,
    Insight,
    MarketBrief,
    MarketStats,
    Recommendations,
    RunNotes,
    SalaryBand,
    count_sentences,
)
from talent_scout.state import AgentState, Posting

MIN_PAY_FOR_BAND = 3  # fewer disclosed salaries than this: no band, just a note
# Fixed PHRASES whose numbers are labels, not data. They are removed before the
# check. (Allowing the bare numbers instead would let "25% ask for SQL" through.)
LABEL_PHRASES = re.compile(
    r"\bP(?:25|50|75)\b|\b(?:25th|50th|75th) percentile\b|\bmiddle 50\s?%|\binterquartile\b"
    r"|\b(?:last|past) 7 days\b|\btop (?:3|5|10|three|five|ten)\b",
    re.IGNORECASE,
)
# Quantities written as words can't be checked against facts, so they are rejected.
NUMBER_WORDS = re.compile(
    r"\b(?:two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|twenty|thirty|forty|fifty|sixty"
    r"|seventy|eighty|ninety|hundreds?|thousands?|millions?|billions?|lakhs?|crores?|dozens?)\b",
    re.IGNORECASE,
)


def _money(v: float) -> str:
    return f"{v:,.0f}"


def _pct(share: float) -> int:
    return round(share * 100)


# ---------- 1. candidate insights (all numbers from code) ----------

def build_insights(stats: MarketStats, relevant: list[Posting]) -> list[Insight]:
    d, pay = stats.demand, stats.salary
    coverage = coverage_caveats(stats.location_widened, stats.failed_batches)
    sample_ids = [p.id for p in relevant[:5]]
    insights: list[Insight] = []

    def add(id_, dim, statement, n, caveats, evidence, facts, labels=()):
        if n <= 0:
            return  # an insight must rest on at least one posting
        level, reason = score_confidence(n, caveats)
        insights.append(Insight(
            id=id_, dimension=dim, statement=statement, n_postings=n, confidence=level,
            confidence_reason=reason, evidence_posting_ids=evidence, facts=facts, labels=list(labels),
        ))

    n = d.n_relevant
    volume = f"{n} relevant postings from {d.distinct_employers} employers were found in the search window"
    facts: dict[str, Any] = {"relevant_postings": n, "distinct_employers": d.distinct_employers}
    if d.total_available:
        volume += f", out of about {d.total_available:,} listings returned for the main search"
        facts["total_available"] = d.total_available
    add("demand_volume", "demand", volume + ".", n, coverage, sample_ids, facts)

    dated = d.posted_last_7_days + d.posted_8_to_30_days + d.posted_over_30_days
    if dated:
        fresh = _pct(d.posted_last_7_days / dated)
        add("demand_recency", "demand",
            f"{fresh}% of postings were published in the last 7 days (median age {d.median_age_days} days).",
            dated, coverage, sample_ids,
            {"share_last_7_days_pct": fresh, "posted_last_7_days": d.posted_last_7_days,
             "median_age_days": d.median_age_days or 0})

    if d.top_employers:
        top = d.top_employers[:3]
        names = ", ".join(f"{e.name} ({e.n_postings})" for e in top)
        top5 = _pct(d.top5_employer_share)
        add("demand_employers", "demand",
            f"Top hiring employers are {names}; the top five account for {top5}% of postings.",
            n, coverage,
            top[0].posting_ids[:5],
            {"top5_share_pct": top5, **{f"employer_{i + 1}_postings": e.n_postings for i, e in enumerate(top)}},
            labels=[e.name for e in top])

    if pay.median is not None:
        add("pay_range", "compensation",
            f"Advertised annual pay has a median of {_money(pay.median)} {pay.currency}, with the middle 50% "
            f"between {_money(pay.p25)} and {_money(pay.p75)} {pay.currency} ({pay.n_disclosed} postings).",
            pay.n_disclosed, pay_caveats(pay.p25, pay.median, pay.p75, pay.disclosure_rate) + coverage,
            pay.evidence_ids[:5],
            {"median": pay.median, "p25": pay.p25, "p75": pay.p75, "postings_with_pay": pay.n_disclosed})

    disclosed = _pct(pay.disclosure_rate)
    # This finding is about ALL relevant postings (the denominator). Cite postings that state pay when
    # there are any; when none do, cite sample relevant postings, which show the absence of stated pay.
    add("pay_disclosure", "compensation",
        f"{disclosed}% of relevant postings ({pay.n_disclosed} of {pay.n_relevant}) state pay; "
        f"{pay.n_predicted_excluded} site-estimated salaries were excluded.",
        n, coverage, pay.evidence_ids[:5] or sample_ids,
        {"disclosure_pct": disclosed, "postings_with_pay": pay.n_disclosed,
         "relevant_postings": pay.n_relevant, "predicted_excluded": pay.n_predicted_excluded})

    if stats.skills:
        top = stats.skills[:3]
        listed = ", ".join(f"{s.skill} ({_pct(s.share)}%)" for s in top)
        add("skills_top", "skills",
            f"The most requested skills are {listed} of relevant postings.",
            stats.n_with_facts or n, coverage, top[0].evidence_ids[:5],
            {f"skill_{i + 1}_pct": _pct(s.share) for i, s in enumerate(top)}
            | {f"skill_{i + 1}_postings": s.n_postings for i, s in enumerate(top)},
            labels=[s.skill for s in top])

    known_modes = {k: v for k, v in d.work_mode_mix.items() if k != "unknown"}
    stated = sum(known_modes.values())
    if stated:
        mode, count = max(known_modes.items(), key=lambda kv: kv[1])
        share = _pct(count / stated)
        add("work_mode", "demand",
            f"Of {stated} postings that state a work mode, {share}% are {mode}.",
            stated, coverage, sample_ids, {"postings_stating_mode": stated, "share_pct": share})
    return insights


# ---------- 3. number guard ----------

_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def numbers_in(text: str) -> list[float]:
    return [float(m.replace(",", "")) for m in _NUMBER.findall(text)]


def numbers_allowed(text: str, facts: dict[str, Any], labels: list[str] | tuple[str, ...] = ()) -> bool:
    """True if every number in `text` is one of the facts (small rounding tolerance).

    `labels` (employer, skill, role and location names) are removed first:
    "AWS S3" or "3M" contain digits but are not statistics.
    """
    for label in sorted((lb for lb in labels if lb), key=len, reverse=True):
        text = re.sub(re.escape(label), " ", text, flags=re.IGNORECASE)
    text = LABEL_PHRASES.sub(" ", text)
    if NUMBER_WORDS.search(text):
        return False
    allowed = {float(v) for v in facts.values() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    for num in numbers_in(text):
        if not any(abs(num - a) <= max(0.5, abs(a) * 0.005) for a in allowed):
            return False
    return True


# ---------- summary + recommendations ----------

def template_summary(role: str, location: str, stats: MarketStats) -> str:
    d, pay = stats.demand, stats.salary
    if d.n_relevant == 0:
        return (f"No relevant postings were found for {role} in {location} in the search window. "
                f"This brief rests on insufficient data and should not guide pay or skill decisions.")
    first = f"We found {d.n_relevant} relevant {role} postings in {location} from {d.distinct_employers} employers."
    if pay.median is not None:
        second = (f"Median advertised annual pay is {_money(pay.median)} {pay.currency}, "
                  f"based on {pay.n_disclosed} postings that state pay.")
    else:
        second = "Too few postings state pay to estimate a salary range."
    return f"{first} {second}"


def candidate_titles(relevant: list[Posting], role: str) -> list[str]:
    """Most common posted titles. Counted case-insensitively, shown as employers
    wrote them most often (so "Data Analyst II" and "SQL Developer" keep their caps)."""
    by_key: dict[str, Counter] = {}
    for p in relevant:
        title = " ".join(p.title.split())
        if title:
            by_key.setdefault(title.lower(), Counter())[title] += 1
    ranked = sorted(by_key.values(), key=lambda c: -sum(c.values()))[:5]
    return [c.most_common(1)[0][0] for c in ranked] or [role]


def build_recommendations(stats: MarketStats, title: str) -> Recommendations:
    if stats.demand.n_relevant == 0:
        # No postings, no recommendations: echoing the user's own role back would look like evidence.
        return Recommendations(job_title=None, top_skills=[],
                               note="No recommendations: no relevant postings were found to base them on.",
                               salary_band_note="No band: no postings disclose pay.")
    pay = stats.salary
    band, note = None, None
    if pay.median is not None and pay.n_disclosed >= MIN_PAY_FOR_BAND:
        # Same confidence rule as the pay insight, so the band can't look firmer than its evidence.
        level, why = score_confidence(pay.n_disclosed, pay_caveats(pay.p25, pay.median, pay.p75, pay.disclosure_rate)
                                      + coverage_caveats(stats.location_widened, stats.failed_batches))
        band = SalaryBand(low=pay.p25, high=pay.p75, currency=pay.currency,
                          basis=f"P25-P75 of {pay.n_disclosed} postings that disclose pay",
                          n_postings=pay.n_disclosed, confidence=level,
                          caveat=(f"Low confidence: based on only {pay.n_disclosed} postings with stated pay "
                                  f"({why}); directional only, not a firm band.") if level == "Low" else None)
    else:
        note = f"No band: only {pay.n_disclosed} posting(s) disclose pay (need {MIN_PAY_FOR_BAND})."
    return Recommendations(job_title=title, salary_band=band, salary_band_note=note,
                           top_skills=[s.skill for s in stats.skills[:5]])


def search_queries(state: AgentState) -> list[str]:
    """One line per tool call from the provenance log: what the model searched and what came back."""
    lines = []
    for r in state.get("search_log") or []:
        excl = f" | -{','.join(r.exclude_terms)}" if r.exclude_terms else ""
        lines.append(f"{r.what} | {r.where or 'all'} | {r.country} | {r.max_days_old}d | {r.pages}p{excl} "
                     f"-> {r.status}, {r.n_results} postings" + (f" (attempt {r.attempt})" if r.attempt else ""))
    return lines


ATTRIBUTION = "Job postings and salary data: the Adzuna API (https://www.adzuna.com)."
CONFIDENCE_NOTE = ("Confidence tags (High/Medium/Low) are rule-based labels from sample size and data quality, "
                   "not calibrated statistical probabilities.")


class EvidenceError(ValueError):
    """An insight cites a posting that is not in this run's relevant sample."""


def attach_evidence(insights: list[Insight], relevant: list[Posting]) -> None:
    """Add the source URL to every cited posting id (ids come from code, never from the LLM)."""
    urls = {p.id: p.redirect_url for p in relevant}
    for ins in insights:
        ins.evidence = [EvidenceRef(posting_id=i, url=urls.get(i)) for i in ins.evidence_posting_ids]


def check_evidence(brief: MarketBrief, valid_ids: set[str]) -> None:
    """Every cited posting must be a real, relevant posting of this run; no insight without evidence."""
    for ins in brief.insights:
        cited = set(ins.evidence_posting_ids) | {e.posting_id for e in ins.evidence}
        if not cited:
            raise EvidenceError(f"Insight '{ins.id}' has no evidence postings.")
        if unknown := cited - valid_ids:
            raise EvidenceError(f"Insight '{ins.id}' cites unknown posting ids: {sorted(unknown)}.")


# ---------- the node ----------

def write_brief(state: AgentState) -> dict[str, Any]:
    stats: MarketStats = state["stats"]
    req = state["request"]
    role = req.role or state["raw_request"]
    location = req.location or state["search_plan"].where or state["search_plan"].country_code.upper()

    relevant = relevant_postings(state)

    insights = build_insights(stats, relevant)
    attach_evidence(insights, relevant)
    titles = candidate_titles(relevant, role)
    summary = template_summary(role, location, stats)
    title = titles[0]
    notes: list[str] = []
    accepted = 0  # LLM sentences (insights + summary) that passed the checks

    if stats.demand.n_relevant > 0:
        try:
            narrative = ask_structured(BriefNarrative, NARRATIVE_SYSTEM, _narrative_input(role, location, insights, titles))
            wording = {w.insight_id: w.statement for w in narrative.insights}
            all_facts = {f"{i.id}.{k}": v for i in insights for k, v in i.facts.items()}
            all_labels = [role, location] + [lb for i in insights for lb in i.labels]
            for ins in insights:
                text = wording.get(ins.id, "").strip()
                if text and numbers_allowed(text, ins.facts, ins.labels):
                    ins.statement = text
                    accepted += 1
                elif text:
                    notes.append(f"Kept the computed wording for '{ins.id}': the rewrite used numbers not in its evidence.")
            if 2 <= count_sentences(narrative.summary) <= 3 and numbers_allowed(narrative.summary, all_facts, all_labels):
                summary = narrative.summary.strip()
                accepted += 1
            else:
                notes.append("Kept the computed summary: the rewrite failed the length or number check.")
            if narrative.recommended_title in titles:
                title = narrative.recommended_title
        except Exception as exc:  # wording is optional; the numbers are already correct
            notes.append(f"Wording step failed ({exc.__class__.__name__}); used computed sentences.")

    s = get_settings()
    limitations = [
        ATTRIBUTION,
        LIMITATION,
        CONFIDENCE_NOTE,
        "Adzuna returns description snippets, so skill counts are lower bounds.",
        "Pay statistics exclude Adzuna's predicted salaries and use only employer-stated pay.",
    ]
    if stats.demand.n_relevant < s.min_postings:
        limitations.append(f"Fewer than {s.min_postings} relevant postings: treat findings as directional.")

    brief = MarketBrief(
        role=role,
        location=location,
        summary=summary,
        insights=insights,
        recommendations=build_recommendations(stats, title),
        outlook=hiring_outlook(stats.demand, coverage_caveats(stats.location_widened, stats.failed_batches)),
        run_notes=RunNotes(
            questions_and_answers=[{"question": qa.question, "answer": qa.answer, "status": qa.status, "issue": qa.issue}
                                   for qa in state.get("clarifications") or []],
            search_queries=search_queries(state),
            postings_fetched_unique=stats.demand.n_fetched_unique,
            postings_title_match=stats.demand.n_title_match,
            postings_analysed=stats.demand.n_analysed,
            postings_relevant=stats.demand.n_relevant,
            batches=state.get("batches_total", 0),
            failed_batches=stats.failed_batches,
            broaden_retries=state.get("broaden_retries", 0),
            search_funnel=state["search_counts"].model_dump() if state.get("search_counts") else {},
            llm_irrelevant=sum(not f.is_relevant for f in state.get("extractions") or []),
            extraction_audit=_sum_audits(state.get("extraction_audit") or []),
            wording=("llm" if accepted == len(insights) + 1 else "llm_partial" if accepted
                     else "deterministic_fallback"),
            assumptions=list(dict.fromkeys(state.get("assumptions") or [])),
            limitations=limitations,
            warnings=list(dict.fromkeys(state.get("warnings") or [])),
            errors=list(dict.fromkeys(state.get("errors") or [])),
            model=s.llm_model,
            generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        ),
    )
    check_evidence(brief, {p.id for p in relevant})   # a fabricated citation stops the run here
    return {"brief": brief, "brief_markdown": render_markdown(brief), "notes": notes}


def _sum_audits(audits: list) -> dict[str, int]:
    total: dict[str, int] = {}
    for a in audits:
        for k, v in a.model_dump().items():
            total[k] = total.get(k, 0) + v
    return {k: v for k, v in total.items() if v}


def _narrative_input(role: str, location: str, insights: list[Insight], titles: list[str]) -> str:
    lines = [f"Role: {role}", f"Location: {location}", f"Candidate titles: {titles}", "", "Insights:"]
    for i in insights:
        lines.append(f"- id={i.id} confidence={i.confidence} n={i.n_postings}\n  draft: {i.statement}\n  facts: {i.facts}")
    return "\n".join(lines)
