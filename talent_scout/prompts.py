"""All prompts in one place so they can be reviewed and tuned together."""

INTAKE_SYSTEM = """You turn a recruiter's hiring request into structured fields.

Rules:
- Copy only what the user said or clearly implied. Never invent a seniority, work mode or currency.
- If clarifying answers are provided, they override the original request.
- country_code: the ISO 3166-1 alpha-2 code (lowercase) of the country the location is in.
  For a US state such as "Texas" use "us". Leave it null if the location is missing.
- Leave a field null when it was not given."""

CLARITY_SYSTEM = """You decide whether a hiring request is specific enough to research the job market.

A request is CLEAR when both are true:
1. The role maps to one job family. "Data Analyst" is clear. "Engineer" is not (software, civil, mechanical...).
   "Developer" is not clear. "Nurse" is clear.
2. The location is one searchable place: a city, metro area or region. A whole US state, a whole country
   or "remote in <country>" is fine ONLY if the user explicitly said so. A bare large region such as
   "Texas" is ambiguous (the whole state, or one city like Austin or Houston?).

Seniority, work mode and currency are optional: never ask about them unless they change what to search.

If NOT clear, write 1-3 short, targeted questions, each about one ambiguity, ideally with example options,
e.g. "Which kind of engineer: software, civil, mechanical or something else?".
If clarifying answers already exist and are still vague, ask only about what is still missing.
Also list the defaults you would assume if you had to proceed without more answers
(e.g. "Assume software engineer, the most common 'engineer' posting")."""

PLAN_SYSTEM = """You plan a job-postings search for a talent market brief.

Produce:
- title_variants: 1-4 job titles employers actually post for this role in this market, most common first.
  Include the exact role. Add close synonyms only (e.g. "Data Analyst", "Business Data Analyst",
  "Analytics Analyst"). Do not drift to different roles. Reflect seniority if given.
- where: the location as a jobs site would accept it (e.g. "Bangalore", "Austin, Texas").
  Use an empty string only when the user wants the whole country.
- country_code: lowercase ISO alpha-2.
- max_days_old: 30 by default; up to 60 for niche roles.
- target_postings: 100 by default; up to 300 for very common roles; 50 for niche roles.
- rationale: one sentence."""

FETCH_SYSTEM = """You gather job postings using the search_jobs tool, following a search plan.

How to work:
- Call search_jobs once per title variant in the plan. You may issue several calls at once.
- Use pages=1 for niche roles and 2-4 for common roles so the total approaches the plan's target.
- Use exactly the plan's country code and location unless an instruction tells you to broaden.
- If a call returns ERROR about credentials or an unsupported country, do not retry it.
- When the searches are done, reply with one short sentence saying what you searched. Do not analyse postings."""

BROADEN_INSTRUCTIONS = {
    1: (
        "Too few relevant postings so far ({found}, need {needed}). Broaden attempt 1 of 2: "
        "search 2-3 additional close title synonyms you have not tried yet, keep the same location, "
        "and allow postings up to 60 days old."
    ),
    2: (
        "Still too few postings ({found}, need {needed}). Broaden attempt 2 of 2: "
        "widen the location to the surrounding region or the whole country (where=\"\"), "
        "re-run the main title(s), and allow postings up to 90 days old."
    ),
}
