"""
Lead scoring logic (from test4.py, the best performer: 20/24 on the labeled
sample). Pure functions plus `score_lead()`, which calls the Perplexity Agent
API (people_search + web_search) and returns a category with its breakdown.

Scoring (each component 0-2, then weighted):
    total = size*3 + designation*1.5 + traffic*1.5 + info*1 + email*1   (max 16)
    Cold : no real, live, operating company found (checked first)
    Hot  : total >= 11 AND size score == 2 AND company confidence != low
    Warm : total >= 6
    Cold : otherwise
"""
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor

import requests

API_URL = "https://api.perplexity.ai/v1/agent"
MODEL = "openai/gpt-6-luna"   # the only model used for inference
SEARCH_TYPE = "fast"          # "fast" = cheaper/faster; "web" = standard search


def get_api_key():
    key = os.environ.get("PERPLEXITY_API_KEY")
    if not key:
        raise RuntimeError("PERPLEXITY_API_KEY is not set")
    return key


WEB_TOOL = {"type": "web_search", "search_type": SEARCH_TYPE}
PEOPLE_TOOL = {"type": "people_search"}

FREE_DOMAINS = {
    "gmail.com", "yahoo.com", "yahoo.in", "outlook.com", "hotmail.com",
    "live.com", "icloud.com", "proton.me", "protonmail.com", "rediffmail.com",
}
ROLE_MAILBOXES = {
    "sales", "support", "hello", "info", "contact", "admin", "enquiry",
    "inquiry", "office", "mail", "team", "hr", "care", "help",
}
DOMAIN_RE = re.compile(r"^[a-z0-9-]+(\.[a-z0-9-]+)+$")

# Weights for the total (see module docstring).
W_SIZE, W_DESIG, W_TRAFFIC, W_INFO, W_EMAIL = 3, 1.5, 1.5, 1, 1
HOT_MIN, WARM_MIN = 11, 6
SCALE_POINTS = {"enterprise": 2, "mid": 1, "small": 0}  # headcount fallback
# Generic TLD / suffix labels ignored when comparing two domains.
TLD_LABELS = {"com", "in", "co", "org", "net", "ac", "edu", "gov", "io", "ae",
              "uk", "us", "biz", "info", "app", "ai"}
# Mailbox names that themselves state a senior role (used only when no person
# lookup was possible).
SENIOR_MAILBOX_RE = re.compile(
    r"^(co-?founder|founder|owner|ceo|md|president|director|chairman)$")
COMPANY_PROMPT = """You are a B2B lead-research analyst. Research the company that
owns the website below. Use web search; prefer the company's own site, LinkedIn
company page, Crunchbase, and traffic tools (Similarweb, Semrush) as sources.

Rules:
- Use only facts found in sources. If a value cannot be found, return null.
- Never guess or infer from the company name.
- employee_count_low/high: the headcount range (e.g. LinkedIn "51-200" ->
  51 and 200). If only one number exists, use it for both.
- monthly_traffic_estimate: estimated monthly website visits as a single number.
- website_live: true only if the site actually loads and belongs to a real,
  operating business (false for parked, expired, generic placeholder or
  unrelated domains).
- company_scale: your overall judgement of the company's size from sources.
  "enterprise" = large/established organisation (e.g. listed company, part of
  a large group, multinational or nationally known brand, 200+ staff);
  "mid" = roughly 50-199 staff; "small" = under 50 staff; "unknown" if
  sources do not support any judgement. Base it on evidence, not on guesses.
- is_operating_business: true only if sources show a real business that
  actually sells products or services (false for domains for sale, empty or
  template sites, personal/hobby pages, directories, or email-only domains).
- confidence: how well the sources identify THIS company for THIS website.
  Use "low" if you had to rely on weak or conflicting matches.
- parent_company: the parent group or owner if the company is a subsidiary or
  brand of a larger group, else null.

Website: {domain}
Contact email domain (a hint only, may be the same or a related domain):
{email_domain}

Return ONLY this JSON, no other text:
{{
  "company_found": boolean,
  "company_name": string|null,
  "parent_company": string|null,
  "website_live": boolean,
  "is_operating_business": boolean,
  "company_scale": "enterprise"|"mid"|"small"|"unknown",
  "employee_count_low": number|null,
  "employee_count_high": number|null,
  "employee_source_url": string|null,
  "monthly_traffic_estimate": number|null,
  "traffic_source_url": string|null,
  "confidence": "high"|"medium"|"low"
}}"""

PERSON_PROMPT = """You are verifying a sales lead. First use people search to find
this person's professional profile, then use web search (LinkedIn, the company
website's team/about page, news, interviews) to confirm it.

Rules:
- The profile counts only if it matches BOTH the name and the company below
  (website or email domain). A same-name person at a different company is NOT
  a match: set person_found=false.
- works_at_company is true only if the source shows they CURRENTLY work at, or
  own, this company. Past roles do not count.
- current_designation: their exact current job title at this company.
- is_founder_or_owner: true only if sources say founder, co-founder, owner,
  proprietor or managing partner.
- Use only facts found in sources. If not found, return null. Never guess.

Name: {name}
Email: {email}
Company website: {domain}

Do the lookup with the full name above, and also try the name as it appears in
the email address. Return ONLY this JSON, no other text:
{{
  "person_found": boolean,
  "works_at_company": boolean,
  "current_designation": string|null,
  "is_founder_or_owner": boolean,
  "source_url": string|null,
  "confidence": "high"|"medium"|"low"
}}"""


# ---------- input cleaning ----------

def clean_domain(value):
    """Turn messy 'Company URL' input into a bare domain, or None."""
    v = re.sub(r"\s+", "", (value or "").lower())  # also fixes 'Na\n.com'
    if "@" in v:  # an email pasted into the URL column
        v = v.split("@")[-1]
    v = re.sub(r"^https?://", "", v)
    v = re.sub(r"^www\.", "", v)
    v = v.split("/")[0]
    return v if DOMAIN_RE.match(v) else None


def _tokens(domain):
    labels = re.split(r"[.\-]", domain)
    return [t for t in labels if t and t not in TLD_LABELS]


def domains_related(a, b):
    """True if two domains plausibly belong to the same organisation."""
    ta, tb = _tokens(a), _tokens(b)
    return any(x == y or (len(x) >= 3 and x in y) or (len(y) >= 3 and y in x)
               for x in ta for y in tb)


def pick_domain(website, email):
    """Typed website wins, unless the email has a business domain that is
    unrelated to it: the person works where their email is, so a conflicting
    website is treated as bad data."""
    d = clean_domain(website)
    e = clean_domain(email)
    e = e if e and e not in FREE_DOMAINS else None
    if d and e and not domains_related(d, e):
        return e, "email (website mismatch)"
    if d:
        return d, "website"
    if e:
        return e, "email"
    return None, "none"


def mailbox_local(email):
    return email.split("@")[0].lower() if "@" in email else ""


def full_name(name, email):
    """If only one word was typed, try to complete it from 'first.last' style
    email addresses."""
    if len(name.split()) >= 2:
        return name
    parts = [p for p in re.split(r"[._\-]", mailbox_local(email))
             if p.isalpha() and len(p) > 1]
    if len(parts) >= 2 and parts[0] in name.lower():
        return " ".join(p.capitalize() for p in parts[:2])
    return name


def person_searchable(name, email):
    """Skip the person call for single names and role mailboxes (low value)."""
    return (len(name.split()) >= 2
            and mailbox_local(email) not in ROLE_MAILBOXES)


# ---------- Perplexity Agent API ----------

def extract_text(data):
    """Pull the model's text out of an Agent API response."""
    if isinstance(data.get("output_text"), str) and data["output_text"].strip():
        return data["output_text"]
    parts = []
    for item in data.get("output") or []:
        if not isinstance(item, dict):
            continue
        for part in item.get("content") or []:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
    return "\n".join(parts)


def parse_json(text):
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, flags=re.S)  # first {...} block
        if m:
            return json.loads(m.group(0))
        raise


def usage_summary(data):
    """Cost figure that Perplexity sends back in `usage`."""
    u = data.get("usage") or {}
    cost = u.get("cost") or {}
    return {"cost_usd": cost.get("total_cost") if isinstance(cost, dict) else None}


def call_perplexity(prompt, tools=None):
    """Returns (parsed_json_or_None, usage_summary_dict, error_or_None)."""
    usage = usage_summary({})
    try:
        r = requests.post(
            API_URL,
            headers={"Authorization": f"Bearer {get_api_key()}"},
            json={
                "model": MODEL,
                "input": prompt,
                "tools": tools or [WEB_TOOL],
            },
            timeout=120,
        )
        if not r.ok:
            return None, usage, f"HTTP {r.status_code}: {r.text[:300]}"
        data = r.json()
        usage = usage_summary(data)  # log cost even if parsing fails below
        return parse_json(extract_text(data)), usage, None
    except Exception as e:  # keep going on failures; record them
        return None, usage, f"{type(e).__name__}: {e}"


# ---------- scoring ----------

def size_score(c):
    """0-2 from headcount; falls back to the model's company_scale (or the
    parent company's scale) when no headcount was found. Unknown -> 0."""
    if not c:
        return 0
    vals = [c.get(k) for k in ("employee_count_low", "employee_count_high")]
    vals = [v for v in vals if isinstance(v, (int, float))]
    if vals:
        n = sum(vals) / len(vals)
        return 2 if n >= 200 else 1 if n >= 50 else 0
    scale = (c.get("company_scale") or "").lower()
    if scale in SCALE_POINTS:
        return SCALE_POINTS[scale]
    return 0


def designation_score(p, email=""):
    """0-2 by decision-making power. Only counts if the person is verified.
    If no lookup result exists, a senior-role mailbox name gives 2."""
    p = p or {}
    d = (p.get("current_designation") or "").lower()
    if not p.get("person_found") and SENIOR_MAILBOX_RE.match(mailbox_local(email)):
        return 2
    if not d or not p.get("works_at_company"):
        return 0
    if p.get("is_founder_or_owner") or re.search(
            r"founder|owner|proprietor|managing (partner|director)", d):
        return 2
    if re.search(r"\bchief\b|\bc[a-z]o\b|\bpresident\b", d):
        return 2
    if re.search(r"\bvp\b|vice president", d) and re.search(
            r"marketing|growth|sales|digital|brand", d):
        return 2
    if re.search(r"director|head|manager|lead", d) and re.search(
            r"marketing|growth|seo|digital|brand|demand|content", d):
        return 1
    return 0


def traffic_score(c):
    """0-2 from monthly visits. Unknown -> 1 (neutral)."""
    t = (c or {}).get("monthly_traffic_estimate")
    if not isinstance(t, (int, float)):
        return 1
    return 2 if t >= 1500 else 1 if t >= 100 else 0


def info_score(c, p):
    """0-2: one point for a verified company, one for a verified person."""
    c, p = c or {}, p or {}
    company_ok = bool(c.get("company_found") and c.get("website_live"))
    person_ok = bool(p.get("person_found") and p.get("works_at_company"))
    return int(company_ok) + int(person_ok)


def email_score(email, p, desig_pts):
    """0-2: business domain = 2; free domain but verified senior person = 1."""
    domain = email.split("@")[-1].lower() if "@" in email else ""
    if domain and domain not in FREE_DOMAINS:
        return 2
    verified = p and p.get("person_found") and p.get("works_at_company")
    return 1 if (verified and desig_pts == 2) else 0


def categorize(email, c, p):
    s, d = size_score(c), designation_score(p, email)
    t, i = traffic_score(c), info_score(c, p)
    e = email_score(email, p, d)
    total = (s * W_SIZE + d * W_DESIG + t * W_TRAFFIC
             + i * W_INFO + e * W_EMAIL)
    # Hot = large (200+) company with a high total. Warm = smaller real
    # company. Everything unverifiable / junk falls to Cold.
    c = c or {}
    company_ok = bool(c.get("company_found") and c.get("website_live")
                      and c.get("is_operating_business") is not False)
    low_conf = (c.get("confidence") or "").lower() == "low"
    if not company_ok:
        cat = "Cold"  # no real, live, operating company -> not a usable lead
    elif total >= HOT_MIN and s == 2 and not low_conf:
        cat = "Hot"
    elif total >= WARM_MIN:
        cat = "Warm"
    else:
        cat = "Cold"
    return {"total": total, "category": cat,
            "parts": {"size": s, "designation": d, "traffic": t, "info": i,
                      "email": e}}


# ---------- public entry point ----------

def score_lead(name, email, website=""):
    """Score one lead. Returns a JSON-serialisable dict."""
    name = (name or "").strip()
    email = (email or "").strip()
    website = website or ""
    domain, domain_source = pick_domain(website, email)
    name = full_name(name, email)
    do_person = person_searchable(name, email)

    c = p = None
    c_use = p_use = usage_summary({})
    errs = []
    jobs = {}
    email_domain = clean_domain(email)
    email_hint = (email_domain if email_domain and email_domain not in FREE_DOMAINS
                  else "none (free or missing email domain)")
    with ThreadPoolExecutor(max_workers=2) as ex:
        if domain:
            jobs["c"] = ex.submit(
                call_perplexity,
                COMPANY_PROMPT.format(domain=domain, email_domain=email_hint))
        if do_person:
            jobs["p"] = ex.submit(
                call_perplexity,
                PERSON_PROMPT.format(name=name, email=email,
                                     domain=domain or "unknown"),
                [PEOPLE_TOOL, WEB_TOOL])
        if "c" in jobs:
            c, c_use, err = jobs["c"].result()
            err and errs.append("company: " + err)
            # Typed website was bogus but the email has a different business
            # domain: retry the company lookup once on the email domain.
            if (not err and not (c or {}).get("company_found")
                    and email_domain and email_domain not in FREE_DOMAINS
                    and email_domain != domain
                    and domain_source == "website"):
                c2, u2, err2 = call_perplexity(COMPANY_PROMPT.format(
                    domain=email_domain, email_domain=email_hint))
                c_use = {"cost_usd": (c_use["cost_usd"] or 0)
                         + (u2["cost_usd"] or 0)}
                if not err2 and (c2 or {}).get("company_found"):
                    c, domain = c2, email_domain
        if "p" in jobs:
            p, p_use, err = jobs["p"].result()
            err and errs.append("person: " + err)

    result = categorize(email, c, p)
    # If every attempted call failed, the score is meaningless.
    if jobs and len(errs) == len(jobs):
        result["category"] = "API_ERROR"
    cost = (c_use["cost_usd"] or 0) + (p_use["cost_usd"] or 0)
    return {
        "name": name,
        "email": email,
        "domain_used": domain,
        "domain_source": domain_source,
        "category": result["category"],
        "total_score": result["total"],
        "breakdown": result["parts"],
        "cost_usd": round(cost, 6),
        "errors": errs,
        "company": c,
        "person": p,
    }
