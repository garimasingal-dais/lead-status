"""Offline unit tests for the pure scoring/cleaning logic (no network)."""
import lead_scoring as ls


def test_clean_domain():
    assert ls.clean_domain("Www.eros.ae") == "eros.ae"
    assert ls.clean_domain("Na\n.com") == "na.com"
    assert ls.clean_domain("please call") is None
    assert ls.clean_domain("piyush.sood@vetic.in") == "vetic.in"


def test_pick_domain_prefers_email_on_mismatch():
    assert ls.pick_domain("abc.com", "x@aipl-india.com") == (
        "aipl-india.com", "email (website mismatch)")
    assert ls.pick_domain("hooves.in", "a@hooves.in") == ("hooves.in", "website")
    assert ls.pick_domain("", "a@gmail.com") == (None, "none")


def test_person_searchable():
    assert not ls.person_searchable("Priya", "p@x.com")
    assert not ls.person_searchable("Venkat P", "sales@x.com")
    assert ls.person_searchable("Harshal Jain", "harshal.jain@kapiva.in")


def test_hot_requires_large_verified_company():
    c = {"company_found": True, "website_live": True,
         "is_operating_business": True, "employee_count_low": 201,
         "employee_count_high": 500, "monthly_traffic_estimate": 50000,
         "confidence": "high"}
    p = {"person_found": True, "works_at_company": True,
         "current_designation": "Chief Marketing Officer",
         "is_founder_or_owner": False}
    assert ls.categorize("a@kapiva.in", c, p)["category"] == "Hot"
    c["confidence"] = "low"
    assert ls.categorize("a@kapiva.in", c, p)["category"] == "Warm"


def test_no_company_is_cold():
    assert ls.categorize("a@x.com", None, None)["category"] == "Cold"
