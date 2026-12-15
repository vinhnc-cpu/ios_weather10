"""
Server-side geo resolution from the request's IP, replacing 3 features the
client used to have to self-report (sub_continent, market_tier, and the
earlier binary is_high_purchase_market it replaces).

Why: sub_continent/country in the training data (ios_weather10_ga4_raw) are
resolved by GA4's OWN backend from the request IP (geo-IP lookup) — the app
has no equivalent local API for this (Locale.current.region is a device/
carrier SETTING, not an IP-based geolocation, and can disagree with it
arbitrarily). Moving this server-side removes an unreliable client
computation and guarantees the same IP-based resolution method GA4 uses.

Source of the IP-derived country: the `CF-IPCountry` request header, added
automatically by Cloudflare's edge for every request proxied through a
Cloudflare Tunnel (verified 2026-09 setup — see cloudflared quick tunnel).
ISO 3166-1 alpha-2 code, or "XX" if Cloudflare couldn't determine it, or
absent entirely when NOT behind Cloudflare (e.g. direct LAN testing) — code
below defaults to "unknown"/"" in both cases, never raises.

The sub_continent groupings are the UN M49 geoscheme — the same standard
GA4/BigQuery itself uses for the geo.sub_continent field (verified 2026-09-04
against real values: "Southeast Asia", "Southern Asia", "Southern Europe",
"Western Europe", "Eastern Asia", etc.). Public reference data, not app-
internal — same footing as _PRO_MODEL_IDENTIFIERS in
features/feature_engineering.py. NOT independently verified row-by-row
against ga4_raw for every one of the ~195 codes below (unlike the smaller,
spot-checked MARKET_TIER lists) — treat as best-effort; a wrong
sub_continent for a rare country degrades gracefully (one noisy category),
it doesn't break the request.

market_tier (added 2026-09-04, replaces the old binary
is_high_purchase_market): 3-tier income classification supplied directly by
the user (not derived/verified against purchase data by Claude) —
HIGH (42), MEDIUM/upper-middle (31), LOW (42) countries; anything else
(~80 remaining ISO codes) falls to "unknown".
"""

# ── market_tier: high / medium / low, per explicit list (2026-09-04) ──────
_MARKET_TIER_HIGH = {
    "US", "CA", "GB", "IE", "DE", "FR", "NL", "BE", "LU", "AT", "CH", "DK",
    "SE", "NO", "FI", "IS", "IT", "ES", "PT", "GR", "EE", "LV", "LT", "SI",
    "SK", "CY", "MT", "AU", "NZ", "JP", "KR", "SG", "HK", "TW", "MO", "IL",
    "AE", "SA", "QA", "KW", "BH", "OM",
}
_MARKET_TIER_MEDIUM = {
    "BR", "MX", "AR", "CL", "CO", "PE", "UY", "CR", "PA", "DO", "EC", "CN",
    "MY", "TH", "TR", "RU", "BY", "KZ", "PL", "CZ", "HU", "RO", "BG", "HR",
    "RS", "ME", "MK", "BA", "AL", "ZA", "MU",
}
_MARKET_TIER_LOW = {
    "VN", "IN", "ID", "PH", "KH", "LA", "MM", "PK", "BD", "LK", "NP", "BT",
    "MV", "EG", "MA", "TN", "DZ", "JO", "IQ", "LB", "UA", "MD", "GE", "AM",
    "AZ", "UZ", "KG", "TJ", "TM", "MN", "BO", "PY", "GT", "HN", "SV", "NI",
    "VE", "NG", "KE", "GH", "TZ", "UG",
}

# ISO 3166-1 alpha-2 -> UN M49 sub-region name, matching GA4 geo.sub_continent
# spelling exactly (verified against real values in ga4_raw 2026-09-04).
_SUB_CONTINENT_BY_ISO = {
    # Northern America
    "US": "Northern America", "CA": "Northern America", "BM": "Northern America",
    "GL": "Northern America", "PM": "Northern America",
    # Central America
    "MX": "Central America", "GT": "Central America", "BZ": "Central America",
    "SV": "Central America", "HN": "Central America", "NI": "Central America",
    "CR": "Central America", "PA": "Central America",
    # Caribbean
    "CU": "Caribbean", "DO": "Caribbean", "HT": "Caribbean", "JM": "Caribbean",
    "PR": "Caribbean", "TT": "Caribbean", "BS": "Caribbean", "BB": "Caribbean",
    "AG": "Caribbean", "GD": "Caribbean", "KN": "Caribbean", "LC": "Caribbean",
    "VC": "Caribbean", "DM": "Caribbean", "AI": "Caribbean", "AW": "Caribbean",
    "CW": "Caribbean", "KY": "Caribbean", "VG": "Caribbean", "VI": "Caribbean",
    "TC": "Caribbean", "MQ": "Caribbean", "GP": "Caribbean",
    # South America
    "BR": "South America", "AR": "South America", "CL": "South America",
    "CO": "South America", "PE": "South America", "VE": "South America",
    "EC": "South America", "BO": "South America", "PY": "South America",
    "UY": "South America", "GY": "South America", "SR": "South America",
    "GF": "South America", "FK": "South America",
    # Northern Europe
    "GB": "Northern Europe", "IE": "Northern Europe", "NO": "Northern Europe",
    "SE": "Northern Europe", "DK": "Northern Europe", "FI": "Northern Europe",
    "IS": "Northern Europe", "EE": "Northern Europe", "LV": "Northern Europe",
    "LT": "Northern Europe", "FO": "Northern Europe", "AX": "Northern Europe",
    "SJ": "Northern Europe", "GG": "Northern Europe", "JE": "Northern Europe",
    "IM": "Northern Europe",
    # Western Europe
    "DE": "Western Europe", "FR": "Western Europe", "NL": "Western Europe",
    "BE": "Western Europe", "CH": "Western Europe", "AT": "Western Europe",
    "LU": "Western Europe", "LI": "Western Europe", "MC": "Western Europe",
    # Southern Europe
    "IT": "Southern Europe", "ES": "Southern Europe", "PT": "Southern Europe",
    "GR": "Southern Europe", "HR": "Southern Europe", "SI": "Southern Europe",
    "RS": "Southern Europe", "BA": "Southern Europe", "MK": "Southern Europe",
    "AL": "Southern Europe", "ME": "Southern Europe", "MT": "Southern Europe",
    "AD": "Southern Europe", "SM": "Southern Europe", "VA": "Southern Europe",
    "XK": "Southern Europe", "CY": "Southern Europe",
    # Eastern Europe
    "PL": "Eastern Europe", "RO": "Eastern Europe", "CZ": "Eastern Europe",
    "HU": "Eastern Europe", "BG": "Eastern Europe", "SK": "Eastern Europe",
    "UA": "Eastern Europe", "BY": "Eastern Europe", "MD": "Eastern Europe",
    "RU": "Eastern Europe",
    # Eastern Asia
    "CN": "Eastern Asia", "JP": "Eastern Asia", "KR": "Eastern Asia",
    "KP": "Eastern Asia", "MN": "Eastern Asia", "HK": "Eastern Asia",
    "TW": "Eastern Asia", "MO": "Eastern Asia",
    # Southeast Asia
    "VN": "Southeast Asia", "TH": "Southeast Asia", "ID": "Southeast Asia",
    "MY": "Southeast Asia", "PH": "Southeast Asia", "SG": "Southeast Asia",
    "MM": "Southeast Asia", "KH": "Southeast Asia", "LA": "Southeast Asia",
    "BN": "Southeast Asia", "TL": "Southeast Asia",
    # Southern Asia
    "IN": "Southern Asia", "PK": "Southern Asia", "BD": "Southern Asia",
    "LK": "Southern Asia", "NP": "Southern Asia", "AF": "Southern Asia",
    "BT": "Southern Asia", "MV": "Southern Asia", "IR": "Southern Asia",
    # Western Asia
    "TR": "Western Asia", "SA": "Western Asia", "AE": "Western Asia",
    "IL": "Western Asia", "IQ": "Western Asia", "JO": "Western Asia",
    "LB": "Western Asia", "SY": "Western Asia", "YE": "Western Asia",
    "OM": "Western Asia", "KW": "Western Asia", "QA": "Western Asia",
    "BH": "Western Asia", "PS": "Western Asia", "GE": "Western Asia",
    "AM": "Western Asia", "AZ": "Western Asia",
    # Central Asia
    "KZ": "Central Asia", "UZ": "Central Asia", "TM": "Central Asia",
    "TJ": "Central Asia", "KG": "Central Asia",
    # Northern Africa
    "EG": "Northern Africa", "MA": "Northern Africa", "DZ": "Northern Africa",
    "TN": "Northern Africa", "LY": "Northern Africa", "SD": "Northern Africa",
    "EH": "Northern Africa",
    # Western Africa
    "NG": "Western Africa", "GH": "Western Africa", "SN": "Western Africa",
    "CI": "Western Africa", "ML": "Western Africa", "BF": "Western Africa",
    "NE": "Western Africa", "GN": "Western Africa", "BJ": "Western Africa",
    "TG": "Western Africa", "SL": "Western Africa", "LR": "Western Africa",
    "MR": "Western Africa", "GM": "Western Africa", "GW": "Western Africa",
    "CV": "Western Africa",
    # Eastern Africa
    "KE": "Eastern Africa", "ET": "Eastern Africa", "TZ": "Eastern Africa",
    "UG": "Eastern Africa", "MZ": "Eastern Africa", "MG": "Eastern Africa",
    "ZM": "Eastern Africa", "ZW": "Eastern Africa", "RW": "Eastern Africa",
    "SO": "Eastern Africa", "SS": "Eastern Africa", "ER": "Eastern Africa",
    "DJ": "Eastern Africa", "BI": "Eastern Africa", "MW": "Eastern Africa",
    "MU": "Eastern Africa", "KM": "Eastern Africa", "SC": "Eastern Africa",
    "RE": "Eastern Africa", "YT": "Eastern Africa",
    # Middle Africa
    "CD": "Middle Africa", "CM": "Middle Africa", "AO": "Middle Africa",
    "TD": "Middle Africa", "CG": "Middle Africa", "GA": "Middle Africa",
    "CF": "Middle Africa", "GQ": "Middle Africa", "ST": "Middle Africa",
    # Southern Africa
    "ZA": "Southern Africa", "NA": "Southern Africa", "BW": "Southern Africa",
    "SZ": "Southern Africa", "LS": "Southern Africa",
    # Australia and New Zealand
    "AU": "Australia and New Zealand", "NZ": "Australia and New Zealand",
    # Melanesia / Micronesia / Polynesia
    "PG": "Melanesia", "FJ": "Melanesia", "SB": "Melanesia", "VU": "Melanesia",
    "NC": "Melanesia",
    "GU": "Micronesia", "FM": "Micronesia", "KI": "Micronesia", "PW": "Micronesia",
    "MH": "Micronesia", "NR": "Micronesia",
    "PF": "Polynesia", "WS": "Polynesia", "TO": "Polynesia", "TV": "Polynesia",
    "CK": "Polynesia", "NU": "Polynesia", "WF": "Polynesia", "AS": "Polynesia",
}


def _market_tier(code: str) -> str:
    if code in _MARKET_TIER_HIGH:
        return "high"
    if code in _MARKET_TIER_MEDIUM:
        return "medium"
    if code in _MARKET_TIER_LOW:
        return "low"
    return "unknown"


def resolve_geo(cf_ip_country: str | None) -> tuple[str, str]:
    """
    cf_ip_country: raw value of the CF-IPCountry request header, or None if
    absent (not behind Cloudflare, or Cloudflare couldn't resolve it — it
    also sends the literal string "XX" in that case).

    Returns (sub_continent, market_tier) — sub_continent is '' and
    market_tier is 'unknown' (matching the training data's own coalesce
    convention for unresolved geo) when the code is missing/unmapped.
    """
    code = (cf_ip_country or "").upper()
    if not code or code in ("XX", "T1"):  # T1 = Tor exit node, per Cloudflare docs
        return "", "unknown"
    sub_continent = _SUB_CONTINENT_BY_ISO.get(code, "")
    return sub_continent, _market_tier(code)
