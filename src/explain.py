"""Plain-language descriptions of every feature value, and a helper that turns
SHAP values into readable reasons.

Used by the Phase 7 notebook and by the Streamlit app (Phase 8).
Value meanings follow the UCI dataset documentation (Mohammad & McCluskey):
-1 = phishing-like, 0 = suspicious, 1 = legitimate-like (redirect: 0 = few, 1 = many).
"""
import numpy as np

# feature -> (group, short label, {value: what that value means})
FEATURE_INFO = {
    # --- Address bar (the link itself) ---
    "having_ip_address": ("Address bar", "IP address in the link",
        {-1: "the link uses a raw IP address instead of a domain name", 1: "the link uses a normal domain name"}),
    "url_length": ("Address bar", "Link length",
        {-1: "the link is very long (over 75 characters)", 0: "the link is medium length (54–75 characters)", 1: "the link is short (under 54 characters)"}),
    "shortining_service": ("Address bar", "Link shortener",
        {-1: "the link is hidden behind a shortener (e.g. bit.ly)", 1: "no link shortener is used"}),
    "having_at_symbol": ("Address bar", "'@' symbol in the link",
        {-1: "the link contains '@', which makes the browser ignore what comes before it", 1: "no '@' in the link"}),
    "double_slash_redirecting": ("Address bar", "Extra '//' in the link",
        {-1: "an extra '//' later in the link redirects to another site", 1: "no extra '//' redirect in the link"}),
    "prefix_suffix": ("Address bar", "Dash in the domain",
        {-1: "the domain contains a dash (e.g. paypal-secure.com)", 1: "the domain has no dash"}),
    "having_sub_domain": ("Address bar", "Sub-domains",
        {-1: "the domain has several stacked sub-domains", 0: "the domain has one extra sub-domain", 1: "the domain has no extra sub-domains"}),
    "sslfinal_state": ("Address bar", "HTTPS certificate",
        {-1: "the site has no trusted HTTPS certificate", 0: "the site uses HTTPS from an untrusted issuer", 1: "the site has a valid HTTPS certificate from a trusted issuer"}),
    "domain_registration_length": ("Address bar", "Domain registration period",
        {-1: "the domain is registered for a year or less", 1: "the domain is registered for more than a year"}),
    "favicon": ("Address bar", "Site icon (favicon) source",
        {-1: "the site icon loads from another domain", 1: "the site icon loads from the same domain"}),
    "port": ("Address bar", "Open ports",
        {-1: "unusual ports are open", 1: "only the standard ports are open"}),
    "https_token": ("Address bar", "'https' inside the domain name",
        {-1: "the domain name itself contains 'https' to look secure", 1: "no fake 'https' in the domain name"}),
    # --- Abnormal page content ---
    "request_url": ("Abnormal content", "Images and media source",
        {-1: "most images and media load from other domains", 1: "images and media load mostly from the same domain"}),
    "url_of_anchor": ("Abnormal content", "Where the page's links point",
        {-1: "most of the page's links point to other sites or nowhere", 0: "some of the page's links point to other sites or nowhere", 1: "the page's links mostly point to its own site"}),
    "links_in_tags": ("Abnormal content", "Scripts and meta links",
        {-1: "most scripts and meta links load from other domains", 0: "some scripts and meta links load from other domains", 1: "scripts and meta links load mostly from the same domain"}),
    "sfh": ("Abnormal content", "Where forms send data",
        {-1: "the form sends data nowhere (blank handler)", 0: "the form sends data to a different domain", 1: "the form sends data to the same domain"}),
    "submitting_to_email": ("Abnormal content", "Form sends data by email",
        {-1: "the form emails the entered data out", 1: "the form does not email the data"}),
    "abnormal_url": ("Abnormal content", "Site identity vs link",
        {-1: "the site's registered identity does not match the link", 1: "the site's identity matches the link"}),
    # --- HTML & JavaScript tricks ---
    "redirect": ("HTML & JavaScript", "Redirects",
        {0: "the page redirects at most once", 1: "the page redirects several times"}),
    "on_mouseover": ("HTML & JavaScript", "Fake status bar",
        {-1: "the page fakes the status bar when hovering over links", 1: "the status bar is not faked"}),
    "rightclick": ("HTML & JavaScript", "Right-click",
        {-1: "right-click is disabled", 1: "right-click works normally"}),
    "popupwindow": ("HTML & JavaScript", "Pop-up asking for data",
        {-1: "a pop-up window asks for personal data", 1: "no pop-up asks for data"}),
    "iframe": ("HTML & JavaScript", "Hidden frame",
        {-1: "the page uses an invisible frame", 1: "no hidden frame"}),
    # --- Domain reputation ---
    "age_of_domain": ("Domain reputation", "Domain age",
        {-1: "the domain is younger than 6 months", 1: "the domain is older than 6 months"}),
    "dnsrecord": ("Domain reputation", "DNS record",
        {-1: "no DNS record exists for the domain", 1: "a DNS record exists for the domain"}),
    "web_traffic": ("Domain reputation", "Web traffic",
        {-1: "there is no traffic data for the site", 0: "the site has low traffic", 1: "the site is popular (high traffic)"}),
    "page_rank": ("Domain reputation", "Page rank",
        {-1: "the page rank is very low", 1: "the page rank is healthy"}),
    "google_index": ("Domain reputation", "Indexed by Google",
        {-1: "the site is not indexed by Google", 1: "the site is indexed by Google"}),
    "links_pointing_to_page": ("Domain reputation", "Links from other sites",
        {-1: "no other sites link to this page", 0: "one or two other sites link to this page", 1: "many other sites link to this page"}),
    "statistical_report": ("Domain reputation", "Phishing report lists",
        {-1: "the host appears in phishing report lists", 1: "the host is not in phishing report lists"}),
}

GROUPS = ["Address bar", "Abnormal content", "HTML & JavaScript", "Domain reputation"]


def describe(feature, value):
    """Plain-language meaning of one feature value."""
    return FEATURE_INFO[feature][2][int(value)]


def expected_direction(feature, value):
    """+1 if this value is documented as phishing-like, -1 if legitimate-like, 0 if neutral/suspicious."""
    value = int(value)
    if feature == "redirect":
        return 1 if value == 1 else -1
    return {-1: 1, 1: -1}.get(value, 0)


def top_reasons(shap_row, x_row, features, n=5):
    """Return the n features that moved this site's score the most, as readable sentences.

    shap_row: SHAP values for one site (log-odds units, + pushes towards phishing)
    x_row:    the site's 30 feature values, in the same order as `features`

    A reason is flagged `counter_intuitive` when the model pushes against the value's
    documented meaning (e.g. a "phishing-like" value lowering the risk). Such pushes come
    from patterns in the 2012-2015 training data, not from security rules.
    """
    order = np.argsort(-np.abs(np.asarray(shap_row)))[:n]
    reasons = []
    for i in order:
        f = features[i]
        push = float(shap_row[i])
        effect = "raises the risk" if push > 0 else "lowers the risk"
        expected = expected_direction(f, x_row[i])
        counter = expected != 0 and np.sign(push) == -expected
        sentence = describe(f, x_row[i])
        text = f"{sentence[0].upper()}{sentence[1:]} → {effect}"
        if counter:
            text += " (⚠ counter-intuitive: a pattern in the training data, not a security rule)"
        reasons.append({"feature": f, "value": int(x_row[i]), "shap": push,
                        "counter_intuitive": bool(counter), "text": text})
    return reasons
