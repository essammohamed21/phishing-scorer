"""Shared feature definitions and preprocessing for the phishing scorer.

Kept in a .py file (not only in a notebook) so every notebook and the
Streamlit app use exactly the same feature list and preprocessing, and so a
saved model pipeline can be loaded again later.
"""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

TARGET = "is_phishing"

# All 30 input features, in the order the model expects them
FEATURES = [
    "having_ip_address", "url_length", "shortining_service", "having_at_symbol",
    "double_slash_redirecting", "prefix_suffix", "having_sub_domain", "sslfinal_state",
    "domain_registration_length", "favicon", "port", "https_token", "request_url",
    "url_of_anchor", "links_in_tags", "sfh", "submitting_to_email", "abnormal_url",
    "redirect", "on_mouseover", "rightclick", "popupwindow", "iframe", "age_of_domain",
    "dnsrecord", "web_traffic", "page_rank", "google_index", "links_pointing_to_page",
    "statistical_report",
]

# Features with three values (-1 phishing-like, 0 suspicious, 1 legitimate-like)
TERNARY = [
    "url_length", "having_sub_domain", "sslfinal_state", "url_of_anchor",
    "links_in_tags", "sfh", "web_traffic", "links_pointing_to_page",
]
# Features with two values (-1/1, or 0/1 for redirect)
BINARY = [f for f in FEATURES if f not in TERNARY]

COUNT_FEATURES = ["n_phishing_signs", "n_suspicious_signs"]


def add_sign_counts(X: pd.DataFrame) -> pd.DataFrame:
    """Add how many phishing-like and suspicious signs each site has.

    `redirect` is coded 0/1 (1 = many redirects = risky), so it is counted separately.
    Uses only each row's own values, so it cannot leak information between rows.
    Tested in Phase 4 and NOT kept in the final preprocessing (no improvement).
    """
    X = X.copy()
    others = X.drop(columns="redirect")
    X["n_phishing_signs"] = (others == -1).sum(axis=1) + (X["redirect"] == 1).astype(int)
    X["n_suspicious_signs"] = (others == 0).sum(axis=1)
    return X


def make_linear_preprocessor() -> ColumnTransformer:
    """For Logistic Regression: one-hot encode the 3-value features (codes are not a scale),
    keep the 2-value features as they are."""
    return ColumnTransformer([
        ("ternary_onehot", OneHotEncoder(handle_unknown="ignore"), TERNARY),
        ("binary", "passthrough", BINARY),
    ])


def make_tree_preprocessor() -> ColumnTransformer:
    """For tree models (Random Forest, XGBoost): use the codes as they are,
    in a fixed column order."""
    return ColumnTransformer([("all", "passthrough", FEATURES)])
