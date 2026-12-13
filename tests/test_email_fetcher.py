"""Tests for link extraction from newsletter emails."""

import base64
import json

from newsradar.email_fetcher import _extract_links


def _substack_redirect(target: str) -> str:
    """Build a link in Substack's redirect form: the target sits base64-encoded in the path."""
    payload = json.dumps({"e": target, "p": 227268593, "s": 54309}).encode()
    encoded = base64.urlsafe_b64encode(payload).decode().rstrip("=")
    return f"https://substack.com/redirect/2/{encoded}.FGFsyCbYv_LY32vDliyWVUP7N0f3xE6ImaB-M-3BY_I?"


def test_skips_substack_redirect_to_email_settings():
    # TheSequence's footer link on 2026-12-01 led to an email-settings page that
    # reached five AI and five Robotics digests as "Your subscription - TheSequence".
    link = _substack_redirect("https://thesequence.substack.com/action/disable_email?token=abc")
    assert _extract_links(f"Manage your email {link}") == []


def test_skips_substack_redirect_to_unsubscribe():
    link = _substack_redirect("https://thesequence.substack.com/unsubscribe?token=abc")
    assert _extract_links(link) == []


def test_keeps_substack_redirect_to_a_post():
    link = _substack_redirect("https://thesequence.substack.com/p/the-sequence-knowledge-983")
    assert _extract_links(link) == [link]


def test_keeps_substack_redirect_whose_payload_does_not_decode():
    link = "https://substack.com/redirect/2/not-base64!!.sig"
    assert _extract_links(link) == [link]


def test_skips_disable_email_link_on_a_custom_domain():
    assert _extract_links("https://news.example.com/action/disable_email?token=abc") == []
