"""Cached remote references plus an offline fallback suitable for HTML onerror."""
from html import escape
from urllib.parse import quote


def monogram(name):
    initials = "".join(word[0] for word in name.split()[:2]).upper() or "?"
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 80 80">'
           '<rect width="80" height="80" rx="16" fill="#12264a"/>'
           '<text x="40" y="49" text-anchor="middle" font-family="sans-serif" '
           f'font-size="28" fill="#def">{escape(initials)}</text></svg>')
    return "data:image/svg+xml," + quote(svg, safe="")
