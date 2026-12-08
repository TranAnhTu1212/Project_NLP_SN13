import base64

from config import GROUP_ID


def get_numeric_post_id(uzpf_id: str):
    try:
        s = uzpf_id
        pad = 4 - len(s) % 4
        if pad != 4:
            s += "=" * pad
        decoded = base64.b64decode(s).decode("utf-8", errors="ignore")
        parts = decoded.split(":")
        for p in reversed(parts):
            if p.isdigit() and len(p) >= 10:
                return p
    except:
        pass
    return None


def make_url(post_id):
    numeric = get_numeric_post_id(post_id)
    if numeric is None:
        return None
    return f"https://www.facebook.com/groups/{GROUP_ID}/posts/{numeric}/"

