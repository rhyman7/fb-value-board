import re, unicodedata


def norm(name):
    s = unicodedata.normalize("NFKD", name or "").encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z ]", " ", s.replace("-", " ").replace("'", ""))
    words = [w for w in s.split() if w not in ("jr", "sr", "ii", "iii", "iv", "v")]
    lead = 0
    while lead < len(words) - 1 and len(words[lead]) == 1:
        lead += 1
    out = (["".join(words[:lead])] if lead > 1 else words[:lead]) + words[lead:]
    return " ".join(out)


