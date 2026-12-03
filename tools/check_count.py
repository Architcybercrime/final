import json, os

P = "metadata.json"
WORDS = ["start","halt","pause","resume","faster","slower","confirm","cancel","stop","hey","machine"]

if os.path.isdir(P):
    files = [os.path.join(r, f) for r, _, fs in os.walk(P) for f in fs]
    print("Files inside:", files[:10])
    js = [f for f in files if f.lower().endswith(".json")]
    en = [f for f in js if os.path.basename(f).lower().startswith("en")]
    P = (en or js)[0]
print("Loading:", P)
data = json.load(open(P, encoding="utf-8"))
print("Top keys:", list(data.keys())[:10] if isinstance(data, dict) else type(data))

def find_words(o, depth=0):
    # find the dict that maps word -> clips (contains common words like "the"/"and")
    if isinstance(o, dict):
        if "the" in o or "and" in o or "stop" in o:
            return o
        for v in o.values():
            r = find_words(v, depth + 1) if depth < 4 else None
            if r: return r
    return None

root = data.get("en", data) if isinstance(data, dict) else data
m = find_words(root)
if m is None:
    print("Word map not found. Keys of en:", list(root.keys())[:20] if isinstance(root, dict) else "")
else:
    for w in WORDS:
        v = m.get(w)
        n = v if isinstance(v, int) else (len(v) if v is not None else 0)
        print(f"{w:10s} {n}")