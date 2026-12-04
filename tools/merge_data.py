import os, shutil, random, collections
random.seed(1)

OUT = r"D:\kws"
LABELS = {"start", "halt", "pause", "resume", "faster", "slower", "confirm",
          "cancel", "hey_machina", "noise", "unknown"}
TEST_SPEAKERS = {"kushagra"}      # yeh real speaker sirf test mein jayega
CAP = {"unknown": 1200, "noise": 500}


def norm(l):
    l = l.lower().strip().lstrip("_").replace(" ", "_").replace("-", "_")
    return {"silence": "noise", "background": "noise", "heymachina": "hey_machina",
            "stop": "unknown", "go": "unknown", "machine": None, "hey": None}.get(l, l)


cnt = collections.Counter()


def add(src, split, label, tag):
    d = os.path.join(OUT, split, label)
    os.makedirs(d, exist_ok=True)
    shutil.copy(src, os.path.join(d, f"{tag}_{os.path.basename(src)}"))
    cnt[(split, label)] += 1


def real(folder, is_raw):
    if not os.path.isdir(folder):
        print("not found:", folder)
        return
    for lab in os.listdir(folder):
        lp = os.path.join(folder, lab)
        if not os.path.isdir(lp):
            continue
        L = norm(lab)
        if L not in LABELS:
            print("skip label:", lab)
            continue
        for f in os.listdir(lp):
            if not f.lower().endswith(".wav"):
                continue
            s = f.split("_")[0].lower()
            if s in TEST_SPEAKERS:
                if is_raw:
                    add(os.path.join(lp, f), "test", L, "real")
            else:
                add(os.path.join(lp, f), "train", L, "real")


def extra(root, tag, split_fn):
    if not os.path.isdir(root):
        print("not found, skipping:", root)
        return
    for spk in sorted(os.listdir(root)):
        sp = os.path.join(root, spk)
        if not os.path.isdir(sp):
            continue
        for lab in os.listdir(sp):
            lp = os.path.join(sp, lab)
            if not os.path.isdir(lp):
                continue
            L = norm(lab)
            if L not in LABELS:
                continue
            files = [f for f in os.listdir(lp) if f.lower().endswith(".wav")]
            if L in CAP:
                random.shuffle(files)
                files = files[:CAP[L]]
            for f in files:
                add(os.path.join(lp, f), split_fn(spk), L, tag + spk)


real(r"data\raw", True)
real(r"data\augmented", False)
extra(r"C:\tts_data", "tts_", lambda s: "train")
extra(r"D:\kws_data\sc", "sc_", lambda s: "test" if s == "sc_test" else "train")

for k in sorted(cnt):
    print(k, cnt[k])