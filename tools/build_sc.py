import tarfile, urllib.request, os, random, wave, shutil

BASE = r"D:\kws_data"
URL = "http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz"
TAR = BASE + r"\sc.tar.gz"
RAW = BASE + r"\sc_raw"
OUT = BASE + r"\sc"
PER_WORD_TRAIN, PER_WORD_TEST = 40, 15
random.seed(42)
os.makedirs(BASE, exist_ok=True)

# 1. download (skip agar file pehle se hai)
if not os.path.exists(TAR) and not os.path.exists(RAW):
    print("downloading...", flush=True)
    urllib.request.urlretrieve(URL, TAR)

# 2. extract (skip agar ho chuka hai)
if not os.path.exists(RAW):
    print("extracting...", flush=True)
    with tarfile.open(TAR) as t:
        t.extractall(RAW)

# 3. unknown clips
test_set = set(open(RAW + r"\testing_list.txt").read().split())
val_set = set(open(RAW + r"\validation_list.txt").read().split())
words = [d for d in os.listdir(RAW)
         if os.path.isdir(os.path.join(RAW, d)) and not d.startswith("_")]

def put(src, spk, label, name):
    dst = os.path.join(OUT, spk, label)
    os.makedirs(dst, exist_ok=True)
    shutil.copy(src, os.path.join(dst, name))

for w in words:
    files = [f"{w}/{f}" for f in os.listdir(os.path.join(RAW, w))]
    te = [f for f in files if f in test_set]
    tr = [f for f in files if f not in test_set and f not in val_set]
    for f in random.sample(tr, min(PER_WORD_TRAIN, len(tr))):
        put(os.path.join(RAW, f), "sc_train", "unknown", f.replace("/", "_"))
    for f in random.sample(te, min(PER_WORD_TEST, len(te))):
        put(os.path.join(RAW, f), "sc_test", "unknown", f.replace("/", "_"))
print("unknown done", flush=True)