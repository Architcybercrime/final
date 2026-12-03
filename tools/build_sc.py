import tarfile, urllib.request, os, random, wave, shutil
URL = "http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz"
RAW, OUT = r"C:\sc_raw", r"C:\sc_data"
PER_WORD_TRAIN, PER_WORD_TEST = 40, 15      # kam rakha, taaki unknown dominate na kare
random.seed(42)

if not os.path.exists(RAW):
    os.makedirs(r"C:\sc_data", exist_ok=True)
    urllib.request.urlretrieve(URL, r"C:\sc_data\sc.tar.gz")
    tarfile.open(r"C:\sc_data\sc.tar.gz").extractall(RAW)

test_set = set(open(f"{RAW}/testing_list.txt").read().split())
val_set  = set(open(f"{RAW}/validation_list.txt").read().split())
words = [d for d in os.listdir(RAW) if os.path.isdir(f"{RAW}/{d}") and not d.startswith("_")]

def put(src, spk, label, name):
    dst = f"{OUT}/{spk}/{label}"; os.makedirs(dst, exist_ok=True)
    shutil.copy(src, f"{dst}/{name}")

for w in words:
    files = [f"{w}/{f}" for f in os.listdir(f"{RAW}/{w}")]
    te = [f for f in files if f in test_set]
    tr = [f for f in files if f not in test_set and f not in val_set]
    for f in random.sample(tr, min(PER_WORD_TRAIN, len(tr))):
        put(f"{RAW}/{f}", "sc_train", "unknown", f.replace("/", "_"))
    for f in random.sample(te, min(PER_WORD_TEST, len(te))):
        put(f"{RAW}/{f}", "sc_test", "unknown", f.replace("/", "_"))

ND = f"{RAW}/_background_noise_"
for f in [x for x in os.listdir(ND) if x.endswith(".wav")]:
    with wave.open(f"{ND}/{f}") as w:
        sr, n, ch, sw = w.getframerate(), w.getnframes(), w.getnchannels(), w.getsampwidth()
        data = w.readframes(n)
    step = sr * ch * sw
    chunks = [data[i:i+step] for i in range(0, len(data) - step, step)]
    cut = int(len(chunks) * 0.8)
    for i, c in enumerate(chunks):
        spk = "sc_train" if i < cut else "sc_test"
        d = f"{OUT}/{spk}/noise"; os.makedirs(d, exist_ok=True)
        with wave.open(f"{d}/{f[:-4]}_{i}.wav", "wb") as o:
            o.setnchannels(ch); o.setsampwidth(sw); o.setframerate(sr); o.writeframes(c)
print("done")