import os, glob, shutil

RAW = r"data\raw"

# TTS -> speaker "tts"
n = 0
for f in sorted(glob.glob(r"C:\tts_data\*\*\*.wav")):
    label = os.path.basename(os.path.dirname(f))
    d = os.path.join(RAW, label)
    os.makedirs(d, exist_ok=True)
    n += 1
    shutil.copy(f, os.path.join(d, f"tts_{n:05d}.wav"))
print("tts clips:", n)

# Speech Commands unknown -> speaker "sc"
d = os.path.join(RAW, "_unknown")
os.makedirs(d, exist_ok=True)
m = 0
for f in sorted(glob.glob(r"D:\kws_data\sc\*\unknown\*.wav")):
    m += 1
    shutil.copy(f, os.path.join(d, f"sc_{m:05d}.wav"))
print("sc unknown clips:", m)

# Speech Commands lambi noise files -> _noise
d = os.path.join(RAW, "_noise")
os.makedirs(d, exist_ok=True)
k = 0
for f in sorted(glob.glob(r"D:\kws_data\sc_raw\_background_noise_\*.wav")):
    k += 1
    shutil.copy(f, os.path.join(d, f"sc_noise_{k}.wav"))
print("sc noise files:", k)