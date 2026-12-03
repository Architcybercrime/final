import asyncio, os, numpy as np, soundfile as sf, edge_tts
from scipy.signal import resample_poly

OUT = r"C:\tts_data"
WORDS = {"start":"start","halt":"halt","pause":"pause","resume":"resume",
         "faster":"faster","slower":"slower","confirm":"confirm",
         "cancel":"cancel","hey_machina":"Hey Machina"}
VOICES = ["en-IN-NeerjaNeural","en-IN-PrabhatNeural","en-US-GuyNeural",
          "en-US-JennyNeural","en-GB-RyanNeural","en-GB-SoniaNeural",
          "en-AU-WilliamNeural","en-AU-NatashaNeural"]
RATES = ["-10%","+0%","+15%"]
PITCH = ["-2Hz","+0Hz","+3Hz"]

def fix(src, dst):
    x, sr = sf.read(src)
    if x.ndim > 1: x = x.mean(1)
    x = resample_poly(x, 16000, sr).astype("float32")
    idx = np.where(np.abs(x) > 0.02 * max(np.abs(x).max(), 1e-6))[0]
    if len(idx): x = x[idx[0]:idx[-1] + 1]
    x = x[:16000]
    pad = 16000 - len(x)
    x = np.pad(x, (pad // 2, pad - pad // 2))
    sf.write(dst, x, 16000, subtype="PCM_16")

async def main():
    for v in VOICES:
        for label, text in WORDS.items():
            d = os.path.join(OUT, "tts_" + v, label); os.makedirs(d, exist_ok=True)
            k = 0
            for r in RATES:
                for p in PITCH:
                    mp3 = os.path.join(d, f"{k}.mp3")
                    try:
                        await edge_tts.Communicate(text, v, rate=r, pitch=p).save(mp3)
                        fix(mp3, mp3.replace(".mp3", ".wav")); os.remove(mp3); k += 1
                    except Exception as e:
                        print("skip", v, label, r, p, e)
        print("done voice", v, flush=True)

asyncio.run(main())
