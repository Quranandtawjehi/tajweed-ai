"""Cut a full-surah reference recording into ayat (by pauses) and build its profile."""
import sys, json, os
import numpy as np, librosa, soundfile as sf
import tajweed as tj

def speech_chunks(y, min_pause=0.6):
    e = 20*np.log10(librosa.feature.rms(y=y, hop_length=160, frame_length=640)[0]+1e-6)
    thr = np.percentile(e, 95) - 28
    on = e > thr; t = np.arange(len(e))*0.01
    chunks=[]; s=None; last=None
    for i,v in enumerate(on):
        if v:
            if s is None: s=i
            last=i
        elif s is not None and (i-last)*0.01>=min_pause:
            chunks.append((t[s],t[last])); s=None
    if s is not None: chunks.append((t[s],t[last]))
    return [c for c in chunks if c[1]-c[0]>0.8]

def build(path, name, outdir):
    y = tj.load(path)
    ch = speech_chunks(y)
    print(name, "chunks:", [(round(a,1),round(b,1)) for a,b in ch])
    assert len(ch)==len(tj.AYAT), f"expected {len(tj.AYAT)} chunks, got {len(ch)}"
    os.makedirs(outdir, exist_ok=True)
    prof={"name":name,"ayat":[]}
    for ai,(a,b) in enumerate(ch):
        clip=y[int(max(0,a-0.25)*tj.SR):int((b+0.4)*tj.SR)]
        sf.write(f"{outdir}/{name}_{ai}.wav", clip, tj.SR)
        sounds,h=tj.analyze_ayah(tj.load(f"{outdir}/{name}_{ai}.wav"), ai)
        prof["ayat"].append({"harakah_ms":round(h*1000,1),"sounds":sounds})
        print(" ayah",ai,"h=",round(h*1000),"ms")
    json.dump(prof, open(f"{outdir}/{name}_profile.json","w"), ensure_ascii=False, indent=1)

if __name__=="__main__":
    build(sys.argv[1], sys.argv[2], sys.argv[3])
