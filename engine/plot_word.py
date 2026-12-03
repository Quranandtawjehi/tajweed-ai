import json,sys,numpy as np,librosa,matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import arabic_reshaper
from bidi.algorithm import get_display
A=lambda s:get_display(arabic_reshaper.reshape(s))
plt.rcParams["font.family"]="DejaVu Sans"
audio,phj,word,out=sys.argv[1:5]
ph=[p for p in json.load(open(phj))["phones"] if p["word"]==word]
ayah=ph[-1]["ayah"]; ph=[p for p in ph if p["ayah"]==ayah]
t0,t1=ph[0]["start"]-0.15,ph[-1]["end"]+0.15
y,sr=librosa.load(audio,sr=16000,offset=t0,duration=t1-t0)
S=librosa.amplitude_to_db(np.abs(librosa.stft(y,n_fft=512,hop_length=80)),ref=np.max)
e=20*np.log10(librosa.feature.rms(y=y,hop_length=80,frame_length=400)[0]+1e-6)
fig,ax=plt.subplots(2,1,figsize=(10.8,7.2),dpi=100,sharex=True,gridspec_kw={"height_ratios":[3,1.3]})
ext=[t0,t1,0,8000]; ax[0].imshow(S,origin="lower",aspect="auto",extent=ext,cmap="magma",vmin=-70)
ax[0].set_ylim(0,6000); ax[0].set_ylabel("Hz")
tt=t0+np.arange(len(e))*80/16000; ax[1].plot(tt,e,color="#e2b84a"); ax[1].set_ylabel("dB")
names={"aa":"ا","ii":"ي","uu":"و","dˤdˤ":"ضّ","ll":"لّ","n":"ن","m":"م","dˤ":"ض","l":"ل"}
for p in ph:
    for a in ax: a.axvline(p["start"],color="cyan",lw=1)
    mid=(p["start"]+p["end"])/2; lab=names.get(p["phone"],p["phone"])
    txt=f'{A(lab)}\n{p["ms"]} ms'
    ax[0].text(mid,5300,txt,color="white",ha="center",va="top",fontsize=13,fontweight="bold")
ax[1].set_xlabel("s"); fig.suptitle(A(f"الحصري مرتّل: {word}"),fontsize=16)
plt.tight_layout(); plt.savefig(out); print(out)
