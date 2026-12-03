import numpy as np, json, sys
from transformers import Wav2Vec2Processor
proc=Wav2Vec2Processor.from_pretrained("TBOGamer22/wav2vec2-quran-phonetics"); V=proc.tokenizer.get_vocab(); BL=V["[PAD]"]
WORDS=[("أعوذ","aʿūdhu",0),("بالله","billāhi",0),("من","mina",0),("الشيطان","l-shayṭāni",0),("الرجيم","l-rajīmi",0),
("بِسْمِ","bis'mi",1),("اللَّهِ","l-lahi",1),("الرَّحْمَٰنِ","l-raḥmāni",1),("الرَّحِيمِ","l-raḥīmi",1),
("الْحَمْدُ","al-ḥamdu",2),("لِلَّهِ","lillahi",2),("رَبِّ","rabbi",2),("الْعَالَمِينَ","l-ʿālamīna",2),
("الرَّحْمَٰنِ","al-raḥmāni",3),("الرَّحِيمِ","l-raḥīmi",3),
("مَالِكِ","māliki",4),("يَوْمِ","yawmi",4),("الدِّينِ","l-dīni",4),
("إِيَّاكَ","iyyāka",5),("نَعْبُدُ","naʿbudu",5),("وَإِيَّاكَ","wa-iyyāka",5),("نَسْتَعِينُ","nastaʿīnu",5),
("اهْدِنَا","ih'dinā",6),("الصِّرَاطَ","l-ṣirāṭa",6),("الْمُسْتَقِيمَ","l-mus'taqīma",6),
("صِرَاطَ","ṣirāṭa",7),("الَّذِينَ","alladhīna",7),("أَنْعَمْتَ","anʿamta",7),("عَلَيْهِمْ","ʿalayhim",7),("غَيْرِ","ghayri",7),
("الْمَغْضُوبِ","l-maghḍūbi",7),("عَلَيْهِمْ","ʿalayhim",7),("وَلَا","walā",7),("الضَّالِّينَ","l-ḍālīna",7)]
def viterbi(lp,tok):
    T=len(lp); ext=[BL]
    for t in tok: ext+= [t,BL]
    S=len(ext); NEG=-1e9; D=np.full((T,S),NEG); B=np.zeros((T,S),dtype=np.int8)
    D[0,0]=lp[0,ext[0]]; D[0,1]=lp[0,ext[1]]
    for t in range(1,T):
        p0=D[t-1]; p1=np.concatenate([[NEG],p0[:-1]]); p2=np.concatenate([[NEG,NEG],p0[:-2]])
        ok2=np.array([s>=2 and ext[s]!=BL and ext[s]!=ext[s-2] for s in range(S)])
        p2=np.where(ok2,p2,NEG); st=np.stack([p0,p1,p2]); a=st.argmax(0)
        D[t]=st.max(0)+lp[t,ext]; B[t]=a
    s=S-1 if D[-1,S-1]>D[-1,S-2] else S-2; path=[0]*T
    for t in range(T-1,-1,-1):
        path[t]=s; s-=int(B[t,s])
    return ext,path
def run(lpfile):
    lp=np.load(lpfile); tok=[];own=[]
    for wi,(ar,tr,ay) in enumerate(WORDS):
        for ci,ch in enumerate(tr):
            if ch in V: tok.append(V[ch]); own.append((wi,ci,ch))
    ext,path=viterbi(lp,tok); fr=0.02
    segs={}
    for t,s in enumerate(path):
        if s%2==1:
            k=s//2; segs.setdefault(k,[t,t]); segs[k][1]=t
    # character spans: from first frame of char k to first frame of char k+1 (includes its sustained blanks)
    starts=[segs[k][0] for k in range(len(tok))]
    chars=[]
    for k,(wi,ci,ch) in enumerate(own):
        st=starts[k]; en=starts[k+1] if k+1<len(tok) else segs[k][1]+1
        if k+1<len(tok) and own[k+1][0]!=wi: en=min(en,segs[k][1]+1+10)
        chars.append(dict(w=wi,ch=ch,start=round(st*fr,3),end=round(en*fr,3),ms=round((en-st)*fr*1000)))
    return chars
if __name__=="__main__":
    chars=run(sys.argv[1]); json.dump(chars,open(sys.argv[2],"w"),ensure_ascii=False)
    for wi,(ar,tr,ay) in enumerate(WORDS):
        cs=[c for c in chars if c["w"]==wi]
        print(f"{ar:<14} {cs[0]['start']:6.2f}-{cs[-1]['end']:6.2f}  "+" ".join(f"{c['ch']}:{c['ms']}" for c in cs))
