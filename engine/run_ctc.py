import torch, librosa, numpy as np, json, sys
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC
M="TBOGamer22/wav2vec2-quran-phonetics"
proc=Wav2Vec2Processor.from_pretrained(M); model=Wav2Vec2ForCTC.from_pretrained(M).eval()
audio,_=librosa.load(sys.argv[1],sr=16000,mono=True)
with torch.inference_mode():
    logits=model(proc(audio,sampling_rate=16000,return_tensors="pt").input_values).logits[0]
lp=torch.log_softmax(logits,-1).numpy(); np.save(sys.argv[2],lp)
ids=lp.argmax(-1); vocab={v:k for k,v in proc.tokenizer.get_vocab().items()}
frame=len(audio)/16000/len(ids)
print("frame_ms",round(frame*1000,2),"frames",len(ids)); print(json.dumps(proc.tokenizer.get_vocab(),ensure_ascii=False))
out=[];prev=-1
for i,t in enumerate(ids):
    if t!=prev and vocab[t] not in ("[PAD]",): out.append((round(i*frame,2),vocab[t]))
    prev=t
print("".join(c for _,c in out))
print(out[:60])
