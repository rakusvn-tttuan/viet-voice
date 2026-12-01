import os, sys, time, json, numpy as np
from vieneu import Vieneu
tts = Vieneu(precision="int8" if len(sys.argv)>1 and sys.argv[1]=="int8" else "fp32")
SR=48000; res=[]
def run(name, text, **k):
    t=time.time(); a=np.asarray(tts.infer(text, **k)); el=time.time()-t
    tts.save(a, f"out/{name}.wav"); d=len(a)/SR
    r=dict(name=name, synth_s=round(el,2), audio_s=round(d,2), rtf=round(el/d,3)); print(r, flush=True); res.append(r)
T="Chào bạn, Claude đã hoàn thành công việc. Mời bạn kiểm tra kết quả."
run("warm", T)
for v in ["Mai Anh","Hải Đăng","Thùy Dung"]:
    run("voice-"+v.replace(" ","_"), T, voice=v)
# clone: use another voice's clip as reference (trim to <=8s handled by lib)
run("clone-from-MaiAnh", "Đây là giọng được nhân bản tức thì từ một đoạn mẫu ngắn.", ref_audio="out/voice-Mai_Anh.wav")
run("emotion", "Nghe hay quá đi [cười]. Mà thôi, để mình nói tiếp [hắng giờng]. Việc này mệt thật [thở dài].".replace("giờng","giọng"), voice="Hải Đăng")
run("emotion-hang", "Xin phép [hắng giọng] mình báo cáo kết quả build hôm nay.", voice="Mai Anh")
json.dump(res, open("out/demo-results.json","w",encoding="utf-8"), ensure_ascii=False, indent=1)
