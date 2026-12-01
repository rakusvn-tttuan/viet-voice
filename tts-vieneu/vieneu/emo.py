import time, numpy as np
from vieneu import Vieneu
tts=Vieneu(precision="fp32"); 
def run(n,t,**k):
    s=time.time(); a=np.asarray(tts.infer(t,**k)); el=time.time()-s; tts.save(a,f"out/{n}.wav"); print(n,round(el,2),round(len(a)/48000,2),flush=True)
run("clone2","Đây là giọng được nhân bản tức thì từ một đoạn mẫu ngắn.",ref_audio="out/voice-Mai_Anh.wav")
base="Nghe hay quá đi. Mà thôi, để mình nói tiếp. Việc này mệt thật."
run("emo-none",base,voice="Hải Đăng")
run("emo-cuoi","Nghe hay quá đi [cười]. Mà thôi, để mình nói tiếp. Việc này mệt thật.",voice="Hải Đăng")
run("emo-thở_dài","Nghe hay quá đi. Mà thôi, để mình nói tiếp. Việc này mệt thật [thở dài].",voice="Hải Đăng")
run("emo-all","Nghe hay quá đi [cười]. Mà thôi, để mình nói tiếp [hắng giọng]. Việc này mệt thật [thở dài].",voice="Hải Đăng")
