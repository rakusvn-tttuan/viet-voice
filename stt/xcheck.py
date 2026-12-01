"""xcheck.py <engine> <wav>... : kiểm tra chéo TTS->STT. File sN-*.wav so với câu chuẩn N trong brief. Ghi results/xcheck-<engine>.tsv"""
import sys, os, re, time, unicodedata, jiwer, soundfile as sf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engines
REF = {"1": "Chào bạn, Claude đã hoàn thành công việc. Mời bạn kiểm tra kết quả.",
       "2": "Hôm nay chỉ số VN-Index tăng 12,5 điểm, thanh khoản đạt hơn 20 nghìn tỷ đồng.",
       "3": "Tôi vừa chạy xong bản build, có ba test bị lỗi trong module thanh toán, bạn xem giúp nhé."}
def norm(s):
    s = unicodedata.normalize("NFC", s).lower(); s = re.sub(r"[^\w\s]", " ", s); return re.sub(r"\s+", " ", s).strip()
eng = sys.argv[1]; fn = engines.load(eng); os.makedirs("results", exist_ok=True)
with open(f"results/xcheck-{eng}.tsv", "w", encoding="utf8") as w:
    for p in sys.argv[2:]:
        k = re.match(r"s(\d)", os.path.basename(p)).group(1)
        t = time.time(); h = fn(p); e = time.time() - t
        wer = jiwer.wer(norm(REF[k]), norm(h)) * 100
        line = "\t".join([p.replace("\\", "/").split("viet-voice/")[-1], f"{sf.info(p).duration:.1f}s", f"{e:.2f}s", f"{wer:.0f}", h])
        print(line); w.write(line + "\n")
