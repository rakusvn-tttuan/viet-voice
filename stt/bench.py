"""bench.py <engine> [testset_dir]  -> results/<engine>.json + results/<engine>.tsv (RTF, WER, RAM)"""
import sys, os, time, json, re, threading, unicodedata
import psutil, soundfile as sf, jiwer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engines
eng = sys.argv[1]
ts = sys.argv[2] if len(sys.argv) > 2 else "/home/tuan/workspace/viet-voice/stt-testset"
def norm(s):
    s = unicodedata.normalize("NFC", s).lower()
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()
proc = psutil.Process(); peak = [proc.memory_info().rss]; stop = False; load = []
NC = psutil.cpu_count()
def sampler():
    i = 0
    while not stop:
        peak[0] = max(peak[0], proc.memory_info().rss); time.sleep(0.05); i += 1
        if i % 20 == 0: load.append(psutil.cpu_percent(None))
threading.Thread(target=sampler, daemon=True).start()
rss0 = proc.memory_info().rss
t = time.time(); fn = engines.load(eng); load_s = time.time() - t
rows = [l.rstrip("\n").split("\t", 1) for l in open(ts + "/refs.tsv", encoding="utf8") if l.strip()]
fn(f"{ts}/{rows[0][0]}")  # warm-up
refs, hyps, tt, ta, out = [], [], 0.0, 0.0, []
for f, ref in rows:
    p = f"{ts}/{f}"; d = sf.info(p).duration
    t = time.time(); h = fn(p); e = time.time() - t
    tt += e; ta += d; refs.append(norm(ref)); hyps.append(norm(h))
    out.append((f, round(d, 2), round(e, 3), jiwer.wer(norm(ref), norm(h)), h))
stop = True
res = dict(engine=eng, threads=engines.THREADS, load_s=round(load_s, 2), rtf=round(tt / ta, 4),
           wer=round(jiwer.wer(refs, hyps) * 100, 2), cer=round(jiwer.cer(refs, hyps) * 100, 2),
           n=len(rows), audio_s=round(ta, 1), proc_s=round(tt, 1),
           ram_peak_mb=round(peak[0] / 2**20), ram_delta_mb=round((peak[0] - rss0) / 2**20),
           sys_cpu_pct_avg=round(sum(load) / max(1, len(load))), mem_used_pct=psutil.virtual_memory().percent)
os.makedirs("results", exist_ok=True)
json.dump(res, open(f"results/{eng}.json", "w"), indent=1)
with open(f"results/{eng}.tsv", "w", encoding="utf8") as w:
    for r in out: w.write("\t".join(map(str, (r[0], r[1], r[2], round(r[3], 3), r[4]))) + "\n")
print(json.dumps(res))
