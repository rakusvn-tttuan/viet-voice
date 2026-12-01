"""Tải model trên Windows (container bị SSL inspection chặn HF/nghitts.app), đặt đúng bố cục cache của container."""
import os, sys, hashlib, urllib.parse, urllib.request, pathlib
D = pathlib.Path(__file__).parent / "data"
from huggingface_hub import snapshot_download
def hf(cache, repo, rev, pats):
    os.environ["HF_HOME"] = str((D/cache).resolve())
    import huggingface_hub.constants as c
    p = snapshot_download(repo, revision=rev, allow_patterns=pats, cache_dir=str((D/cache/"hub").resolve()))
    print("HF", repo, p, flush=True)
hf("a-cache","hynt/Zipformer-30M-RNNT-6000h","ad6f873b5f5b6ed083821253a88d81afed2505c4",["encoder-epoch-20-avg-10.int8.onnx","decoder-epoch-20-avg-10.int8.onnx","joiner-epoch-20-avg-10.int8.onnx","bpe.model"])
hf("b-cache","g-group-ai-lab/gipformer1.5-68M-rnnt","dd9227dcd8705c13f33bdbe59728d546ab94480f",["encoder.int8.onnx","decoder.int8.onnx","joiner.int8.onnx","bpe.model"])
nghi = {
 "ngoc-huyen-moi":("Ngọc Huyền (mới)","88bc21477831dd99759cff164f0ab270e258faf435d01741f0211ff8620255e2"),
 "duy-onyx-moi":("Duy Onyx (mới)","b4ebfc949c3330cf3d44520133cb1ba3460bb4218ff5286e28ba10fcfa898ac8"),
 "thanh-phuong-viettel":("Thanh Phương Viettel","f7d806e82e785729caf950893c2caa19a94ca79acfa1cd0deb2fc654cd61df68")}
JS="971f57f8d504223fee5b40d664f503cf769baf7db21f7d2ae0554a75d07de2f8"
for vid,(name,sha) in nghi.items():
    d = D/"a-cache"/"nghitts"/vid; d.mkdir(parents=True, exist_ok=True)
    for rn,ln,h in ((name+".onnx","model.onnx",sha),(name+".onnx.json","model.onnx.json",JS)):
        dst=d/ln
        if dst.exists() and hashlib.sha256(dst.read_bytes()).hexdigest()==h: continue
        url="https://nghitts.app/api/model/"+urllib.parse.quote(rn,safe="")
        import subprocess
        data=subprocess.run(["curl","-sSfL","--ssl-revoke-best-effort",url],check=True,capture_output=True).stdout
        assert hashlib.sha256(data).hexdigest()==h, ("sha mismatch",vid,ln)
        dst.write_bytes(data); print("NGHI",vid,ln,len(data),flush=True)
hf("b-cache","zeroweight-ai/ZeroTTS-GGUF","92ca8651645d4733df56620b3aadc768a76f7c46",["config.json","tokenizer.json","null_voice_emb.npy","gguf/zerotts-q8_0.gguf","onnx/codec/*","voices/*"])
print("DONE")
