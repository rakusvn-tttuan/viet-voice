import csv,tarfile,sys,shutil,os
rows=list(csv.reader(open('test.tsv',encoding='utf8'),delimiter='\t'))
seen={};pick=[]
for r in rows:
    sid,fn,raw=r[0],r[1],r[2]; n=[x for x in r[3:] if x.isdigit()][-1]
    dur=int(n)/16000
    if sid in seen: continue
    if 4<=dur<=14: seen[sid]=1;pick.append((fn,raw,dur))
import random;random.seed(7);random.shuffle(pick);pick=pick[:15]
names={p[0] for p in pick}
os.makedirs('..',exist_ok=True)
t=tarfile.open('test.tar.gz')
got={}
for m in t:
    b=os.path.basename(m.name)
    if b in names:
        got[b]=1
        open('../'+b,'wb').write(t.extractfile(m).read())
        if len(got)==len(names):break
with open('../refs.tsv','w',encoding='utf8') as f:
    for fn,raw,d in pick:
        if fn in got: f.write(f"{fn}\t{raw}\n")
print(len(got))
