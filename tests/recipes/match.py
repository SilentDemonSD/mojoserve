import sys,json,time,urllib.request as u
from engine import *
port,path,recipe=sys.argv[1:4]
def post(p,d):return json.load(u.urlopen(u.Request(f"http://127.0.0.1:{port}/{p}",json.dumps(d).encode(),{"Content-Type":"application/json"}),timeout=100))
r=Recipe(recipe,Steps(File(path)));good=total=0
for q in ["Write a short summary of how rivers shape the land around them.","The meeting started at nine. Anna presented the budget, Tom asked about travel costs, and they agreed to cut them by ten percent. Summary:","def fibonacci(n):"]:
    p=post("tokenize",{"content":q})["tokens"];o=post("completion",{"prompt":p,"n_predict":48,"temperature":0,"return_tokens":True,"cache_prompt":False});g=o["tokens"];b=time.time();w=r.run(p+g)[len(p)-1:-1];s=sum(int(a==c) for a,c in zip(w,g));good+=s;total+=len(g);print(f"{s}/{len(g)} same next words, {time.time()-b:.0f}s | {o['content'][:60]!r}",flush=True)
print("TOTAL",good,"of",total)
