#!/usr/bin/env python3
"""Coder390 质量基线：可执行单测判分的代码题 + 有标准答案的推理题。"""
import json, os, re, subprocess, sys, textwrap, time, urllib.request

PROBLEMS = [
    {"id":"lru","prompt":"用 Python 实现一个 LRU 缓存类 LRUCache，方法 get(key)->int 和 put(key,value)->None，容量 capacity。get 不存在返回 -1。只输出代码，不要解释。",
     "code":'''
c=LRUCache(2); c.put(1,1); c.put(2,2); assert c.get(1)==1; c.put(3,3); assert c.get(2)==-1; c.put(4,4); assert c.get(1)==-1; assert c.get(3)==3; assert c.get(4)==4
'''},
    {"id":"rotate_search","prompt":"用 Python 实现 search(nums, target)，在旋转过的升序数组里查找目标，返回下标，不存在返回 -1。要求 O(log n)。只输出代码。",
     "code":'''
assert search([4,5,6,7,0,1,2],0)==4
assert search([4,5,6,7,0,1,2],3)==-1
assert search([1],0)==-1
assert search([1,3],3)==1
'''},
    {"id":"merge_intervals","prompt":"用 Python 实现 merge(intervals)，合并所有重叠区间，返回合并后的列表（按起点排序）。只输出代码。",
     "code":'''
assert merge([[1,3],[2,6],[8,10],[15,18]])==[[1,6],[8,10],[15,18]]
assert merge([[1,4],[4,5]])==[[1,5]]
assert merge([])==[]
'''},
    {"id":"topk","prompt":"用 Python 实现 top_k(nums, k)，返回出现频率最高的 k 个元素（频率相同按元素值升序）。只输出代码。",
     "code":'''
assert top_k([1,1,1,2,2,3],2)==[1,2]
assert top_k([1],1)==[1]
assert top_k([4,4,4,2,2,3],2)==[4,2]
'''},
    {"id":"valid_parens","prompt":"用 Python 实现 is_valid(s)，判断只含 ()[]{} 的字符串是否括号匹配。只输出代码。",
     "code":'''
assert is_valid("()[]{}")==True
assert is_valid("(]")==False
assert is_valid("([)]")==False
assert is_valid("{[]}")==True
'''},
    {"id":"word_ladder_len","prompt":"用 Python 实现 ladder_length(begin, end, word_list)，返回从 begin 到 end 的最短转换序列长度（每次改一个字母，必须命中字典），不可达返回 0。只输出代码。",
     "code":'''
assert ladder_length("hit","cog",["hot","dot","dog","lot","log","cog"])==5
assert ladder_length("hit","cog",["hot","dot","dog","lot","log"])==0
'''},
    {"id":"trapping_rain","prompt":"用 Python 实现 trap(height)，计算柱状图能接多少雨水。只输出代码。",
     "code":'''
assert trap([0,1,0,2,1,0,1,3,2,1,2,1])==6
assert trap([])==0
assert trap([4,2,0,3,2,5])==9
'''},
    {"id":"median_two","prompt":"用 Python 实现 find_median(nums1, nums2)，求两个有序数组的中位数，要求 O(log(min(m,n)))。只输出代码。",
     "code":'''
assert abs(find_median([1,3],[2])-2.0)<1e-9
assert abs(find_median([1,2],[3,4])-2.5)<1e-9
assert abs(find_median([],[1])-1.0)<1e-9
'''},
]

REASON = [
    {"id":"r1","prompt":"一个笼子里有鸡和兔共 35 只，脚共 94 只。鸡和兔各多少只？只回答两个数字，格式：鸡X兔Y","answer":"鸡23兔12"},
    {"id":"r2","prompt":"3 个人 3 天修 3 米路，9 个人 9 天修多少米？只回答数字。","answer":"27"},
    {"id":"r3","prompt":"一个数加上 5，乘以 2，减去 6，除以 3，结果是 8。这个数是多少？只回答数字。","answer":"10"},
]

def ask(base, prompt, max_tokens=1500, temp=0.0):
    body={"model":"skystar-67-helium","messages":[{"role":"user","content":prompt}],
          "max_tokens":max_tokens,"temperature":temp,"stream":False,
          "chat_template_kwargs":{"enable_thinking":(os.environ.get("THINK","0")=="1")}}
    req=urllib.request.Request(base+"/v1/chat/completions",
        data=json.dumps(body).encode(), headers={"Content-Type":"application/json"})
    t=time.time()
    d=json.load(urllib.request.urlopen(req, timeout=900))
    return d["choices"][0]["message"].get("content") or "", time.time()-t

def extract_code(txt):
    m=re.search(r"```(?:python)?\s*(.*?)```", txt, re.S)
    return m.group(1) if m else txt

def run_code(code, tests):
    src=code+"\n"+tests
    try:
        r=subprocess.run([sys.executable,"-c",src], capture_output=True, text=True, timeout=15)
        return r.returncode==0, (r.stderr or "")[-300:]
    except subprocess.TimeoutExpired:
        return False, "timeout"

def main():
    base=sys.argv[1] if len(sys.argv)>1 else "http://127.0.0.1:8000"
    label=sys.argv[2] if len(sys.argv)>2 else "baseline"
    passed=0; detail=[]
    for p in PROBLEMS:
        try:
            txt,dt=ask(base,p["prompt"])
            ok,err=run_code(extract_code(txt),p["code"])
        except Exception as e:
            ok,err,dt=False,repr(e)[:120],0
        passed+=ok
        detail.append({"id":p["id"],"pass":ok,"sec":round(dt,1),"err":None if ok else err})
        print(f"CODE {p['id']:<16} {'PASS' if ok else 'FAIL'}  {dt:.1f}s", flush=True)
    r_ok=0
    for p in REASON:
        try:
            txt,_=ask(base,p["prompt"],max_tokens=1024)
            got=re.sub(r"\s|，|,|。","",txt)
            ok=p["answer"] in got
        except Exception as e:
            ok=False; got=repr(e)
        r_ok+=ok
        print(f"REASON {p['id']} {'PASS' if ok else 'FAIL'}  got={got[:40]}", flush=True)
    total={"label":label,"code_pass":f"{passed}/{len(PROBLEMS)}","reason_pass":f"{r_ok}/{len(REASON)}",
           "code_pct":round(100*passed/len(PROBLEMS),1),"detail":detail}
    print(json.dumps(total, ensure_ascii=False))
    open(f"/root/eval_{label}.json","w").write(json.dumps(total, ensure_ascii=False, indent=1))

main()
