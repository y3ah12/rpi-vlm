"""
여러 녹화 세션의 eval/summary.json을 합쳐 정책별 합계·평균을 출력

사용법:
  ~/camera_test/.venv311/bin/python ~/edge-vlm/aggregate.py 세션1 세션2 세션3 ...
(각 세션은 eval_policies.py를 같은 기준값 옵션으로 먼저 실행해 두어야 함)
"""
import json
import os
import sys

import numpy as np

sessions = [os.path.expanduser(s) for s in sys.argv[1:]]
agg = {}
for s in sessions:
    with open(os.path.join(s, "eval", "summary.json")) as f:
        summ = json.load(f)
    for name, r in summ.items():
        if name.startswith("_"):
            continue
        a = agg.setdefault(name, {"events": 0, "detected": 0, "calls": 0, "extra": 0,
                                  "delays": [], "cont_det": 0, "cont_total": 0,
                                  "disc_det": 0, "disc_total": 0})
        a["calls"] += r["calls"]
        a["extra"] += r["extra_calls"]
        for eid, kind, dl in r["per_event"]:
            a["events"] += 1
            key = "cont" if kind == "continuous" else "disc"
            a[f"{key}_total"] += 1
            if dl is not None:
                a["detected"] += 1
                a[f"{key}_det"] += 1
                a["delays"].append(dl)

print(f"sessions: {len(sessions)}")
W = max(len(k) for k in agg) + 1
hdr = (f"{'policy':<{W}}| detected | discrete | continuous | calls | extra | "
       f"delay mean ± std (s) | delay median")
print(hdr + "\n" + "-" * len(hdr))
for name, a in agg.items():
    dl = a["delays"]
    m = f"{np.mean(dl):.1f} ± {np.std(dl):.1f}" if dl else "-"
    med = f"{np.median(dl):.1f}" if dl else "-"
    print(f"{name:<{W}}| {a['detected']:>3}/{a['events']:<4} | {a['disc_det']:>3}/{a['disc_total']:<4} | "
          f"{a['cont_det']:>4}/{a['cont_total']:<5} | {a['calls']:>5} | {a['extra']:>5} | {m:>20} | {med:>12}")
