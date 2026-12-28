# -*- coding: utf-8 -*-
"""长方体 20×10×10：开口改为方形口（边长 3/5/8/10 m），位于 x=20 面的面心。

开口形式与前五个多面体实验一致（面心方形口），起始点沿用论文 3.3 节的 100 组。
"""
import json
import os
import time

import numpy as np

import polyhedron_experiment as P

OUT = P.OUT
Lx, Ly, Lz = 20.0, 10.0, 10.0
GAPS = (3, 5, 8, 10)


def build_cuboid():
    centre = np.array([Lx / 2, Ly / 2, Lz / 2])
    V = [(0, 0, 0), (Lx, 0, 0), (Lx, Ly, 0), (0, Ly, 0),
         (0, 0, Lz), (Lx, 0, Lz), (Lx, Ly, Lz), (0, Ly, Lz)]
    quads = [(0, 3, 2, 1),      # z=0
             (4, 5, 6, 7),      # z=Lz
             (0, 1, 5, 4),      # y=0
             (3, 7, 6, 2),      # y=Ly
             (0, 4, 7, 3),      # x=0
             (1, 2, 6, 5)]      # x=Lx（开口面）
    return [P.Face([V[i] for i in q], centre) for q in quads], 5


def main():
    faces, open_idx = build_cuboid()
    print(u"长方体 %g×%g×%g：%d 个面，面积 %s"
          % (Lx, Ly, Lz, len(faces), [round(float(f.area), 1) for f in faces]), flush=True)
    # 起始点：沿用论文 3.3 节的 100 组
    src = json.load(open(os.path.join(OUT, "mc3d_revised.json")))
    starts = [np.array(s, float) for s in src["starts"]]
    print(u"起始点 %d 组（沿用论文 3.3 节），最小间隙 %.3f"
          % (len(starts), min(P.clearance(s, faces) for s in starts)), flush=True)
    rows, detail = [], {}
    for gap in GAPS:
        side = faces[open_idx]
        c = side.local(side.centre)[:2]
        obs = []
        for f in faces:
            obs.extend(f.sample(skip_square=(gap / 2.0, c) if f is side else None))
        obs = np.array(obs)
        goal = side.centre + 6.0 * side.n
        print(u"开口边长 %.1f m：面心 %s，障碍物点 %d"
              % (gap, np.round(side.centre, 2), len(obs)), flush=True)
        for name, key in ((u"本文方法（λ下限0.3，窗口50步）", "vr03"),
                          (u"本文方法（λ下限0.0，窗口50步）", "vr00"),
                          (u"文献[7]方法（原文参数）", "ref7"),
                          (u"文献[11]方法", "ref11")):
            t0 = time.time()
            res = []
            for s in starts:
                if key == "vr03":
                    path, hit = P.run_proposed(s, obs, side, c, gap, window=50, lam_min=0.3)
                elif key == "vr00":
                    path, hit = P.run_proposed(s, obs, side, c, gap, window=50, lam_min=0.0)
                else:
                    path, hit = P.run_ref(s, goal, obs, side, c, gap, key)
                res.append(P.evaluate(path, hit, faces, side, c, gap))
            ok = [r for r in res if r["escaped"]]
            dev = [r["dev"] for r in ok if r["dev"] is not None]
            rows.append(dict(gap=gap, method=name, n=len(res), n_escape=len(ok),
                             rate=round(100.0 * len(ok) / len(res), 1),
                             n_collision=sum(r["collision"] for r in res),
                             mean_dev=round(float(np.mean(dev)), 3) if dev else None,
                             median_dev=round(float(np.median(dev)), 3) if dev else None,
                             max_dev=round(float(np.max(dev)), 3) if dev else None,
                             mean_steps=round(float(np.mean([r["steps"] for r in ok])), 1) if ok else None))
            print(u"   %-28s 成功 %3d/100 碰撞 %3d 偏差 %s 步数 %s (%.0fs)"
                  % (name, len(ok), rows[-1]["n_collision"], rows[-1]["mean_dev"],
                     rows[-1]["mean_steps"], time.time() - t0), flush=True)
        detail["%d" % gap] = rows[-3:]
    json.dump(dict(rows=rows, n_start=len(starts), opening="square at face centre",
                   starts=[list(map(float, s)) for s in starts]),
              open(os.path.join(OUT, "cuboid_square_opening.json"), "w"), ensure_ascii=False)
    print(u"已写入 outputs/cuboid_square_opening.json")


if __name__ == "__main__":
    main()
