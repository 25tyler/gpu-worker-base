"""Compare two hoi_run.py outputs picture by picture: same detections (class, corners within PX, scores within SC) and the
same links between them. Exit 1 on any difference, or when there is nothing to compare.
    hoi_compare.py old.json new.json [least pictures=1]        hoi_compare.py --self-check"""
import copy, json, sys
PX, SC = 1.0, .01


def pairs(a, b):
    """One-to-one, closest corners first, same class only: {index in a: index in b}."""
    near = sorted((max(abs(x - y) for x, y in zip(p["box"], q["box"])), abs(p["score"] - q["score"]), i, j)
                  for i, p in enumerate(a) for j, q in enumerate(b) if p["class_id"] == q["class_id"])
    m = {}
    for d, s, i, j in near:
        if d <= PX and i not in m and j not in m.values():
            m[i] = j
    return m


def compare(old, new):
    o, n = ({r["file_name"]: r for r in d["images"]} for d in (old, new))
    bad = [f"{k}: only in one of the two" for k in sorted(o.keys() ^ n.keys())]
    worst_px = worst_sc = 0
    for k in sorted(o.keys() & n.keys()):
        a, b = o[k]["detections"], n[k]["detections"]
        m = pairs(a, b)
        lost = [i for i in range(len(a)) if i not in m]
        extra = [j for j in range(len(b)) if j not in m.values()]
        if lost or extra:
            bad.append(f"{k}: {len(a)} old, {len(b)} new; unmatched old scores {[round(a[i]['score'], 3) for i in lost]}, "
                       f"new {[round(b[j]['score'], 3) for j in extra]}")
        for i, j in m.items():
            worst_px = max(worst_px, *(abs(x - y) for x, y in zip(a[i]["box"], b[j]["box"])))
            s = abs(a[i]["score"] - b[j]["score"])
            worst_sc = max(worst_sc, s)
            if s > SC:
                bad.append(f"{k}: score moved {s:.4f}")
        for link in ("hf", "fs"):
            was = {(m.get(p["a"], -1), m.get(p["b"], -1)) for p in o[k][link]}
            now = {(p["a"], p["b"]) for p in n[k][link]}
            if was != now:
                bad.append(f"{k}: {link} links differ, {len(was)} old, {len(now)} new")
    return bad, len(o.keys() & n.keys()), sum(len(r["detections"]) for r in o.values()), worst_px, worst_sc


def self_check():
    d = lambda c, x, s: {"box": [x, 0, x + 50, 50], "score": s, "class_id": c}
    a = {"images": [{"file_name": "1", "detections": [d(0, 0, .9), d(1, 80, .8), d(1, 200, .7)], "hf": [{"a": 0, "b": 1}], "fs": []}]}
    same = copy.deepcopy(a); r = same["images"][0]                      # other order, tiny shifts: still the same
    r["detections"] = [r["detections"][i] for i in (2, 0, 1)]; r["detections"][0]["box"][0] += .9; r["hf"] = [{"a": 1, "b": 2}]
    assert not compare(a, same)[0]
    for change in (lambda r: r["detections"].pop(), lambda r: r["detections"][0]["box"].__setitem__(2, 51.5), lambda r: r["hf"].clear(),
                   lambda r: r["detections"][0].update(score=.88), lambda r: r["detections"][0].update(class_id=2),
                   lambda r: r["hf"][0].update(b=2), lambda r: r.update(file_name="2")):
        b = copy.deepcopy(a); change(b["images"][0])
        assert compare(a, b)[0], change
    print("self-check ok")


if sys.argv[1] == "--self-check":
    self_check()
else:
    bad, pics, dets, px, sc = compare(*(json.load(open(p)) for p in sys.argv[1:3]))
    print(f"{pics} pictures, {dets} old detections, largest corner move {px:.4f} dots, largest score move {sc:.5f}, {len(bad)} differences")
    print("\n".join(bad[:40]))
    ok = not bad and dets and pics >= int(sys.argv[3] if len(sys.argv) > 3 else 1)
    print("PASS" if ok else "FAIL"); sys.exit(not ok)
