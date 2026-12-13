import csv
import math

# (ground truth file, tracker output file, label)
# tracker_output2.csv = synthetic1, tracker_output1.csv = synthetic2
PAIRS = [
    ("ground_truth.csv", "tracker_output_synthetic1.csv", "synthetic1"),
    ("ground_truth2.csv", "tracker_output_synthetic2.csv", "synthetic2"),
]


def read_rows(path):
    with open(path, newline="") as f:
        reader = csv.DictReader(f, skipinitialspace=True)
        reader.fieldnames = [n.strip() for n in reader.fieldnames]
        return list(reader)


def color_of(name):
    # "green1" -> "green", "blue" -> "blue"
    return name.strip().rstrip("0123456789")


def evaluate(gt_path, tr_path, label):
    gt_rows = read_rows(gt_path)
    tr_rows = read_rows(tr_path)

    # tracker[frame] = list of (id, color, x, y)
    tracker = {}
    for r in tr_rows:
        fr = int(r["frame"])
        tracker.setdefault(fr, []).append((int(r["id"]), r["color"].strip(), float(r["x"]), float(r["y"])))

    errors = {}       # ball name: list of errors
    last_id = {}      # ball name: last matched tracker id
    switches = {}     # ball name: number of ID switches
    missing = {}      # ball name: frames with no tracker of that color

    for r in gt_rows:
        fr = int(r["frame"])
        name = r["name"].strip()
        gx, gy = float(r["x"]), float(r["y"])
        errors.setdefault(name, [])
        switches.setdefault(name, 0)
        missing.setdefault(name, 0)

        # nearest tracker of the same color in this frame
        candidates = [t for t in tracker.get(fr, []) if t[1] == color_of(name)]
        if not candidates:
            missing[name] += 1
            continue
        best = min(candidates, key=lambda t: math.dist((gx, gy), (t[2], t[3])))
        errors[name].append(math.dist((gx, gy), (best[2], best[3])))

        if name in last_id and last_id[name] != best[0]:
            switches[name] += 1
            print(f"  switch: {name} at frame {fr}: id {last_id[name]} -> {best[0]}")
        last_id[name] = best[0]

    print(f"\n=== {label}  ({gt_path} vs {tr_path}) ===")
    all_errs = []
    for name in sorted(errors):
        e = errors[name]
        all_errs += e
        if e:
            print(f"{name:10s} mean error {sum(e)/len(e):6.2f} px | max error {max(e):6.2f} px | "
                    f"ID switches {switches[name]} | frames with no track {missing[name]}")
        else:
            print(f"{name:10s} no matches found (check the color names)")
    if all_errs:
        print(f"{'OVERALL':10s} mean error {sum(all_errs)/len(all_errs):6.2f} px | "
                f"total ID switches {sum(switches.values())}")


for gt, tr, label in PAIRS:
    evaluate(gt, tr, label)