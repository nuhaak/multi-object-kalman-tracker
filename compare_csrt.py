import csv
import math
import sys

# usage: python3 compare_csrt.py csrt_CSRT_gateTrue.csv magenta
# (the ball name must match the "name" column of ground_truth.csv)
TRACKER_CSV = sys.argv[1] if len(sys.argv) > 1 else "csrt_CSRT_gateTrue.csv"
BALL = sys.argv[2] if len(sys.argv) > 2 else "magenta"
GROUND_TRUTH = "ground_truth.csv"   # synthetic1


def read_rows(path):
    with open(path, newline="") as f:
        reader = csv.DictReader(f, skipinitialspace=True)
        reader.fieldnames = [n.strip() for n in reader.fieldnames]
        return list(reader)


truth = {}
for r in read_rows(GROUND_TRUTH):
    if r["name"].strip() == BALL:
        truth[int(r["frame"])] = (float(r["x"]), float(r["y"]))

errors_ok = []      # frames where the tracker had the ball
errors_lost = []    # frames where the filter was coasting (tracker lost or rejected)
for r in read_rows(TRACKER_CSV):
    fr = int(r["frame"])
    if fr not in truth:
        continue
    e = math.dist(truth[fr], (float(r["x"]), float(r["y"])))
    if r["tracker_ok"].strip() == "True":
        errors_ok.append(e)
    else:
        errors_lost.append(e)

everything = errors_ok + errors_lost
print("file:", TRACKER_CSV, "| ball:", BALL)
if everything:
    print(f"all frames:        mean {sum(everything)/len(everything):7.2f} px | max {max(everything):7.2f} px | frames {len(everything)}")
if errors_ok:
    print(f"tracker OK frames: mean {sum(errors_ok)/len(errors_ok):7.2f} px | max {max(errors_ok):7.2f} px | frames {len(errors_ok)}")
if errors_lost:
    print(f"coasting frames:   mean {sum(errors_lost)/len(errors_lost):7.2f} px | max {max(errors_lost):7.2f} px | frames {len(errors_lost)}")