import argparse

from .pipeline import predict, train


def main():
    ap = argparse.ArgumentParser(prog="python -m feeder24")
    ap.add_argument("cmd", choices=["train", "predict"])
    ap.add_argument("--data", default="data")
    ap.add_argument("--test_dir", default="data/test")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--fast", action="store_true")
    a = ap.parse_args()
    if a.cmd == "train":
        train(a.data, fast=a.fast)
    else:
        r = predict(a.test_dir, a.out, a.data)
        print(f"wrote {a.out}/submission_a.csv, submission_b.csv, submission_c.csv in {r['runtime_sec']:.1f}s "
              f"(threshold={r['threshold']:.3f}, margin={r['margin']:.2f}, buffer: {r['buffer_desc']})")


if __name__ == "__main__":
    main()
