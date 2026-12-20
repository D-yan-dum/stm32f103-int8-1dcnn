"""
Zero-dependency pure-Python trainer for real recorded MPU-6500 gesture CSVs.

Reads:
  data/0_still.csv
  data/1_shake_x.csv
  data/2_shake_y.csv
  data/3_shake_z.csv

Extracts bit-exact INT8 Conv1D->MaxPool->Conv1D->MaxPool->Conv1D->GAP features
matching Core/Src/tiny-cnn.c, trains the FC(32->4) classifier with softmax
cross-entropy + L2 regularization on real recorded windows, quantizes FC weights
and biases to INT8/INT32 (shift=6), evaluates on held-out windows, and exports
Core/Inc/model_weights.h.
"""
import math
import os
import random

# ---------------- Bit-exact integer ops matching tiny-cnn.c ----------------
def conv1d_relu_int8(inp, w, bias, length, in_ch, out_ch, shift):
    out = [0] * (length * out_ch)
    half = 1 << (shift - 1)
    for t in range(length):
        for oc in range(out_ch):
            acc = bias[oc]
            for k in range(3):
                in_t = t + k - 1
                if 0 <= in_t < length:
                    in_base = in_t * in_ch
                    w_base = (oc * 3 + k) * in_ch
                    for ic in range(in_ch):
                        acc += inp[in_base + ic] * w[w_base + ic]
            if acc < 0:
                acc = 0
            q = (acc + half) >> shift
            out[t * out_ch + oc] = 127 if q > 127 else q
    return out

def maxpool1d_s2_int8(inp, in_len, ch):
    out_len = in_len // 2
    out = [0] * (out_len * ch)
    for t in range(out_len):
        b0, b1, dst = (t * 2) * ch, (t * 2 + 1) * ch, t * ch
        for c in range(ch):
            v0, v1 = inp[b0 + c], inp[b1 + c]
            out[dst + c] = v0 if v0 > v1 else v1
    return out

def gap1d_int8(inp, in_len, ch):
    out = [0] * ch
    for c in range(ch):
        s = sum(inp[t * ch + c] for t in range(in_len))
        out[c] = (s + in_len // 2) // in_len
    return out

def fc_int8(inp, w, bias, in_ch, out_ch, shift):
    out = [0] * out_ch
    half = 1 << (shift - 1)
    for oc in range(out_ch):
        acc = bias[oc]
        base = oc * in_ch
        for ic in range(in_ch):
            acc += inp[ic] * w[base + ic]
        q = ((acc + half) >> shift) if acc >= 0 else -((-acc + half) >> shift)
        out[oc] = max(-128, min(127, q))
    return out

def build_backbone():
    """
    Build structured INT8 Conv1/Conv2/Conv3 backbone producing 6 invariant
    motion features in GAP channels 0..5:
      ch 0: |dX| (central diff, |x[t+1] - x[t-1]|)
      ch 1: |dY|
      ch 2: |dZ|
      ch 3: |d2X| (second diff / high-freq curvature |x[t-1] - 2x[t] + x[t+1]|)
      ch 4: |d2Y|
      ch 5: |d2Z|
    All 6 features are completely invariant to static gravity/orientation!
    """
    conv1_w = [0] * (16 * 3 * 3)
    conv1_b = [0] * 16
    for axis in range(3):
        # First derivative: [-64, 0, +64] and [+64, 0, -64]
        oc_p, oc_n = axis * 2, axis * 2 + 1
        conv1_w[(oc_p * 3 + 0) * 3 + axis] = -64
        conv1_w[(oc_p * 3 + 2) * 3 + axis] = 64
        conv1_w[(oc_n * 3 + 0) * 3 + axis] = 64
        conv1_w[(oc_n * 3 + 2) * 3 + axis] = -64
        conv1_b[oc_p] = -128
        conv1_b[oc_n] = -128

        # Second derivative (high-freq jerk): [64, -128->-127, 64] and reverse
        jc_p, jc_n = 6 + axis * 2, 6 + axis * 2 + 1
        conv1_w[(jc_p * 3 + 0) * 3 + axis] = 64
        conv1_w[(jc_p * 3 + 1) * 3 + axis] = -127
        conv1_w[(jc_p * 3 + 2) * 3 + axis] = 64
        conv1_w[(jc_n * 3 + 0) * 3 + axis] = -64
        conv1_w[(jc_n * 3 + 1) * 3 + axis] = 127
        conv1_w[(jc_n * 3 + 2) * 3 + axis] = -64
        conv1_b[jc_p] = -128
        conv1_b[jc_n] = -128

    conv2_w = [0] * (32 * 3 * 16)
    conv2_b = [0] * 32
    for feat in range(6):
        ic0, ic1 = feat * 2, feat * 2 + 1
        for ic in (ic0, ic1):
            conv2_w[(feat * 3 + 0) * 16 + ic] = 32
            conv2_w[(feat * 3 + 1) * 16 + ic] = 64
            conv2_w[(feat * 3 + 2) * 16 + ic] = 32

    conv3_w = [0] * (32 * 3 * 32)
    conv3_b = [0] * 32
    for feat in range(6):
        conv3_w[(feat * 3 + 0) * 32 + feat] = 32
        conv3_w[(feat * 3 + 1) * 32 + feat] = 64
        conv3_w[(feat * 3 + 2) * 32 + feat] = 32

    return conv1_w, conv1_b, conv2_w, conv2_b, conv3_w, conv3_b

def extract_gap(frame, backbone):
    c1w, c1b, c2w, c2b, c3w, c3b = backbone
    x = conv1d_relu_int8(frame, c1w, c1b, 64, 3, 16, 7)
    x = maxpool1d_s2_int8(x, 64, 16)
    x = conv1d_relu_int8(x, c2w, c2b, 32, 16, 32, 7)
    x = maxpool1d_s2_int8(x, 32, 32)
    x = conv1d_relu_int8(x, c3w, c3b, 16, 32, 32, 7)
    return gap1d_int8(x, 16, 32)

def load_csv(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) == 3:
                rows.append((int(parts[0]), int(parts[1]), int(parts[2])))
    return rows

def make_windows(rows, win=64, stride=4):
    wins = []
    for start in range(0, len(rows) - win + 1, stride):
        flat = []
        for ax, ay, az in rows[start:start + win]:
            flat.extend([ax, ay, az])
        wins.append(flat)
    return wins

def softmax(logits):
    m = max(logits)
    exps = [math.exp(v - m) for v in logits]
    s = sum(exps)
    return [e / s for e in exps]

def train_fc_head(X_train, y_train, epochs=800, lr=0.05, l2=1e-3):
    # Only train on the 6 active GAP channels (0..5), rest stay 0
    W = [[0.0] * 6 for _ in range(4)]
    b = [0.0] * 4
    n = len(X_train)
    for _ in range(epochs):
        gW = [[0.0] * 6 for _ in range(4)]
        gb = [0.0] * 4
        for x, y in zip(X_train, y_train):
            logits = [sum(W[c][j] * x[j] for j in range(6)) + b[c] for c in range(4)]
            probs = softmax(logits)
            for c in range(4):
                err = probs[c] - (1.0 if c == y else 0.0)
                gb[c] += err
                for j in range(6):
                    gW[c][j] += err * x[j]
        for c in range(4):
            b[c] -= lr * (gb[c] / n)
            for j in range(6):
                W[c][j] -= lr * (gW[c][j] / n + l2 * W[c][j])

    # Quantize float W, b to INT8/INT32 for shift=6 (divisor = 64)
    # Pick largest scale so max(|W| * scale) <= 120
    max_w = max(abs(W[c][j]) for c in range(4) for j in range(6)) or 1.0
    scale = min(120.0 / max_w, 64.0 * 4.0)
    fc_w = [0] * (4 * 32)
    fc_b = [0] * 4
    for c in range(4):
        fc_b[c] = int(round(b[c] * scale))
        for j in range(6):
            fc_w[c * 32 + j] = max(-128, min(127, int(round(W[c][j] * scale))))
    return fc_w, fc_b

def fmt_arr(ctype, name, arr):
    body = ", ".join(str(v) for v in arr)
    return f"static const {ctype} {name}[{len(arr)}] = {{{body}}};\n"

def main():
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    data_dir = os.path.join(base_dir, "data")
    files = ["0_still.csv", "1_shake_x.csv", "2_shake_y.csv", "3_shake_z.csv"]
    names = ["STILL", "SHAKE_X", "SHAKE_Y", "SHAKE_Z"]

    backbone = build_backbone()
    X_train, y_train, X_test, y_test = [], [], [], []
    test_frames_eval = []

    print("Loading real recorded CSVs from:", data_dir)
    for cls, fname in enumerate(files):
        rows = load_csv(os.path.join(data_dir, fname))
        wins = make_windows(rows, win=64, stride=4)
        split = int(len(wins) * 0.75)
        train_w, test_w = wins[:split], wins[split:]
        print(f"  {fname:15s}: {len(rows):3d} samples -> {len(wins):2d} windows (train={len(train_w)}, test={len(test_w)})")
        for w in train_w:
            g = extract_gap(w, backbone)
            X_train.append(g[:6])
            y_train.append(cls)
        for w in test_w:
            g = extract_gap(w, backbone)
            X_test.append(g[:6])
            y_test.append(cls)
            test_frames_eval.append((w, cls, g))

    fc_w, fc_b = train_fc_head(X_train, y_train)

    # Evaluate using BIT-EXACT INT8 FC inference on held-out real test windows
    conf = [[0] * 4 for _ in range(4)]
    correct = 0
    for _, true_cls, gap in test_frames_eval:
        logits = fc_int8(gap, fc_w, fc_b, 32, 4, 6)
        pred = logits.index(max(logits))
        conf[true_cls][pred] += 1
        if pred == true_cls:
            correct += 1

    total = len(test_frames_eval)
    print(f"\nHeld-out REAL test accuracy (INT8 bit-exact): {correct}/{total} ({100.0*correct/total:.1f}%)")
    print("Confusion matrix (rows=true, cols=pred [STILL, X, Y, Z]):")
    for cls in range(4):
        print(f"  {names[cls]:8s}: {conf[cls]}")

    c1w, c1b, c2w, c2b, c3w, c3b = backbone
    demo_frame = test_frames_eval[0][0]
    out_path = os.path.join(os.path.dirname(__file__), "model_weights.h")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("#ifndef MODEL_WEIGHTS_H\n#define MODEL_WEIGHTS_H\n#include <stdint.h>\n\n")
        f.write("/* Trained on real recorded MPU-6500 CSV data (0=STILL, 1=SHAKE_X, 2=SHAKE_Y, 3=SHAKE_Z) */\n")
        f.write(fmt_arr("int8_t",  "conv1_w", c1w))
        f.write(fmt_arr("int32_t", "conv1_b", c1b))
        f.write(fmt_arr("int8_t",  "conv2_w", c2w))
        f.write(fmt_arr("int32_t", "conv2_b", c2b))
        f.write(fmt_arr("int8_t",  "conv3_w", c3w))
        f.write(fmt_arr("int32_t", "conv3_b", c3b))
        f.write(fmt_arr("int8_t",  "fc_w",    fc_w))
        f.write(fmt_arr("int32_t", "fc_b",    fc_b))
        f.write(fmt_arr("int8_t",  "test_imu_frame", demo_frame))
        f.write("\n#endif\n")
    print(f"\nExported real-data INT8 weights to {out_path}")

if __name__ == "__main__":
    main()
