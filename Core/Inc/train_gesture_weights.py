"""
Zero-dependency pure-Python script to generate physically grounded INT8 1D-CNN
weights for 4-class real-time MPU-6500 motion classification on STM32F103C8T6.

Classes (input: [64, 3] quantized int8 accel at ~50 Hz, 1g ~= 64):
  0 = STILL   (stationary at any orientation)
  1 = SHAKE_X (shaking along X axis)
  2 = SHAKE_Y (shaking along Y axis)
  3 = SHAKE_Z (shaking along Z axis)

Bit-exact with Core/Src/tiny-cnn.c:
  Conv1D(3->16, k=3, shift=7) + ReLU -> MaxPool1D(2)
  Conv1D(16->32, k=3, shift=7) + ReLU -> MaxPool1D(2)
  Conv1D(32->32, k=3, shift=7) + ReLU -> GAP1D
  FC(32->4, shift=6)
"""
import math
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

def infer_int8(inp, conv1_w, conv1_b, conv2_w, conv2_b, conv3_w, conv3_b, fc_w, fc_b):
    x = conv1d_relu_int8(inp, conv1_w, conv1_b, 64, 3, 16, 7)
    x = maxpool1d_s2_int8(x, 64, 16)
    x = conv1d_relu_int8(x, conv2_w, conv2_b, 32, 16, 32, 7)
    x = maxpool1d_s2_int8(x, 32, 32)
    x = conv1d_relu_int8(x, conv3_w, conv3_b, 16, 32, 32, 7)
    x = gap1d_int8(x, 16, 32)
    logits = fc_int8(x, fc_w, fc_b, 32, 4, 6)
    return logits.index(max(logits)), logits

# ---------------- Construct structured INT8 motion filters -----------------
def build_weights():
    # Conv1: 3 -> 16, k=3 (shift=7)
    # Channels 0,1: +dX, -dX   (axis X temporal diff)
    # Channels 2,3: +dY, -dY   (axis Y temporal diff)
    # Channels 4,5: +dZ, -dZ   (axis Z temporal diff)
    # Channels 6..15: unused (0)
    conv1_w = [0] * (16 * 3 * 3)
    conv1_b = [0] * 16
    for axis in range(3):
        oc_pos = axis * 2
        oc_neg = axis * 2 + 1
        # w[oc, k=0..2, ic] = [-64, 0, +64] and [+64, 0, -64]
        # Shift 7 divides by 128 => abs(x[t+1] - x[t-1]) / 2
        conv1_w[(oc_pos * 3 + 0) * 3 + axis] = -64
        conv1_w[(oc_pos * 3 + 2) * 3 + axis] = 64
        conv1_w[(oc_neg * 3 + 0) * 3 + axis] = 64
        conv1_w[(oc_neg * 3 + 2) * 3 + axis] = -64
        # Small dead-zone bias (-256 / 128 = -2) suppresses tiny resting noise
        conv1_b[oc_pos] = -256
        conv1_b[oc_neg] = -256

    # Conv2: 16 -> 32, k=3 (shift=7)
    # Channels 0: combined |dX| (ch0 + ch1) with temporal smoothing [32, 64, 32]
    # Channels 1: combined |dY| (ch2 + ch3)
    # Channels 2: combined |dZ| (ch4 + ch5)
    # Smoothly averages out the single-frame edge zero-padding artifact
    conv2_w = [0] * (32 * 3 * 16)
    conv2_b = [0] * 32
    for axis in range(3):
        for ic in (axis * 2, axis * 2 + 1):
            conv2_w[(axis * 3 + 0) * 16 + ic] = 32
            conv2_w[(axis * 3 + 1) * 16 + ic] = 64
            conv2_w[(axis * 3 + 2) * 16 + ic] = 32

    # Conv3: 32 -> 32, k=3 (shift=7)
    # Channels 0,1,2: pass-through smoothing [32, 64, 32]
    # Use small positive scale so moderate hand shakes clearly stand out
    conv3_w = [0] * (32 * 3 * 32)
    conv3_b = [0] * 32
    for axis in range(3):
        conv3_w[(axis * 3 + 0) * 32 + axis] = 32
        conv3_w[(axis * 3 + 1) * 32 + axis] = 64
        conv3_w[(axis * 3 + 2) * 32 + axis] = 32

    # FC: 32 -> 4 (shift=6)
    # Input to FC is GAP of [|dX|, |dY|, |dZ|] in channels 0, 1, 2
    # Class 0 (STILL):   high baseline bias, negative weight on all motion energy
    # Class 1 (SHAKE_X): strong +X, mild -Y/-Z
    # Class 2 (SHAKE_Y): strong +Y, mild -X/-Z
    # Class 3 (SHAKE_Z): strong +Z, mild -X/-Y
    fc_w = [0] * (4 * 32)
    fc_b = [0] * 4

    # STILL threshold: around motion energy < ~6
    fc_b[0] = 640   # 640 / 64 = +10 baseline score
    fc_w[0 * 32 + 0] = -64
    fc_w[0 * 32 + 1] = -64
    fc_w[0 * 32 + 2] = -64

    # SHAKE_X
    fc_b[1] = 0
    fc_w[1 * 32 + 0] = 100
    fc_w[1 * 32 + 1] = -32
    fc_w[1 * 32 + 2] = -32

    # SHAKE_Y
    fc_b[2] = 0
    fc_w[2 * 32 + 0] = -32
    fc_w[2 * 32 + 1] = 100
    fc_w[2 * 32 + 2] = -32

    # SHAKE_Z
    fc_b[3] = 0
    fc_w[3 * 32 + 0] = -32
    fc_w[3 * 32 + 1] = -32
    fc_w[3 * 32 + 2] = 100

    return conv1_w, conv1_b, conv2_w, conv2_b, conv3_w, conv3_b, fc_w, fc_b

# ---------------- Synthetic evaluation dataset (50 Hz, 1g ~= 64) -----------
def clamp_i8(v):
    return max(-128, min(127, int(round(v))))

def make_sample(cls, rng):
    # Random gravity unit vector (arbitrary resting orientation)
    gx = rng.uniform(-1, 1)
    gy = rng.uniform(-1, 1)
    gz = rng.uniform(-1, 1)
    norm = math.sqrt(gx * gx + gy * gy + gz * gz) or 1.0
    gx, gy, gz = gx / norm * 64.0, gy / norm * 64.0, gz / norm * 64.0

    amp = rng.uniform(22.0, 60.0)
    freq = rng.uniform(1.8, 4.5)  # Hz at 50 Hz sampling
    phase = rng.uniform(0, 2 * math.pi)
    noise_std = rng.uniform(0.5, 2.5)

    frame = []
    for t in range(64):
        s = amp * math.sin(2 * math.pi * freq * (t / 50.0) + phase)
        ax = gx + rng.gauss(0, noise_std)
        ay = gy + rng.gauss(0, noise_std)
        az = gz + rng.gauss(0, noise_std)
        if cls == 1:
            ax += s
        elif cls == 2:
            ay += s
        elif cls == 3:
            az += s
        frame.extend([clamp_i8(ax), clamp_i8(ay), clamp_i8(az)])
    return frame

def fmt_arr(ctype, name, arr):
    body = ", ".join(str(v) for v in arr)
    return f"static const {ctype} {name}[{len(arr)}] = {{{body}}};\n"

def main():
    weights = build_weights()
    rng = random.Random(123)
    names = ["STILL", "SHAKE_X", "SHAKE_Y", "SHAKE_Z"]
    conf = [[0] * 4 for _ in range(4)]
    total = 0
    correct = 0
    for cls in range(4):
        for _ in range(100):
            frame = make_sample(cls, rng)
            pred, _ = infer_int8(frame, *weights)
            conf[cls][pred] += 1
            total += 1
            if pred == cls:
                correct += 1

    print(f"Evaluation accuracy on 400 noisy samples (random orientations): {correct}/{total} ({100.0*correct/total:.1f}%)")
    print("Confusion matrix (rows=true, cols=pred [STILL, X, Y, Z]):")
    for cls in range(4):
        print(f"  {names[cls]:8s}: {conf[cls]}")

    # Also print a sample stationary frame logits to verify resting behavior
    still_demo = [0, 0, 64] * 64
    p, l = infer_int8(still_demo, *weights)
    print(f"Flat desk STILL demo -> pred={p} ({names[p]}), logits={l}")

    conv1_w, conv1_b, conv2_w, conv2_b, conv3_w, conv3_b, fc_w, fc_b = weights
    test_in = make_sample(1, random.Random(7))
    tp, tl = infer_int8(test_in, *weights)
    print(f"Sample SHAKE_X test_imu_frame -> pred={tp} ({names[tp]}), logits={tl}")

    with open("model_weights.h", "w", encoding="utf-8") as f:
        f.write("#ifndef MODEL_WEIGHTS_H\n#define MODEL_WEIGHTS_H\n#include <stdint.h>\n\n")
        f.write("/* 4-class MPU-6500 motion classifier: 0=STILL, 1=SHAKE_X, 2=SHAKE_Y, 3=SHAKE_Z */\n")
        f.write(fmt_arr("int8_t",  "conv1_w", conv1_w))
        f.write(fmt_arr("int32_t", "conv1_b", conv1_b))
        f.write(fmt_arr("int8_t",  "conv2_w", conv2_w))
        f.write(fmt_arr("int32_t", "conv2_b", conv2_b))
        f.write(fmt_arr("int8_t",  "conv3_w", conv3_w))
        f.write(fmt_arr("int32_t", "conv3_b", conv3_b))
        f.write(fmt_arr("int8_t",  "fc_w",    fc_w))
        f.write(fmt_arr("int32_t", "fc_b",    fc_b))
        f.write(fmt_arr("int8_t",  "test_imu_frame", test_in))
        f.write("\n#endif\n")
    print("Exported model_weights.h successfully!")

if __name__ == "__main__":
    main()
