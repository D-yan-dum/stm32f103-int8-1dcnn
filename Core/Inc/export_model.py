import math, random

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

rng = random.Random(42)
conv1_w = [rng.randint(-60, 60) for _ in range(16 * 3 * 3)]
conv1_b = [rng.randint(-1500, 1500) for _ in range(16)]
conv2_w = [rng.randint(-40, 40) for _ in range(32 * 3 * 16)]
conv2_b = [rng.randint(-1500, 1500) for _ in range(32)]
conv3_w = [rng.randint(-32, 32) for _ in range(32 * 3 * 32)]
conv3_b = [rng.randint(-1500, 1500) for _ in range(32)]
fc_w    = [rng.randint(-48, 48) for _ in range(4 * 32)]
fc_b    = [rng.randint(-1000, 1000) for _ in range(4)]

# 生成一段模拟三轴加速度计手势测试输入 [64, 3]
test_in = []
for t in range(64):
    test_in.append(int(80 * math.sin(t * 0.25)))
    test_in.append(int(60 * math.cos(t * 0.18)))
    test_in.append(int(50 * math.sin(t * 0.12 + 1.0)))

# PC 端定点前向推理，生成标准参考答案
x = conv1d_relu_int8(test_in, conv1_w, conv1_b, 64, 3, 16, 7)
x = maxpool1d_s2_int8(x, 64, 16)
x = conv1d_relu_int8(x, conv2_w, conv2_b, 32, 16, 32, 7)
x = maxpool1d_s2_int8(x, 32, 32)
x = conv1d_relu_int8(x, conv3_w, conv3_b, 16, 32, 32, 7)
x = gap1d_int8(x, 16, 32)
pc_out = fc_int8(x, fc_w, fc_b, 32, 4, 6)

def fmt_arr(ctype, name, arr):
    body = ", ".join(str(v) for v in arr)
    return f"static const {ctype} {name}[{len(arr)}] = {{{body}}};\n"

with open("model_weights.h", "w", encoding="utf-8") as f:
    f.write("#ifndef MODEL_WEIGHTS_H\n#define MODEL_WEIGHTS_H\n#include <stdint.h>\n\n")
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

total_bytes = len(conv1_w) + len(conv2_w) + len(conv3_w) + len(fc_w) + 4*(len(conv1_b)+len(conv2_b)+len(conv3_b)+len(fc_b))
print(f"model_weights.h 导出成功！Flash 权重占用: {total_bytes} Bytes ({total_bytes/1024:.2f} KB)")
print("PC端参考输出 (4分类 int8 logits):", pc_out)
print("PC端预测类别:", pc_out.index(max(pc_out)))