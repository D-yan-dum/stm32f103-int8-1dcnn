#include "tiny_cnn.h"
#include "model_weights.h"

/* Ping-Pong 静态双缓冲：整网激活值 RAM 峰值严格锁定在 2 KB */
static int8_t buf_a[1024];
static int8_t buf_b[1024];

static void conv1d_relu_int8(const int8_t *in, const int8_t *w, const int32_t *bias,
                             int8_t *out, int len, int in_ch, int out_ch, int shift) {
    int32_t half = 1 << (shift - 1);
    for (int t = 0; t < len; t++) {
        for (int oc = 0; oc < out_ch; oc++) {
            int32_t acc = bias[oc];
            for (int k = 0; k < 3; k++) {
                int in_t = t + k - 1;
                if (in_t >= 0 && in_t < len) {
                    const int8_t *in_p = in + in_t * in_ch;
                    const int8_t *w_p  = w + (oc * 3 + k) * in_ch;
                    for (int ic = 0; ic < in_ch; ic++) {
                        acc += (int32_t)in_p[ic] * (int32_t)w_p[ic];
                    }
                }
            }
            if (acc < 0) acc = 0;
            int32_t q = (acc + half) >> shift;
            out[t * out_ch + oc] = (q > 127) ? 127 : (int8_t)q;
        }
    }
}

static void maxpool1d_s2_int8(const int8_t *in, int8_t *out, int in_len, int ch) {
    int out_len = in_len >> 1;
    for (int t = 0; t < out_len; t++) {
        const int8_t *p0 = in + (t * 2) * ch;
        const int8_t *p1 = in + (t * 2 + 1) * ch;
        int8_t *dst = out + t * ch;
        for (int c = 0; c < ch; c++) {
            dst[c] = (p0[c] > p1[c]) ? p0[c] : p1[c];
        }
    }
}

static void gap1d_int8(const int8_t *in, int8_t *out, int in_len, int ch) {
    for (int c = 0; c < ch; c++) {
        int32_t sum = 0;
        for (int t = 0; t < in_len; t++) {
            sum += in[t * ch + c];
        }
        out[c] = (int8_t)((sum + (in_len >> 1)) / in_len);
    }
}

static void fc_int8(const int8_t *in, const int8_t *w, const int32_t *bias,
                    int8_t *out, int in_ch, int out_ch, int shift) {
    int32_t half = 1 << (shift - 1);
    for (int oc = 0; oc < out_ch; oc++) {
        int32_t acc = bias[oc];
        const int8_t *w_p = w + oc * in_ch;
        for (int ic = 0; ic < in_ch; ic++) {
            acc += (int32_t)in[ic] * (int32_t)w_p[ic];
        }
        int32_t q = (acc >= 0) ? ((acc + half) >> shift) : -((-acc + half) >> shift);
        if (q > 127) q = 127;
        if (q < -128) q = -128;
        out[oc] = (int8_t)q;
    }
}

int tiny_cnn_infer(const int8_t *input, int8_t *out_logits) {
    conv1d_relu_int8(input, conv1_w, conv1_b, buf_a, 64,  3, 16, 7);
    maxpool1d_s2_int8(buf_a, buf_b, 64, 16);
    conv1d_relu_int8(buf_b, conv2_w, conv2_b, buf_a, 32, 16, 32, 7);
    maxpool1d_s2_int8(buf_a, buf_b, 32, 32);
    conv1d_relu_int8(buf_b, conv3_w, conv3_b, buf_a, 16, 32, 32, 7);
    gap1d_int8(buf_a, buf_b, 16, 32);
    fc_int8(buf_b, fc_w, fc_b, out_logits, 32, NUM_CLASSES, 6);

    int best = 0;
    for (int i = 1; i < NUM_CLASSES; i++) {
        if (out_logits[i] > out_logits[best]) best = i;
    }
    return best;
}

const int8_t* tiny_cnn_get_test_frame(void) {
    return test_imu_frame;
}