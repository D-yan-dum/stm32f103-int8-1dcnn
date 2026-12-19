#ifndef TINY_CNN_H
#define TINY_CNN_H

#include <stdint.h>

#define IMU_INPUT_SIZE 192  /* 64 * 3 */
#define NUM_CLASSES    4

/* 返回预测类别 (0~3)，并将 4 路 INT8 logits 写入 out_logits */
int tiny_cnn_infer(const int8_t *input, int8_t *out_logits);

/* 获取内置测试帧指针 */
const int8_t* tiny_cnn_get_test_frame(void);

#endif