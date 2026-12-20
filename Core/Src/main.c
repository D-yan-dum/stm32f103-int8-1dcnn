/* USER CODE BEGIN Header */
/**
  ******************************************************************************
  * @file           : main.c
  * @brief          : Main program body
  ******************************************************************************
  * @attention
  *
  * Copyright (c) 2026 STMicroelectronics.
  * All rights reserved.
  *
  * This software is licensed under terms that can be found in the LICENSE file
  * in the root directory of this software component.
  * If no LICENSE file comes with this software, it is provided AS-IS.
  *
  ******************************************************************************
  */
/* USER CODE END Header */
/* Includes ------------------------------------------------------------------*/
#include "main.h"
#include "dma.h"
#include "usart.h"
#include "gpio.h"
#include "tiny_cnn.h"
#include "oled.h"
#include <stdio.h>

/* Private includes ----------------------------------------------------------*/
/* USER CODE BEGIN Includes */

/* USER CODE END Includes */

/* Private typedef -----------------------------------------------------------*/
/* USER CODE BEGIN PTD */

/* USER CODE END PTD */

/* Private define ------------------------------------------------------------*/
/* USER CODE BEGIN PD */

/* USER CODE END PD */

/* Private macro -------------------------------------------------------------*/
/* USER CODE BEGIN PM */

/* USER CODE END PM */

/* Private variables ---------------------------------------------------------*/

/* USER CODE BEGIN PV */

/* USER CODE END PV */

/* Private function prototypes -----------------------------------------------*/
void SystemClock_Config(void);
/* USER CODE BEGIN PFP */

/* USER CODE END PFP */

/* Private user code ---------------------------------------------------------*/
/* USER CODE BEGIN 0 */
int fputc(int ch, FILE *f) {
    HAL_UART_Transmit(&huart1, (uint8_t *)&ch, 1, HAL_MAX_DELAY);
    return ch;
}

static void DWT_Init(void) {
    CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
    DWT->CYCCNT = 0;
    DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
}

/* ---- Software I2C helpers for MPU-9250/6500 (shared PB6 SCL / PB7 SDA, OD) ---- */
#define MPU_SCL(x) HAL_GPIO_WritePin(GPIOB, GPIO_PIN_6, (x) ? GPIO_PIN_SET : GPIO_PIN_RESET)
#define MPU_SDA(x) HAL_GPIO_WritePin(GPIOB, GPIO_PIN_7, (x) ? GPIO_PIN_SET : GPIO_PIN_RESET)
#define MPU_SDA_IN() HAL_GPIO_ReadPin(GPIOB, GPIO_PIN_7)

static void mpu_delay(void) {
    for (volatile int i = 0; i < 30; i++);
}

static void mpu_start(void) {
    MPU_SDA(1); MPU_SCL(1); mpu_delay();
    MPU_SDA(0); mpu_delay();
    MPU_SCL(0); mpu_delay();
}

static void mpu_stop(void) {
    MPU_SDA(0); MPU_SCL(1); mpu_delay();
    MPU_SDA(1); mpu_delay();
}

static uint8_t mpu_write_byte(uint8_t byte) {
    for (uint8_t i = 0; i < 8; i++) {
        MPU_SDA((byte & (0x80 >> i)) ? 1 : 0);
        mpu_delay();
        MPU_SCL(1); mpu_delay();
        MPU_SCL(0); mpu_delay();
    }
    MPU_SDA(1); mpu_delay();
    MPU_SCL(1); mpu_delay();
    uint8_t ack = (MPU_SDA_IN() == GPIO_PIN_RESET) ? 1 : 0;
    MPU_SCL(0); mpu_delay();
    return ack;
}

static uint8_t mpu_read_byte(uint8_t send_ack) {
    uint8_t byte = 0;
    MPU_SDA(1);
    for (uint8_t i = 0; i < 8; i++) {
        byte <<= 1;
        MPU_SCL(1); mpu_delay();
        if (MPU_SDA_IN() == GPIO_PIN_SET) byte |= 1;
        MPU_SCL(0); mpu_delay();
    }
    MPU_SDA(send_ack ? 0 : 1); mpu_delay();
    MPU_SCL(1); mpu_delay();
    MPU_SCL(0); mpu_delay();
    MPU_SDA(1);
    return byte;
}

static void mpu_write_reg(uint8_t addr7, uint8_t reg, uint8_t val) {
    mpu_start();
    mpu_write_byte((uint8_t)(addr7 << 1));
    mpu_write_byte(reg);
    mpu_write_byte(val);
    mpu_stop();
}

static uint8_t mpu_read_reg(uint8_t addr7, uint8_t reg) {
    mpu_start();
    mpu_write_byte((uint8_t)(addr7 << 1));
    mpu_write_byte(reg);
    mpu_start();
    mpu_write_byte((uint8_t)((addr7 << 1) | 1));
    uint8_t val = mpu_read_byte(0);
    mpu_stop();
    return val;
}

static void mpu_read_regs(uint8_t addr7, uint8_t reg, uint8_t *buf, uint8_t len) {
    mpu_start();
    mpu_write_byte((uint8_t)(addr7 << 1));
    mpu_write_byte(reg);
    mpu_start();
    mpu_write_byte((uint8_t)((addr7 << 1) | 1));
    for (uint8_t i = 0; i < len; i++) {
        buf[i] = mpu_read_byte(i < (len - 1));
    }
    mpu_stop();
}

static uint8_t g_mpu_addr = 0x68;
static uint8_t g_mpu_id   = 0x00;

static int8_t clamp_i8(int32_t v) {
    if (v > 127) return 127;
    if (v < -128) return -128;
    return (int8_t)v;
}

static void MPU_Init_Detect(void) {
    g_mpu_addr = 0x68;
    g_mpu_id = mpu_read_reg(g_mpu_addr, 0x75);
    if (g_mpu_id == 0x00 || g_mpu_id == 0xFF) {
        g_mpu_addr = 0x69;
        g_mpu_id = mpu_read_reg(g_mpu_addr, 0x75);
    }
    mpu_write_reg(g_mpu_addr, 0x6B, 0x00); // Wake up from sleep
    HAL_Delay(10);
}
/* USER CODE END 0 */

/**
  * @brief  The application entry point.
  * @retval int
  */
int main(void)
{

  /* USER CODE BEGIN 1 */

  /* USER CODE END 1 */

  /* MCU Configuration--------------------------------------------------------*/

  /* Reset of all peripherals, Initializes the Flash interface and the Systick. */
  HAL_Init();

  /* USER CODE BEGIN Init */

  /* USER CODE END Init */

  /* Configure the system clock */
  SystemClock_Config();

  /* USER CODE BEGIN SysInit */

  /* USER CODE END SysInit */

  /* Initialize all configured peripherals */
  MX_GPIO_Init();
  MX_DMA_Init();
  MX_USART1_UART_Init();
  /* USER CODE BEGIN 2 */
	DWT_Init();
	printf("\r\n=== STM32F103C8T6 INT8 1D-CNN Ready (72MHz) ===\r\n");
	
	OLED_Init();
	OLED_Clear();
	MPU_Init_Detect();
	{
		char hdr[24];
		snprintf(hdr, sizeof(hdr), "LIVE MPU-CNN 0X%02X ", g_mpu_id);
		OLED_ShowString(0, 0, hdr);
		printf("MPU addr=0x%02X WHO_AM_I=0x%02X\r\n", g_mpu_addr, g_mpu_id);
	}
  /* USER CODE END 2 */

  /* Infinite loop */
  /* USER CODE BEGIN WHILE */
  while (1)
  {
    /* USER CODE END WHILE */

    /* USER CODE BEGIN 3 */
    static int8_t imu_win[IMU_INPUT_SIZE];
    static uint8_t hop = 0;
    uint8_t raw[6];
    char line[24];

    /* 1. Read live 3-axis accelerometer from MPU-6500 (0x3B..0x40) */
    mpu_read_regs(g_mpu_addr, 0x3B, raw, 6);
    int16_t ax = (int16_t)((raw[0] << 8) | raw[1]);
    int16_t ay = (int16_t)((raw[2] << 8) | raw[3]);
    int16_t az = (int16_t)((raw[4] << 8) | raw[5]);

    /* 2. Quantize +/-2g int16 (+/-16384 = 1g) -> int8 (+/-64 = 1g) */
    int8_t qx = clamp_i8(ax / 256);
    int8_t qy = clamp_i8(ay / 256);
    int8_t qz = clamp_i8(az / 256);

    /* Stream quantized samples over USART1 (115200 8N1) for PC data collection */
    printf("%d,%d,%d\r\n", (int)qx, (int)qy, (int)qz);

    /* 3. Shift sliding window [64, 3] left by 1 step and append newest sample */
    for (int i = 0; i < IMU_INPUT_SIZE - 3; i++) {
        imu_win[i] = imu_win[i + 3];
    }
    imu_win[IMU_INPUT_SIZE - 3] = qx;
    imu_win[IMU_INPUT_SIZE - 2] = qy;
    imu_win[IMU_INPUT_SIZE - 1] = qz;

    /* 4. Run INT8 1D-CNN inference every 4 samples (~80 ms) */
    hop++;
    if (hop >= 4) {
        hop = 0;
        static const char *labels[NUM_CLASSES] = {
            "STILL  ", "SHAKE X", "SHAKE Y", "SHAKE Z"
        };
        int8_t logits[NUM_CLASSES];
        uint32_t t0 = DWT->CYCCNT;
        int cls = tiny_cnn_infer(imu_win, logits);
        uint32_t us = (DWT->CYCCNT - t0) / 72;

        snprintf(line, sizeof(line), "ACT: %s [%d]   ", labels[cls], cls);
        OLED_ShowString(2, 0, line);

        snprintf(line, sizeof(line), "OUT:%d,%d,%d,%d       ",
                 logits[0], logits[1], logits[2], logits[3]);
        OLED_ShowString(4, 0, line);

        snprintf(line, sizeof(line), "T:%lu.%02luMS I:%d,%d  ",
                 (unsigned long)(us / 1000), (unsigned long)((us % 1000) / 10),
                 (int)qx, (int)qy);
        OLED_ShowString(6, 0, line);
    }

    HAL_Delay(20);
  }
  /* USER CODE END 3 */
}

/**
  * @brief System Clock Configuration
  * @retval None
  */
void SystemClock_Config(void)
{
  RCC_OscInitTypeDef RCC_OscInitStruct = {0};
  RCC_ClkInitTypeDef RCC_ClkInitStruct = {0};

  /** Initializes the RCC Oscillators according to the specified parameters
  * in the RCC_OscInitTypeDef structure.
  */
  RCC_OscInitStruct.OscillatorType = RCC_OSCILLATORTYPE_HSE;
  RCC_OscInitStruct.HSEState = RCC_HSE_ON;
  RCC_OscInitStruct.HSEPredivValue = RCC_HSE_PREDIV_DIV1;
  RCC_OscInitStruct.HSIState = RCC_HSI_ON;
  RCC_OscInitStruct.PLL.PLLState = RCC_PLL_ON;
  RCC_OscInitStruct.PLL.PLLSource = RCC_PLLSOURCE_HSE;
  RCC_OscInitStruct.PLL.PLLMUL = RCC_PLL_MUL9;
  if (HAL_RCC_OscConfig(&RCC_OscInitStruct) != HAL_OK)
  {
    Error_Handler();
  }

  /** Initializes the CPU, AHB and APB buses clocks
  */
  RCC_ClkInitStruct.ClockType = RCC_CLOCKTYPE_HCLK|RCC_CLOCKTYPE_SYSCLK
                              |RCC_CLOCKTYPE_PCLK1|RCC_CLOCKTYPE_PCLK2;
  RCC_ClkInitStruct.SYSCLKSource = RCC_SYSCLKSOURCE_PLLCLK;
  RCC_ClkInitStruct.AHBCLKDivider = RCC_SYSCLK_DIV1;
  RCC_ClkInitStruct.APB1CLKDivider = RCC_HCLK_DIV2;
  RCC_ClkInitStruct.APB2CLKDivider = RCC_HCLK_DIV1;

  if (HAL_RCC_ClockConfig(&RCC_ClkInitStruct, FLASH_LATENCY_2) != HAL_OK)
  {
    Error_Handler();
  }
}

/* USER CODE BEGIN 4 */

/* USER CODE END 4 */

/**
  * @brief  This function is executed in case of error occurrence.
  * @retval None
  */
void Error_Handler(void)
{
  /* USER CODE BEGIN Error_Handler_Debug */
  /* User can add his own implementation to report the HAL error return state */
  __disable_irq();
  while (1)
  {
  }
  /* USER CODE END Error_Handler_Debug */
}
#ifdef USE_FULL_ASSERT
/**
  * @brief  Reports the name of the source file and the source line number
  *         where the assert_param error has occurred.
  * @param  file: pointer to the source file name
  * @param  line: assert_param error line source number
  * @retval None
  */
void assert_failed(uint8_t *file, uint32_t line)
{
  /* USER CODE BEGIN 6 */
  /* User can add his own implementation to report the file name and line number,
     ex: printf("Wrong parameters value: file %s on line %d\r\n", file, line) */
  /* USER CODE END 6 */
}
#endif /* USE_FULL_ASSERT */
