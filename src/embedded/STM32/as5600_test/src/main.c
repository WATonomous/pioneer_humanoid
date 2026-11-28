// AS5600 encoder bring-up on a NUCLEO-G474RE: prints raw angle, degrees and magnet status at
// 10 Hz on the ST-Link VCP (LPUART1, 115200).
// Wiring: SCL=PB8 (D15), SDA=PB9 (D14), 3V3, GND. Add 4.7k pull-ups if the breakout lacks them.
// Runs on the reset-default 16 MHz HSI, so no clock setup is needed.
#include "AS5600.h"

#include <stdio.h>

I2C_HandleTypeDef hi2c1;
UART_HandleTypeDef hlpuart1;

static const char* const magnetNames[] = {
    [AS5600_MAGNET_NONE] = "NONE",
    [AS5600_MAGNET_OK] = "OK",
    [AS5600_MAGNET_TOO_WEAK] = "TOO FAR",
    [AS5600_MAGNET_TOO_STRONG] = "TOO CLOSE",
};

static void Error_Handler(void) {
  __disable_irq();
  while (1) {
  }
}

static void MX_I2C1_Init(void) {
  hi2c1.Instance = I2C1;
  hi2c1.Init.Timing = 0x30420F13; // 100 kHz from a 16 MHz I2C clock (RM0440 timing table)
  hi2c1.Init.AddressingMode = I2C_ADDRESSINGMODE_7BIT;
  if (HAL_I2C_Init(&hi2c1) != HAL_OK) {
    Error_Handler();
  }
}

static void MX_LPUART1_UART_Init(void) {
  hlpuart1.Instance = LPUART1;
  hlpuart1.Init.BaudRate = 115200;
  hlpuart1.Init.WordLength = UART_WORDLENGTH_8B;
  hlpuart1.Init.StopBits = UART_STOPBITS_1;
  hlpuart1.Init.Parity = UART_PARITY_NONE;
  hlpuart1.Init.Mode = UART_MODE_TX_RX;
  hlpuart1.Init.HwFlowCtl = UART_HWCONTROL_NONE;
  if (HAL_UART_Init(&hlpuart1) != HAL_OK) {
    Error_Handler();
  }
}

void HAL_I2C_MspInit(I2C_HandleTypeDef* hi2c) {
  GPIO_InitTypeDef GPIO_InitStruct = {0};

  if (hi2c->Instance == I2C1) {
    __HAL_RCC_GPIOB_CLK_ENABLE();
    GPIO_InitStruct.Pin = GPIO_PIN_8 | GPIO_PIN_9; // I2C1_SCL, I2C1_SDA
    GPIO_InitStruct.Mode = GPIO_MODE_AF_OD;
    GPIO_InitStruct.Pull = GPIO_NOPULL;
    GPIO_InitStruct.Speed = GPIO_SPEED_FREQ_LOW;
    GPIO_InitStruct.Alternate = GPIO_AF4_I2C1;
    HAL_GPIO_Init(GPIOB, &GPIO_InitStruct);

    __HAL_RCC_I2C1_CLK_ENABLE();
  }
}

void HAL_UART_MspInit(UART_HandleTypeDef* huart) {
  GPIO_InitTypeDef GPIO_InitStruct = {0};

  if (huart->Instance == LPUART1) {
    __HAL_RCC_LPUART1_CLK_ENABLE();
    __HAL_RCC_GPIOA_CLK_ENABLE();
    GPIO_InitStruct.Pin = GPIO_PIN_2 | GPIO_PIN_3; // LPUART1_TX, LPUART1_RX
    GPIO_InitStruct.Mode = GPIO_MODE_AF_PP;
    GPIO_InitStruct.Pull = GPIO_NOPULL;
    GPIO_InitStruct.Speed = GPIO_SPEED_FREQ_LOW;
    GPIO_InitStruct.Alternate = GPIO_AF12_LPUART1;
    HAL_GPIO_Init(GPIOA, &GPIO_InitStruct);
  }
}

// Drives HAL_GetTick, which HAL_Delay and the I2C/UART timeouts use.
void SysTick_Handler(void) {
  HAL_IncTick();
}

int main(void) {
  HAL_Init();
  MX_LPUART1_UART_Init();
  MX_I2C1_Init();

  while (1) {
    AS5600_MagnetStatus magnet;
    uint16_t raw;
    char msg[64];
    int len;

    if (AS5600_ReadMagnetStatus(&hi2c1, &magnet) && AS5600_ReadRawAngle(&hi2c1, &raw)) {
      // Centi-degrees keeps printf integer-only.
      uint32_t centiDegrees = (uint32_t)raw * 36000U / AS5600_RAW_ANGLE_COUNTS;
      len = snprintf(msg, sizeof(msg), "raw=%4u  deg=%lu.%02lu  magnet=%s\r\n", raw,
                     centiDegrees / 100U, centiDegrees % 100U, magnetNames[magnet]);
    } else {
      len = snprintf(msg, sizeof(msg), "I2C error (check wiring/pull-ups/address)\r\n");
    }

    HAL_UART_Transmit(&hlpuart1, (uint8_t*)msg, (uint16_t)len, 50);
    HAL_Delay(100);
  }
}
