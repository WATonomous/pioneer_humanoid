#include "AS5600.h"

#define AS5600_ADDR (0x36U << 1) // HAL wants the 8-bit address
#define AS5600_REG_STATUS 0x0BU
#define AS5600_REG_RAW_ANGLE 0x0CU // 12-bit, big-endian: 0x0C high, 0x0D low

#define AS5600_STATUS_MD (1U << 5) // magnet detected
#define AS5600_STATUS_ML (1U << 4) // magnet too weak
#define AS5600_STATUS_MH (1U << 3) // magnet too strong

#define AS5600_I2C_TIMEOUT_MS 10U

static bool AS5600_Read(I2C_HandleTypeDef* hi2c, uint8_t reg, uint8_t* buf, uint16_t len) {
  return HAL_I2C_Mem_Read(hi2c, AS5600_ADDR, reg, I2C_MEMADD_SIZE_8BIT, buf, len,
                          AS5600_I2C_TIMEOUT_MS) == HAL_OK;
}

bool AS5600_ReadRawAngle(I2C_HandleTypeDef* hi2c, uint16_t* raw) {
  uint8_t buf[2];

  if (!AS5600_Read(hi2c, AS5600_REG_RAW_ANGLE, buf, sizeof(buf))) {
    return false;
  }

  *raw = (uint16_t)(((buf[0] & 0x0FU) << 8) | buf[1]);
  return true;
}

bool AS5600_ReadMagnetStatus(I2C_HandleTypeDef* hi2c, AS5600_MagnetStatus* status) {
  uint8_t reg;

  if (!AS5600_Read(hi2c, AS5600_REG_STATUS, &reg, 1)) {
    return false;
  }

  if (reg & AS5600_STATUS_MD) {
    *status = AS5600_MAGNET_OK;
  } else if (reg & AS5600_STATUS_ML) {
    *status = AS5600_MAGNET_TOO_WEAK;
  } else if (reg & AS5600_STATUS_MH) {
    *status = AS5600_MAGNET_TOO_STRONG;
  } else {
    *status = AS5600_MAGNET_NONE;
  }

  return true;
}
