#ifndef AS5600_H
#define AS5600_H

#include <stdbool.h>
#include <stdint.h>
#include <stm32g4xx_hal.h>

#ifdef __cplusplus
extern "C" {
#endif

#define AS5600_RAW_ANGLE_COUNTS 4096U

typedef enum {
  AS5600_MAGNET_NONE,
  AS5600_MAGNET_OK,
  AS5600_MAGNET_TOO_WEAK,
  AS5600_MAGNET_TOO_STRONG,
} AS5600_MagnetStatus;

bool AS5600_ReadRawAngle(I2C_HandleTypeDef* hi2c, uint16_t* raw);
bool AS5600_ReadMagnetStatus(I2C_HandleTypeDef* hi2c, AS5600_MagnetStatus* status);

#ifdef __cplusplus
}
#endif

#endif /* AS5600_H */
