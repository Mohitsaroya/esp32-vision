
#ifndef CAMERA_H
#define CAMERA_H

#include "esp_camera.h"
#include "esp_err.h"

/**
 * Initialize the ESP32-CAM using the configuration in camera.c.
 * Returns ESP_OK on success or an error from the camera driver.
 */
esp_err_t camera_init(void);

/**
 * Capture a JPEG frame. The returned buffer is owned by the camera driver;
 * the caller must release it with camera_return_frame() when finished.
 * Returns NULL if capture fails.
 */
camera_fb_t *camera_capture(void);

/**
 * Return a captured frame buffer to the camera driver. Does nothing for NULL.
 */
void camera_return_frame(camera_fb_t *frame);

/**
 * Deinitialize the camera and return the driver's result.
 */
esp_err_t camera_deinit(void);

#endif
