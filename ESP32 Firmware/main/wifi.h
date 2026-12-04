#ifndef WIFI_H
#define WIFI_H

#include "esp_err.h"

/**
 * Initialize Wi-Fi in station mode and start connecting to the configured AP.
 * Connection and reconnection happen asynchronously through Wi-Fi events.
 * Returns an error if initialization fails.
 */
esp_err_t wifi_init(void);

#endif
