#ifndef TCP_CLIENT_H
#define TCP_CLIENT_H

#include <stddef.h>
#include <stdint.h>
#include "esp_err.h"

typedef struct {
    unsigned waits;             // select() waits entered (events, not incidents)
    unsigned wait_ms;           // cumulative ms spent in those waits
    unsigned timeouts;          // frame sends abandoned at the deadline
    unsigned late_frames;       // payload accepted by TCP stack after the deadline
    unsigned connect_attempts;
    unsigned connect_fails;
} tcp_stats_t;

/**
 * Attempt one bounded TCP connection to the configured stream server.
 * Returns a connected non-blocking socket, or -1 on failure.
 * The caller owns the socket and is responsible for closing it.
 */
int tcp_client_connect(void);

/**
 * Send one frame as a 4-byte big-endian length followed by its payload.
 * Returns ESP_OK if the local TCP stack accepts the complete frame.
 * On failure, the stream may be incomplete: close the socket and reconnect
 * before sending another frame.
 */
esp_err_t tcp_client_send_frame(
    int sock,
    const uint8_t *data,
    size_t len
);

/** Close a socket returned by tcp_client_connect(); ignores negative values. */
void tcp_client_close(int sock);

/**
 * Copy the accumulated counters to out and reset them.
 * out must not be NULL. Call from a single stats-collection task.
 */
void tcp_client_take_stats(tcp_stats_t *out);

#endif