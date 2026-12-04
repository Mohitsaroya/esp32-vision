#include "tcp_client.h"

#include <string.h>
#include <unistd.h>
#include <errno.h>
#include <fcntl.h>
#include <stdatomic.h>
#include <sys/select.h>

#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#include "lwip/sockets.h"
#include "lwip/inet.h"
#include "lwip/tcp.h"
#include "local_config.h"

static const char *TAG = "TCP";

#define SERVER_IP    DEPTH_SERVER_IP
#define SERVER_PORT  DEPTH_SERVER_PORT

#define CONNECT_TIMEOUT_MS     5000
#define FRAME_SEND_TIMEOUT_MS  5000   // whole frame (header + JPEG)

// Written by the sender task, read/reset by the stats task.
static atomic_uint wait_count;        // select() waits entered (events, not incidents)
static atomic_uint wait_us;           // cumulative time spent in those waits
static atomic_uint timeout_count;     // frames abandoned at the deadline
static atomic_uint late_count;        // payload fully accepted by the TCP stack
                                      // after the frame deadline (not "reached the PC")
static atomic_uint connect_attempts;
static atomic_uint connect_fails;

void tcp_client_take_stats(tcp_stats_t *out)
{
    out->waits            = atomic_exchange(&wait_count, 0);
    out->wait_ms          = atomic_exchange(&wait_us, 0) / 1000;
    out->timeouts         = atomic_exchange(&timeout_count, 0);
    out->late_frames      = atomic_exchange(&late_count, 0);
    out->connect_attempts = atomic_exchange(&connect_attempts, 0);
    out->connect_fails    = atomic_exchange(&connect_fails, 0);
}

// Send all bytes before deadline_us (esp_timer time).
// *sent_out: bytes accepted by the stack, valid on failure too.
// *done_us:  timestamp taken right after the final send() returned
//            (0 if the buffer was not fully sent).
static esp_err_t send_all(int sock, const uint8_t *data, size_t len,
                          int64_t deadline_us, size_t *sent_out,
                          int64_t *done_us)
{
    size_t total_sent = 0;
    *sent_out = 0;
    *done_us = 0;

    while (total_sent < len) {
        // Enforce the deadline on every iteration, not only after a stall.
        if (esp_timer_get_time() >= deadline_us) {
            return ESP_ERR_TIMEOUT;
        }

        int sent = send(sock, data + total_sent, len - total_sent, 0);

        if (sent > 0) {
            total_sent += sent;
            *sent_out = total_sent;
            if (total_sent == len) {
                *done_us = esp_timer_get_time();
            }
            continue;
        }

        if (sent == 0) {
            ESP_LOGE(TAG, "send() returned 0");
            return ESP_FAIL;
        }

        int e = errno;

        if (e == EINTR) {
            continue;
        }

        if (e != EAGAIN && e != EWOULDBLOCK) {
            ESP_LOGE(TAG, "Send failed: errno=%d (%s)", e, strerror(e));
            return ESP_FAIL;
        }

        // Socket buffer full: wait for writability within the remaining budget.
        int64_t wait_start = esp_timer_get_time();
        int64_t remaining = deadline_us - wait_start;

        if (remaining <= 0) {
            return ESP_ERR_TIMEOUT;
        }

        fd_set write_fds;
        FD_ZERO(&write_fds);
        FD_SET(sock, &write_fds);

        struct timeval tv = {
            .tv_sec  = (long)(remaining / 1000000),
            .tv_usec = (long)(remaining % 1000000),
        };

        atomic_fetch_add(&wait_count, 1);
        int r = select(sock + 1, NULL, &write_fds, NULL, &tv);
        int se = errno;   // capture before any other call can change it
        atomic_fetch_add(&wait_us,
                         (unsigned)(esp_timer_get_time() - wait_start));

        if (r > 0) {
            if (FD_ISSET(sock, &write_fds)) {
                continue;
            }
            ESP_LOGE(TAG, "select() returned without our socket ready");
            return ESP_FAIL;
        }

        if (r == 0) {
            return ESP_ERR_TIMEOUT;
        }

        if (se == EINTR) {
            continue;   // deadline is re-checked at the top of the loop
        }

        ESP_LOGE(TAG, "select failed: errno=%d (%s)", se, strerror(se));
        return ESP_FAIL;
    }

    return ESP_OK;
}

// One connection attempt with a bounded wait. Returns a connected,
// non-blocking socket, or -1 on failure. The caller owns retry/backoff.
int tcp_client_connect(void)
{
    atomic_fetch_add(&connect_attempts, 1);

    struct sockaddr_in server_addr = {
        .sin_family = AF_INET,
        .sin_port = htons(SERVER_PORT),
    };

    if (inet_pton(AF_INET, SERVER_IP, &server_addr.sin_addr) != 1) {
        ESP_LOGE(TAG, "Invalid server address: %s", SERVER_IP);
        atomic_fetch_add(&connect_fails, 1);
        return -1;
    }

    int sock = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (sock < 0) {
        ESP_LOGE(TAG, "Socket creation failed: errno=%d (%s)",
                 errno, strerror(errno));
        atomic_fetch_add(&connect_fails, 1);
        return -1;
    }

    int flags = fcntl(sock, F_GETFL, 0);
    if (flags < 0 || fcntl(sock, F_SETFL, flags | O_NONBLOCK) < 0) {
        ESP_LOGE(TAG, "Failed to set non-blocking: errno=%d (%s)",
                 errno, strerror(errno));
        goto fail;
    }

    ESP_LOGI(TAG, "Connecting to %s:%d", SERVER_IP, SERVER_PORT);

    int rc = connect(sock, (struct sockaddr *)&server_addr,
                     sizeof(server_addr));

    if (rc < 0 && errno != EINPROGRESS) {
        ESP_LOGW(TAG, "Connect failed: errno=%d (%s)", errno, strerror(errno));
        goto fail;
    }

    if (rc < 0) {
        int64_t deadline_us =
            esp_timer_get_time() + (int64_t)CONNECT_TIMEOUT_MS * 1000;

        while (1) {
            int64_t remaining = deadline_us - esp_timer_get_time();
            if (remaining <= 0) {
                ESP_LOGW(TAG, "Connect timed out after %d ms",
                         CONNECT_TIMEOUT_MS);
                goto fail;
            }

            fd_set write_fds;
            FD_ZERO(&write_fds);
            FD_SET(sock, &write_fds);

            struct timeval tv = {
                .tv_sec  = (long)(remaining / 1000000),
                .tv_usec = (long)(remaining % 1000000),
            };

            int r = select(sock + 1, NULL, &write_fds, NULL, &tv);
            int se = errno;

            if (r > 0) {
                if (FD_ISSET(sock, &write_fds)) {
                    break;
                }
                ESP_LOGW(TAG, "Connect select returned without socket ready");
                goto fail;
            }
            if (r == 0) {
                ESP_LOGW(TAG, "Connect timed out after %d ms",
                         CONNECT_TIMEOUT_MS);
                goto fail;
            }
            if (se == EINTR) {
                continue;
            }
            ESP_LOGW(TAG, "Connect select failed: errno=%d (%s)",
                     se, strerror(se));
            goto fail;
        }

        int so_err = 0;
        socklen_t so_len = sizeof(so_err);

        if (getsockopt(sock, SOL_SOCKET, SO_ERROR, &so_err, &so_len) < 0) {
            ESP_LOGW(TAG, "getsockopt(SO_ERROR) failed: errno=%d (%s)",
                     errno, strerror(errno));
            goto fail;
        }
        if (so_err != 0) {
            ESP_LOGW(TAG, "Connect failed: errno=%d (%s)",
                     so_err, strerror(so_err));
            goto fail;
        }
    }

    ESP_LOGI(TAG, "TCP connection established");

    int nodelay = 1;
    if (setsockopt(sock, IPPROTO_TCP, TCP_NODELAY,
                   &nodelay, sizeof(nodelay)) < 0) {
        ESP_LOGW(TAG, "TCP_NODELAY failed: errno=%d (%s)",
                 errno, strerror(errno));
    }

    return sock;

fail:
    atomic_fetch_add(&connect_fails, 1);
    close(sock);
    return -1;
}

// Send one JPEG frame with a 4-byte big-endian length header.
//
// CONTRACT: on any non-ESP_OK return the stream may be mid-frame and is
// unusable. The connection is shut down here and the caller MUST close it
// (tcp_client_close) and reconnect before sending again.
//
// "OK" means the local TCP stack accepted every byte, not that the receiver
// got or decoded the frame. Compare with receiver-side counters.
esp_err_t tcp_client_send_frame(int sock, const uint8_t *data, size_t len)
{
    if (sock < 0 || data == NULL || len == 0 || len > UINT32_MAX) {
        return ESP_ERR_INVALID_ARG;
    }

    int64_t deadline_us =
        esp_timer_get_time() + (int64_t)FRAME_SEND_TIMEOUT_MS * 1000;

    uint32_t frame_size = htonl((uint32_t)len);
    size_t hdr_sent = 0, body_sent = 0;
    int64_t hdr_done_us = 0, body_done_us = 0;
    const char *phase = "header";

    esp_err_t err = send_all(sock, (const uint8_t *)&frame_size,
                             sizeof(frame_size), deadline_us,
                             &hdr_sent, &hdr_done_us);

    if (err == ESP_OK) {
        phase = "payload";
        err = send_all(sock, data, len, deadline_us,
                       &body_sent, &body_done_us);
    }

    if (err != ESP_OK) {
        if (err == ESP_ERR_TIMEOUT) {
            atomic_fetch_add(&timeout_count, 1);
        }
        ESP_LOGW(TAG, "Frame send %s during %s: header %u/%u B, payload %u/%u B",
                 err == ESP_ERR_TIMEOUT ? "timed out" : "failed", phase,
                 (unsigned)hdr_sent, (unsigned)sizeof(frame_size),
                 (unsigned)body_sent, (unsigned)len);
        shutdown(sock, SHUT_RDWR);   // receiver sees EOF instead of hanging
        return err;
    }

    // Frame completed intact. Record whether the final send() returned after
    // the deadline; the stream stays valid either way.
    if (body_done_us > deadline_us) {
        atomic_fetch_add(&late_count, 1);
    }

    return ESP_OK;
}

void tcp_client_close(int sock)
{
    if (sock >= 0) {
        close(sock);
        ESP_LOGI(TAG, "TCP connection closed");
    }
}