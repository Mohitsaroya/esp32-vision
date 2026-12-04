#include "wifi.h"
#include "local_config.h"

#include <stdlib.h>
#include <string.h>

#include "esp_log.h"
#include "esp_event.h"
#include "esp_netif.h"
#include "esp_timer.h"
#include "esp_wifi.h"
#include "nvs_flash.h"

static const char *TAG = "WIFI";

// Set to 1 to print a scan of nearby APs (SSID, channel, RSSI, auth mode)
// before connecting. Useful for diagnosing why the home router won't join.
#define WIFI_DEBUG_SCAN   0

// Reconnect backoff: 500 ms * attempt number, capped at 5 s. Never gives up,
// so the camera recovers on its own if the router reboots.
#define RETRY_STEP_MS     500
#define RETRY_MAX_MS      5000

static int s_retry = 0;
static esp_timer_handle_t s_retry_timer = NULL;

static void retry_timer_cb(void *arg)
{
    esp_wifi_connect();
}

static void schedule_reconnect(void)
{
    s_retry++;

    int delay_ms = s_retry * RETRY_STEP_MS;
    if (delay_ms > RETRY_MAX_MS) {
        delay_ms = RETRY_MAX_MS;
    }

    ESP_LOGW(TAG, "Retry #%d in %d ms", s_retry, delay_ms);

    esp_timer_stop(s_retry_timer);   // harmless if not running
    esp_timer_start_once(s_retry_timer, (uint64_t)delay_ms * 1000);
}

#if WIFI_DEBUG_SCAN
static void log_scan_results(void)
{
    // The event task has a small stack, so keep the records on the heap.
    uint16_t n = 20;
    wifi_ap_record_t *recs = calloc(n, sizeof(wifi_ap_record_t));

    if (recs == NULL) {
        ESP_LOGW(TAG, "No memory for scan results");
        esp_wifi_clear_ap_list();
        return;
    }

    if (esp_wifi_scan_get_ap_records(&n, recs) != ESP_OK) {
        ESP_LOGW(TAG, "Could not read scan results");
        free(recs);
        return;
    }

    ESP_LOGI(TAG, "Scan found %d APs:", n);
    for (int i = 0; i < n; i++) {
        ESP_LOGI(TAG, "  SSID=%-24s ch=%2d rssi=%4d auth=%d",
                 (const char *)recs[i].ssid,
                 recs[i].primary,
                 recs[i].rssi,
                 recs[i].authmode);
    }
    free(recs);
    // auth: 0=open 1=WEP 2=WPA 3=WPA2 4=WPA/WPA2 5=WPA2-Enterprise
    //       6=WPA3 7=WPA2/WPA3
}
#endif

static void wifi_event_handler(void *arg,
                               esp_event_base_t event_base,
                               int32_t event_id,
                               void *event_data)
{
    if (event_base == WIFI_EVENT &&
        event_id == WIFI_EVENT_STA_START) {

#if WIFI_DEBUG_SCAN
        // Non-blocking scan; we connect from the SCAN_DONE event below.
        wifi_scan_config_t sc = {0};
        sc.show_hidden = true;

        if (esp_wifi_scan_start(&sc, false) != ESP_OK) {
            ESP_LOGW(TAG, "Scan failed to start, connecting directly");
            esp_wifi_connect();
        }
#else
        ESP_LOGI(TAG, "Connecting to Wi-Fi...");
        esp_wifi_connect();
#endif

    } else if (event_base == WIFI_EVENT &&
               event_id == WIFI_EVENT_SCAN_DONE) {

#if WIFI_DEBUG_SCAN
        log_scan_results();
        ESP_LOGI(TAG, "Connecting to Wi-Fi...");
        esp_wifi_connect();
#endif

    } else if (event_base == WIFI_EVENT &&
               event_id == WIFI_EVENT_STA_CONNECTED) {

        ESP_LOGI(TAG, "Associated with AP, waiting for IP...");

    } else if (event_base == WIFI_EVENT &&
               event_id == WIFI_EVENT_STA_DISCONNECTED) {

        wifi_event_sta_disconnected_t *event =
            (wifi_event_sta_disconnected_t *)event_data;

        ESP_LOGW(TAG, "Disconnected. Reason: %d", event->reason);

        schedule_reconnect();

    } else if (event_base == IP_EVENT &&
               event_id == IP_EVENT_STA_GOT_IP) {

        ip_event_got_ip_t *event = (ip_event_got_ip_t *)event_data;

        s_retry = 0;

        ESP_LOGI(TAG, "Connected to Wi-Fi");
        ESP_LOGI(TAG, "IP address: " IPSTR,
                 IP2STR(&event->ip_info.ip));
    }
}

esp_err_t wifi_init(void)
{
    ESP_LOGI(TAG, "Initializing Wi-Fi...");

    esp_err_t err = nvs_flash_init();

    if (err == ESP_ERR_NVS_NO_FREE_PAGES ||
        err == ESP_ERR_NVS_NEW_VERSION_FOUND) {

        ESP_ERROR_CHECK(nvs_flash_erase());
        err = nvs_flash_init();
    }

    if (err != ESP_OK) {
        return err;
    }

    ESP_ERROR_CHECK(esp_netif_init());

    ESP_ERROR_CHECK(esp_event_loop_create_default());

    esp_netif_create_default_wifi_sta();

    // One-shot timer used for reconnect backoff (keeps the event loop free).
    const esp_timer_create_args_t timer_args = {
        .callback = retry_timer_cb,
        .name = "wifi_retry",
    };
    ESP_ERROR_CHECK(esp_timer_create(&timer_args, &s_retry_timer));

    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();

    ESP_ERROR_CHECK(esp_wifi_init(&cfg));

    ESP_ERROR_CHECK(
        esp_event_handler_register(
            WIFI_EVENT,
            ESP_EVENT_ANY_ID,
            &wifi_event_handler,
            NULL
        )
    );

    ESP_ERROR_CHECK(
        esp_event_handler_register(
            IP_EVENT,
            IP_EVENT_STA_GOT_IP,
            &wifi_event_handler,
            NULL
        )
    );

    wifi_config_t wifi_config = {0};

    strncpy((char *)wifi_config.sta.ssid,
            WIFI_SSID,
            sizeof(wifi_config.sta.ssid) - 1);

    strncpy((char *)wifi_config.sta.password,
            WIFI_PASSWORD,
            sizeof(wifi_config.sta.password) - 1);

    // Permissive settings: accept whatever security the AP offers
    // (WPA2, WPA/WPA2, WPA2/WPA3 mixed) instead of filtering.
    wifi_config.sta.threshold.authmode = WIFI_AUTH_OPEN;
    wifi_config.sta.pmf_cfg.capable    = true;
    wifi_config.sta.pmf_cfg.required   = false;

    // Scan all channels and pick the strongest AP with this SSID.
    wifi_config.sta.channel     = 0;
    wifi_config.sta.scan_method = WIFI_ALL_CHANNEL_SCAN;
    wifi_config.sta.sort_method = WIFI_CONNECT_AP_BY_SIGNAL;

    ESP_ERROR_CHECK(
        esp_wifi_set_mode(WIFI_MODE_STA)
    );

    ESP_ERROR_CHECK(
        esp_wifi_set_config(WIFI_IF_STA, &wifi_config)
    );

    ESP_ERROR_CHECK(
        esp_wifi_start()
    );

    // Disable modem sleep: lower latency and fewer stalls while streaming.
    ESP_ERROR_CHECK(
        esp_wifi_set_ps(WIFI_PS_NONE)
    );

    ESP_LOGI(TAG, "Wi-Fi initialization complete");

    return ESP_OK;
}