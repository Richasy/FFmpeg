/*
 * HTTP reconnect error propagation test
 *
 * This file is part of FFmpeg.
 *
 * FFmpeg is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * FFmpeg is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with FFmpeg; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA
 */

#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <string.h>

#include "libavformat/avio.h"
#include "libavformat/network.h"
#include "libavutil/avstring.h"
#include "libavutil/dict.h"
#include "libavutil/error.h"
#include "libavutil/mem.h"
#include "libavutil/opt.h"
#include "libavutil/thread.h"
#include "libavutil/time.h"

#define IO_TIMEOUT_US 3000000
#define PARTIAL_BODY "12345678"

typedef struct HTTPReconnectServer {
    int listener;
    int result;
} HTTPReconnectServer;

static int wait_socket_timeout(int fd, int write, int64_t timeout_us)
{
    AVIOInterruptCB interrupt = { 0 };

    return ff_network_wait_fd_timeout(fd, write, timeout_us, &interrupt);
}

static int wait_socket(int fd, int write)
{
    return wait_socket_timeout(fd, write, IO_TIMEOUT_US);
}

static int accept_client(int listener)
{
    int client;
    int ret = wait_socket(listener, 0);

    if (ret < 0)
        return ret;

    client = accept(listener, NULL, NULL);
    if (client < 0)
        return ff_neterrno();
    if (ff_socket_nonblock(client, 1) < 0) {
        closesocket(client);
        return AVERROR(EIO);
    }
    return client;
}

static int read_request(int client, char *request, size_t capacity)
{
    size_t length = 0;

    while (length + 1 < capacity) {
        int ret = wait_socket(client, 0);
        int received;

        if (ret < 0)
            return ret;

        received = recv(client, request + length,
                        (int)(capacity - length - 1), 0);
        if (received < 0)
            return ff_neterrno();
        if (!received)
            return AVERROR_EOF;

        length += received;
        request[length] = '\0';
        if (strstr(request, "\r\n\r\n"))
            return 0;
    }

    return AVERROR(ENOSPC);
}

static int write_bytes(int client, const char *data, size_t remaining)
{
    while (remaining) {
        int ret = wait_socket(client, 1);
        int written;

        if (ret < 0)
            return ret;

        written = send(client, data, (int)remaining, MSG_NOSIGNAL);
        if (written < 0)
            return ff_neterrno();
        if (!written)
            return AVERROR(EIO);

        data += written;
        remaining -= written;
    }

    return 0;
}

static int write_response(int client, const char *response)
{
    return write_bytes(client, response, strlen(response));
}

static void *serve_http(void *opaque)
{
    static const char partial_response[] =
        "HTTP/1.1 200 OK\r\n"
        "Content-Length: 64\r\n"
        "Accept-Ranges: bytes\r\n"
        "Connection: keep-alive\r\n"
        "\r\n"
        PARTIAL_BODY;
    static const char forbidden_response[] =
        "HTTP/1.1 403 Forbidden\r\n"
        "Content-Length: 0\r\n"
        "Connection: close\r\n"
        "\r\n";
    HTTPReconnectServer *server = opaque;
    int result = 0;

    for (int request_index = 0; request_index < 2; request_index++) {
        char request[4096] = "";
        int client = accept_client(server->listener);

        if (client < 0) {
            result = client;
            break;
        }

        result = read_request(client, request, sizeof(request));
        if (result >= 0 && request_index == 1 &&
            !av_stristr(request, "\r\nRange: bytes=8-"))
            result = AVERROR_INVALIDDATA;
        if (result >= 0) {
            result = write_response(client, request_index == 0
                                    ? partial_response
                                    : forbidden_response);
        }

        closesocket(client);
        if (result < 0)
            break;
    }

    closesocket(server->listener);
    server->result = result;
    return NULL;
}

static int open_listener(int *port)
{
    struct sockaddr_in address = {
        .sin_family = AF_INET,
        .sin_addr.s_addr = htonl(INADDR_LOOPBACK),
    };
    socklen_t address_length = sizeof(address);
    int listener = ff_socket(AF_INET, SOCK_STREAM, 0, NULL);
    int ret;

    if (listener < 0)
        return listener;
    ret = ff_listen(listener, (struct sockaddr *)&address,
                    sizeof(address), NULL);
    if (ret < 0)
        goto fail;
    if (getsockname(listener, (struct sockaddr *)&address,
                    &address_length) < 0) {
        ret = ff_neterrno();
        goto fail;
    }

    *port = ntohs(address.sin_port);
    return listener;

fail:
    closesocket(listener);
    return ret;
}

static int test_reconnect_propagates_403(void)
{
    HTTPReconnectServer server = { .listener = -1 };
    AVDictionary *options = NULL;
    AVIOContext *input = NULL;
    pthread_t server_thread;
    char url[128];
    uint8_t buffer[32];
    int port;
    int ret;

    server.listener = open_listener(&port);
    if (server.listener < 0) {
        ret = server.listener;
        goto done;
    }

    ret = pthread_create(&server_thread, NULL, serve_http, &server);
    if (ret) {
        ret = AVERROR(ret);
        closesocket(server.listener);
        goto done;
    }

    snprintf(url, sizeof(url), "http://127.0.0.1:%d/stream", port);
    av_dict_set(&options, "multiple_requests", "1", 0);
    av_dict_set(&options, "reconnect", "1", 0);
    av_dict_set(&options, "reconnect_delay_max", "0", 0);
    av_dict_set(&options, "rw_timeout", "3000000", 0);
    ret = avio_open2(&input, url, AVIO_FLAG_READ, NULL, &options);
    av_dict_free(&options);
    if (ret >= 0) {
        do {
            ret = avio_read(input, buffer, sizeof(buffer));
        } while (ret > 0);
        avio_closep(&input);
    }

    pthread_join(server_thread, NULL);
    if (server.result < 0) {
        fprintf(stderr, "HTTP fixture failed: %s\n",
                av_err2str(server.result));
        ret = server.result;
    } else if (ret != AVERROR_HTTP_FORBIDDEN) {
        fprintf(stderr, "Expected HTTP 403, got %s\n", av_err2str(ret));
        ret = AVERROR_INVALIDDATA;
    } else {
        ret = 0;
    }

done:
    av_dict_free(&options);
    avio_closep(&input);
    return ret;
}

static void *serve_force_reconnect_fresh_socket(void *opaque)
{
    static const char first_headers_and_prefix[] =
        "HTTP/1.1 206 Partial Content\r\n"
        "Content-Range: bytes 0-63/64\r\n"
        "Content-Length: 64\r\n"
        "Accept-Ranges: bytes\r\n"
        "Connection: keep-alive\r\n"
        "\r\n"
        "01234567";
    static const char second_response[] =
        "HTTP/1.1 206 Partial Content\r\n"
        "Content-Range: bytes 8-63/64\r\n"
        "Content-Length: 56\r\n"
        "Connection: close\r\n"
        "\r\n"
        "89abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ01";
    HTTPReconnectServer *server = opaque;
    char request[4096] = "";
    int client1 = -1;
    int client2 = -1;
    int result = 0;

    client1 = accept_client(server->listener);
    if (client1 < 0) {
        result = client1;
        goto out;
    }
    result = read_request(client1, request, sizeof(request));
    if (result >= 0)
        result = write_response(client1, first_headers_and_prefix);
    if (result < 0)
        goto out;

    /* Keep client1 open without closing it. A forced reconnect must bypass
     * soft-seek on client1 and open a brand-new connection (client2). */
    if (wait_socket_timeout(server->listener, 0, 220000) == AVERROR(ETIMEDOUT)) {
        /* If the client stayed in soft-seek draining client1, feed garbage so
         * the bug is exposed deterministically. */
        char filler[56];
        memset(filler, 'X', sizeof(filler));
        write_bytes(client1, filler, sizeof(filler));
        result = AVERROR(ETIMEDOUT);
        goto out;
    }

    client2 = accept(server->listener, NULL, NULL);
    if (client2 < 0) {
        result = ff_neterrno();
        goto out;
    }
    if (ff_socket_nonblock(client2, 1) < 0) {
        result = AVERROR(EIO);
        goto out;
    }

    memset(request, 0, sizeof(request));
    result = read_request(client2, request, sizeof(request));
    if (result >= 0 && !av_stristr(request, "\r\nRange: bytes=8-"))
        result = AVERROR_INVALIDDATA;
    if (result >= 0)
        result = write_response(client2, second_response);

out:
    if (client2 >= 0)
        closesocket(client2);
    if (client1 >= 0)
        closesocket(client1);
    closesocket(server->listener);
    server->result = result;
    return NULL;
}

static int test_force_reconnect_skips_soft_seek(void)
{
    static const char expected[64] =
        "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ01";
    HTTPReconnectServer server = { .listener = -1 };
    AVDictionary *options = NULL;
    AVIOContext *input = NULL;
    pthread_t server_thread;
    char url[128];
    uint8_t received[64] = { 0 };
    int total = 0;
    int port;
    int ret;

    server.listener = open_listener(&port);
    if (server.listener < 0)
        return server.listener;

    ret = pthread_create(&server_thread, NULL, serve_force_reconnect_fresh_socket, &server);
    if (ret) {
        closesocket(server.listener);
        return AVERROR(ret);
    }

    snprintf(url, sizeof(url), "http://127.0.0.1:%d/stream", port);
    av_dict_set(&options, "multiple_requests", "1", 0);
    av_dict_set(&options, "short_seek_size", "4096", 0);
    av_dict_set(&options, "reconnect", "1", 0);
    av_dict_set(&options, "reconnect_delay_max", "0", 0);
    av_dict_set(&options, "rw_timeout", "120000", 0);
    ret = avio_open2(&input, url, AVIO_FLAG_READ, NULL, &options);
    av_dict_free(&options);
    if (ret >= 0) {
        while (total < (int)sizeof(received)) {
            ret = avio_read(input, received + total, sizeof(received) - total);
            if (ret <= 0)
                break;
            total += ret;
        }
        avio_closep(&input);
    }

    pthread_join(server_thread, NULL);
    if (server.result < 0) {
        fprintf(stderr, "Force-reconnect fixture failed: %s\n",
                av_err2str(server.result));
        return server.result;
    }
    if (total != 64 || memcmp(received, expected, 64)) {
        fprintf(stderr, "Force-reconnect read mismatch (total=%d)\n", total);
        return AVERROR_INVALIDDATA;
    }
    return 0;
}

typedef struct RedirectOriginServer {
    int listener;
    int cdn_port;
    int requests;
    int result;
} RedirectOriginServer;

static void *serve_redirect_origin(void *opaque)
{
    RedirectOriginServer *server = opaque;
    int result = 0;

    for (int i = 0; i < 2; i++) {
        char request[4096] = "";
        char response[512];
        int client = accept_client(server->listener);

        if (client < 0) {
            result = client;
            break;
        }
        result = read_request(client, request, sizeof(request));
        if (result >= 0 && !av_strstart(request, "GET /origin ", NULL))
            result = AVERROR_INVALIDDATA;
        if (result >= 0 && i == 1 && !av_stristr(request, "\r\nRange: bytes=32-"))
            result = AVERROR_INVALIDDATA;
        if (result >= 0) {
            snprintf(response, sizeof(response),
                     "HTTP/1.1 302 Found\r\n"
                     "Location: http://127.0.0.1:%d/%s\r\n"
                     "Content-Length: 0\r\n"
                     "Connection: close\r\n"
                     "\r\n",
                     server->cdn_port, i == 0 ? "cdn-1" : "cdn-2");
            result = write_response(client, response);
            server->requests++;
        }
        closesocket(client);
        if (result < 0)
            break;
    }

    closesocket(server->listener);
    server->result = result;
    return NULL;
}

static void *serve_redirect_cdn(void *opaque)
{
    HTTPReconnectServer *server = opaque;
    char request[4096] = "";
    char body1[64];
    char body2[32];
    int client1 = -1;
    int client2 = -1;
    int result = 0;

    memset(body1, 'A', sizeof(body1));
    memset(body2, 'B', sizeof(body2));

    client1 = accept_client(server->listener);
    if (client1 < 0) {
        result = client1;
        goto out;
    }
    result = read_request(client1, request, sizeof(request));
    if (result >= 0 && !av_strstart(request, "GET /cdn-1 ", NULL))
        result = AVERROR_INVALIDDATA;
    if (result >= 0) {
        static const char hdr1[] =
            "HTTP/1.1 206 Partial Content\r\n"
            "Content-Range: bytes 0-63/64\r\n"
            "Content-Length: 64\r\n"
            "Accept-Ranges: bytes\r\n"
            "Connection: keep-alive\r\n"
            "\r\n";
        result = write_response(client1, hdr1);
        if (result >= 0)
            result = write_bytes(client1, body1, sizeof(body1));
    }
    if (result < 0)
        goto out;

    /* Accept the second CDN request after origin re-resolution. If the client
     * mistakenly soft-sought on client1, it would write GET /origin to client1
     * instead of connecting to origin then opening client2. */
    client2 = accept_client(server->listener);
    if (client2 < 0) {
        result = client2;
        goto out;
    }
    memset(request, 0, sizeof(request));
    result = read_request(client2, request, sizeof(request));
    if (result >= 0 && (!av_strstart(request, "GET /cdn-2 ", NULL) ||
                        !av_stristr(request, "\r\nRange: bytes=32-")))
        result = AVERROR_INVALIDDATA;
    if (result >= 0) {
        static const char hdr2[] =
            "HTTP/1.1 206 Partial Content\r\n"
            "Content-Range: bytes 32-63/64\r\n"
            "Content-Length: 32\r\n"
            "Connection: close\r\n"
            "\r\n";
        result = write_response(client2, hdr2);
        if (result >= 0)
            result = write_bytes(client2, body2, sizeof(body2));
    }

out:
    if (client2 >= 0)
        closesocket(client2);
    if (client1 >= 0)
        closesocket(client1);
    closesocket(server->listener);
    server->result = result;
    return NULL;
}

static int test_redirect_seek_does_not_reuse_cdn_socket(void)
{
    RedirectOriginServer origin = { .listener = -1 };
    HTTPReconnectServer cdn = { .listener = -1 };
    AVDictionary *options = NULL;
    AVIOContext *input = NULL;
    pthread_t origin_thread;
    pthread_t cdn_thread;
    char url[128];
    uint8_t buf[32] = { 0 };
    int origin_port, cdn_port;
    int ret;

    origin.listener = open_listener(&origin_port);
    if (origin.listener < 0)
        return origin.listener;
    cdn.listener = open_listener(&cdn_port);
    if (cdn.listener < 0) {
        closesocket(origin.listener);
        return cdn.listener;
    }
    origin.cdn_port = cdn_port;

    if ((ret = pthread_create(&origin_thread, NULL, serve_redirect_origin, &origin)) != 0) {
        closesocket(origin.listener);
        closesocket(cdn.listener);
        return AVERROR(ret);
    }
    if ((ret = pthread_create(&cdn_thread, NULL, serve_redirect_cdn, &cdn)) != 0) {
        closesocket(cdn.listener);
        pthread_join(origin_thread, NULL);
        return AVERROR(ret);
    }

    snprintf(url, sizeof(url), "http://127.0.0.1:%d/origin", origin_port);
    av_dict_set(&options, "multiple_requests", "1", 0);
    av_dict_set(&options, "seekable", "1", 0);
    av_dict_set(&options, "short_seek_size", "4096", 0);
    av_dict_set(&options, "rw_timeout", "3000000", 0);
    ret = avio_open2(&input, url, AVIO_FLAG_READ | AVIO_FLAG_DIRECT, NULL, &options);
    av_dict_free(&options);
    if (ret >= 0) {
        int n = avio_read(input, buf, 8);
        if (n != 8 || memcmp(buf, "AAAAAAAA", 8))
            ret = AVERROR_INVALIDDATA;
        if (ret >= 0) {
            int64_t pos = avio_seek(input, 32, SEEK_SET);
            if (pos != 32) {
                fprintf(stderr, "Redirect seek failed: pos=%" PRId64 "\n", pos);
                ret = pos < 0 ? (int)pos : AVERROR_INVALIDDATA;
            }
        }
        if (ret >= 0) {
            int got = 0;
            while (got < 32) {
                int n = avio_read(input, buf + got, 32 - got);
                if (n <= 0)
                    break;
                got += n;
            }
            if (got != 32 || memcmp(buf, "BBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBB", 32)) {
                fprintf(stderr, "Redirect read after seek mismatch: got=%d\n", got);
                ret = AVERROR_INVALIDDATA;
            }
        }
        avio_closep(&input);
    }

    pthread_join(origin_thread, NULL);
    pthread_join(cdn_thread, NULL);
    if (origin.result < 0) {
        fprintf(stderr, "Redirect origin failed: %s\n", av_err2str(origin.result));
        return origin.result;
    }
    if (cdn.result < 0) {
        fprintf(stderr, "Redirect cdn failed: %s\n", av_err2str(cdn.result));
        return cdn.result;
    }
    if (origin.requests != 2) {
        fprintf(stderr, "Expected 2 origin requests, got %d\n", origin.requests);
        return AVERROR_INVALIDDATA;
    }
    return ret < 0 ? ret : 0;
}

static void *serve_retry_after_503(void *opaque)
{
    static const char response[] =
        "HTTP/1.1 503 Service Unavailable\r\n"
        "Retry-After: 3\r\n"
        "Content-Length: 0\r\n"
        "Connection: close\r\n"
        "\r\n";
    HTTPReconnectServer *server = opaque;
    char request[4096] = "";
    int client = accept_client(server->listener);
    int result = 0;

    if (client < 0) {
        result = client;
    } else {
        result = read_request(client, request, sizeof(request));
        if (result >= 0)
            result = write_response(client, response);
        closesocket(client);
    }
    closesocket(server->listener);
    server->result = result;
    return NULL;
}

static int test_reconnect_delay_total_max_not_exceeded(void)
{
    HTTPReconnectServer server = { .listener = -1 };
    AVDictionary *options = NULL;
    AVIOContext *input = NULL;
    pthread_t server_thread;
    char url[128];
    int64_t started;
    int port, ret;

    server.listener = open_listener(&port);
    if (server.listener < 0)
        return server.listener;
    ret = pthread_create(&server_thread, NULL, serve_retry_after_503, &server);
    if (ret) {
        closesocket(server.listener);
        return AVERROR(ret);
    }

    snprintf(url, sizeof(url), "http://127.0.0.1:%d/limited", port);
    av_dict_set(&options, "reconnect_on_http_error", "503", 0);
    av_dict_set(&options, "reconnect_delay_max", "10", 0);
    av_dict_set(&options, "reconnect_delay_total_max", "1", 0);
    av_dict_set(&options, "respect_retry_after", "1", 0);
    av_dict_set(&options, "rw_timeout", "3000000", 0);
    started = av_gettime_relative();
    ret = avio_open2(&input, url, AVIO_FLAG_READ, NULL, &options);
    av_dict_free(&options);
    avio_closep(&input);
    pthread_join(server_thread, NULL);

    if (server.result < 0) {
        fprintf(stderr, "Retry-After fixture failed: %s\n", av_err2str(server.result));
        return server.result;
    }
    if (ret != AVERROR_HTTP_SERVER_ERROR) {
        fprintf(stderr, "Expected 503 server error, got %s\n", av_err2str(ret));
        return AVERROR_INVALIDDATA;
    }
    if (av_gettime_relative() - started >= 1500000) {
        fprintf(stderr, "Retry-After exceeded reconnect_delay_total_max budget\n");
        return AVERROR_INVALIDDATA;
    }
    return 0;
}

static int always_interrupt(void *opaque)
{
    return 1;
}

static int test_interrupt_does_not_retry(void)
{
    AVIOInterruptCB interrupt = { .callback = always_interrupt };
    AVDictionary *options = NULL;
    AVIOContext *input = NULL;
    int64_t started;
    int ret;

    av_dict_set(&options, "reconnect_on_network_error", "1", 0);
    av_dict_set(&options, "reconnect_delay_max", "5", 0);
    av_dict_set(&options, "reconnect_max_retries", "3", 0);
    started = av_gettime_relative();
    ret = avio_open2(&input, "http://127.0.0.1:1/cancelled", AVIO_FLAG_READ, &interrupt, &options);
    av_dict_free(&options);
    avio_closep(&input);

    if (ret != AVERROR_EXIT) {
        fprintf(stderr, "Expected AVERROR_EXIT on interrupt, got %s\n", av_err2str(ret));
        return AVERROR_INVALIDDATA;
    }
    if (av_gettime_relative() - started >= 1000000) {
        fprintf(stderr, "Interrupted open unexpectedly retried\n");
        return AVERROR_INVALIDDATA;
    }
    return 0;
}

typedef struct HardSeekRollbackServer {
    int listener_a;
    int listener_b;
    int port_b;
    int result;
} HardSeekRollbackServer;

static void *hard_seek_rollback_origin_a(void *arg)
{
    HardSeekRollbackServer *srv = arg;
    char req[4096], resp[1024];
    int c1 = accept_client(srv->listener_a);
    if (c1 < 0) { srv->result = c1; return NULL; }
    int ret = read_request(c1, req, sizeof(req));
    if (ret < 0) { closesocket(c1); srv->result = ret; return NULL; }
    snprintf(resp, sizeof(resp),
             "HTTP/1.1 200 OK\r\nContent-Length: 200000\r\nAccept-Ranges: bytes\r\nConnection: keep-alive\r\n\r\n"
             "0123456789abcdef0123456789abcdef");
    ret = write_bytes(c1, resp, strlen(resp));
    if (ret < 0) { closesocket(c1); srv->result = ret; return NULL; }

    int c2 = accept_client(srv->listener_a);
    if (c2 < 0) { closesocket(c1); srv->result = c2; return NULL; }
    ret = read_request(c2, req, sizeof(req));
    if (ret < 0) { closesocket(c2); closesocket(c1); srv->result = ret; return NULL; }
    snprintf(resp, sizeof(resp),
             "HTTP/1.1 302 Found\r\nLocation: http://127.0.0.1:%d/cdn-b\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
             srv->port_b);
    ret = write_bytes(c2, resp, strlen(resp));
    closesocket(c2);
    if (ret < 0) { closesocket(c1); srv->result = ret; return NULL; }

    closesocket(c1);
    srv->result = ret;
    return NULL;
}

static void *hard_seek_rollback_origin_b(void *arg)
{
    HardSeekRollbackServer *srv = arg;
    char req[4096];
    const char *resp = "HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
    int cb = accept_client(srv->listener_b);
    if (cb < 0) return NULL;
    if (read_request(cb, req, sizeof(req)) >= 0)
        write_bytes(cb, resp, strlen(resp));
    closesocket(cb);
    return NULL;
}

static int test_hard_seek_rollback_restores_location_and_exports_http_code(void)
{
    HardSeekRollbackServer srv = { .listener_a = -1, .listener_b = -1, .result = 0 };
    pthread_t ta, tb;
    int port_a = 0, port_b = 0;
    char url_a[128];
    AVDictionary *options = NULL;
    AVIOContext *input = NULL;
    uint8_t buf[8];
    uint8_t *loc = NULL;
    int64_t http_code = 0;
    int ret;

    srv.listener_a = open_listener(&port_a);
    srv.listener_b = open_listener(&port_b);
    if (srv.listener_a < 0 || srv.listener_b < 0)
        return AVERROR(EIO);
    srv.port_b = port_b;

    pthread_create(&ta, NULL, hard_seek_rollback_origin_a, &srv);
    pthread_create(&tb, NULL, hard_seek_rollback_origin_b, &srv);

    snprintf(url_a, sizeof(url_a), "http://127.0.0.1:%d/origin-a", port_a);
    av_dict_set(&options, "multiple_requests", "1", 0);
    av_dict_set(&options, "seekable", "1", 0);
    av_dict_set(&options, "short_seek_size", "4096", 0);
    av_dict_set(&options, "rw_timeout", "3000000", 0);
    ret = avio_open2(&input, url_a, AVIO_FLAG_READ | AVIO_FLAG_DIRECT, NULL, &options);
    av_dict_free(&options);
    if (ret < 0) goto fail;

    if (av_opt_get_int(input, "http_code", AV_OPT_SEARCH_CHILDREN, &http_code) < 0 || http_code != 200) {
        fprintf(stderr, "Expected exported http_code=200, got %" PRId64 "\n", http_code);
        ret = AVERROR_INVALIDDATA;
        goto fail;
    }

    if (avio_read_partial(input, buf, sizeof(buf)) <= 0) {
        ret = AVERROR(EIO);
        goto fail;
    }

    /* Hard seek (>32 KiB AVIO short-seek threshold) hits 302 -> origin B 403;
     * rollback restores old_hd on A and must restore location to A. */
    int64_t sret = avio_seek(input, 131072, SEEK_SET);
    if (sret >= 0) {
        fprintf(stderr, "Expected failed hard seek to origin B, got %" PRId64 "\n", sret);
        ret = AVERROR_INVALIDDATA;
        goto fail;
    }
    if (av_opt_get_int(input, "http_code", AV_OPT_SEARCH_CHILDREN, &http_code) < 0 || http_code != 403) {
        fprintf(stderr, "Expected exported http_code=403 after failed seek (sret=%" PRId64 " %s, seekable=%d), got %" PRId64 "\n",
                sret, av_err2str((int)sret), input->seekable, http_code);
        ret = AVERROR_INVALIDDATA;
        goto fail;
    }
    if (av_opt_get(input, "location", AV_OPT_SEARCH_CHILDREN, &loc) < 0 || !loc || strcmp((const char *)loc, url_a) != 0) {
        fprintf(stderr, "Expected location restored to %s, got %s\n", url_a, loc ? (const char *)loc : "(null)");
        av_free(loc);
        ret = AVERROR_INVALIDDATA;
        goto fail;
    }
    av_free(loc);
    ret = 0;

fail:
    avio_closep(&input);
    pthread_join(ta, NULL);
    pthread_join(tb, NULL);
    closesocket(srv.listener_a);
    closesocket(srv.listener_b);
    return ret < 0 ? ret : srv.result;
}

typedef struct HeaderlessEOFServer {
    int listener;
    int unknown_length;
    int recover_after;   /* 0 = never recover; >0 = recover on this reconnect index */
    int max_reconnects;  /* 0 = accept until wakeup */
    int reconnects;
    int result;
    FFNetWakeup wakeup;
} HeaderlessEOFServer;

static void *serve_headerless_eof(void *opaque)
{
    static const char initial_known_len[] =
        "HTTP/1.1 200 OK\r\n"
        "Content-Length: 64\r\n"
        "Accept-Ranges: bytes\r\n"
        "Connection: close\r\n"
        "\r\n"
        "01234567";
    static const char initial_chunked_truncated[] =
        "HTTP/1.1 200 OK\r\n"
        "Transfer-Encoding: chunked\r\n"
        "Accept-Ranges: bytes\r\n"
        "Connection: close\r\n"
        "\r\n"
        "10\r\n01234567";
    static const char recovery_response[] =
        "HTTP/1.1 206 Partial Content\r\n"
        "Content-Range: bytes 8-63/64\r\n"
        "Content-Length: 56\r\n"
        "Connection: close\r\n"
        "\r\n"
        "89abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ01";
    HeaderlessEOFServer *server = opaque;
    char request[4096] = "";
    int client = accept_client(server->listener);
    int result = 0;

    if (client < 0) {
        result = client;
        goto out;
    }

    result = read_request(client, request, sizeof(request));
    if (result >= 0) {
        result = write_response(client, server->unknown_length
                                ? initial_chunked_truncated
                                : initial_known_len);
    }
    closesocket(client);
    if (result < 0)
        goto out;

    while (!server->max_reconnects || server->reconnects < server->max_reconnects) {
        int wait_ret;

        if (server->max_reconnects) {
            client = accept_client(server->listener);
            if (client < 0) {
                result = client;
                break;
            }
        } else {
            do {
                wait_ret = ff_network_wait_fd_wakeup(server->listener, 0,
                                                     IO_TIMEOUT_US / 1000,
                                                     &server->wakeup);
            } while (wait_ret == AVERROR(EINTR));
            if (wait_ret == AVERROR_EXIT)
                break;
            if (wait_ret < 0) {
                result = wait_ret;
                break;
            }
            client = accept(server->listener, NULL, NULL);
            if (client < 0) {
                result = ff_neterrno();
                break;
            }
            if (ff_socket_nonblock(client, 1) < 0) {
                closesocket(client);
                result = AVERROR(EIO);
                break;
            }
        }

        server->reconnects++;
        memset(request, 0, sizeof(request));
        result = read_request(client, request, sizeof(request));
        if (result >= 0 && !av_stristr(request, "\r\nRange: bytes=8-"))
            result = AVERROR_INVALIDDATA;
        if (result >= 0 && server->recover_after &&
            server->reconnects == server->recover_after) {
            result = write_response(client, recovery_response);
        }
        closesocket(client);
        if (result < 0 || (server->recover_after &&
                           server->reconnects == server->recover_after))
            break;
    }

out:
    closesocket(server->listener);
    server->result = result;
    return NULL;
}

static int test_reconnect_recovers_headerless_eof(void)
{
    static const char expected[64] =
        "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ01";
    HeaderlessEOFServer server = {
        .listener = -1,
        .recover_after = 2,
        .max_reconnects = 2,
    };
    AVDictionary *options = NULL;
    AVIOContext *input = NULL;
    pthread_t server_thread;
    char url[128];
    uint8_t received[64] = { 0 };
    int total = 0;
    int port, ret;

    server.listener = open_listener(&port);
    if (server.listener < 0)
        return server.listener;

    ret = pthread_create(&server_thread, NULL, serve_headerless_eof, &server);
    if (ret) {
        closesocket(server.listener);
        return AVERROR(ret);
    }

    snprintf(url, sizeof(url), "http://127.0.0.1:%d/stream", port);
    av_dict_set(&options, "reconnect", "1", 0);
    av_dict_set(&options, "reconnect_delay_max", "1", 0);
    av_dict_set(&options, "reconnect_max_retries", "2", 0);
    av_dict_set(&options, "rw_timeout", "3000000", 0);
    ret = avio_open2(&input, url, AVIO_FLAG_READ, NULL, &options);
    av_dict_free(&options);
    if (ret >= 0) {
        while (total < (int)sizeof(received)) {
            ret = avio_read(input, received + total, sizeof(received) - total);
            if (ret <= 0)
                break;
            total += ret;
        }
        avio_closep(&input);
    }

    pthread_join(server_thread, NULL);
    if (server.result < 0) {
        fprintf(stderr, "Headerless EOF recovery fixture failed: %s\n",
                av_err2str(server.result));
        return server.result;
    }
    if (server.reconnects != 2) {
        fprintf(stderr, "Expected 2 reconnect attempts, got %d\n", server.reconnects);
        return AVERROR_INVALIDDATA;
    }
    if (total != 64 || memcmp(received, expected, 64)) {
        fprintf(stderr, "Headerless EOF recovery read mismatch (total=%d, ret=%s)\n",
                total, av_err2str(ret));
        return AVERROR_INVALIDDATA;
    }
    return 0;
}

static int test_reconnect_exhausted_headerless_eof_returns_eio(void)
{
    HeaderlessEOFServer server = {
        .listener = -1,
        .unknown_length = 1,
        .recover_after = 0,
        .max_reconnects = 2,
    };
    AVDictionary *options = NULL;
    AVIOContext *input = NULL;
    pthread_t server_thread;
    char url[128];
    uint8_t buffer[32];
    int port, ret;

    server.listener = open_listener(&port);
    if (server.listener < 0)
        return server.listener;

    ret = pthread_create(&server_thread, NULL, serve_headerless_eof, &server);
    if (ret) {
        closesocket(server.listener);
        return AVERROR(ret);
    }

    snprintf(url, sizeof(url), "http://127.0.0.1:%d/stream", port);
    av_dict_set(&options, "reconnect", "1", 0);
    av_dict_set(&options, "reconnect_delay_max", "1", 0);
    av_dict_set(&options, "reconnect_max_retries", "2", 0);
    av_dict_set(&options, "rw_timeout", "3000000", 0);
    ret = avio_open2(&input, url, AVIO_FLAG_READ, NULL, &options);
    av_dict_free(&options);
    if (ret >= 0) {
        do {
            ret = avio_read(input, buffer, sizeof(buffer));
        } while (ret > 0);
        avio_closep(&input);
    }

    pthread_join(server_thread, NULL);
    if (server.result < 0) {
        fprintf(stderr, "Headerless EOF exhaustion fixture failed: %s\n",
                av_err2str(server.result));
        return server.result;
    }
    if (server.reconnects != 2) {
        fprintf(stderr, "Expected 2 exhausted reconnect attempts, got %d\n",
                server.reconnects);
        return AVERROR_INVALIDDATA;
    }
    if (ret != AVERROR(EIO)) {
        fprintf(stderr, "Expected AVERROR(EIO) on exhausted headerless EOF, got %s\n",
                av_err2str(ret));
        return AVERROR_INVALIDDATA;
    }
    return 0;
}

static int test_reconnect_no_nested_network_error_retries(void)
{
    HeaderlessEOFServer server = {
        .listener = -1,
        .recover_after = 0,
        .max_reconnects = 0,
    };
    AVDictionary *options = NULL;
    AVIOContext *input = NULL;
    pthread_t server_thread;
    char url[128];
    uint8_t buffer[32];
    int port, ret;

    ret = ff_network_wakeup_open(&server.wakeup);
    if (ret < 0)
        return ret;
    server.listener = open_listener(&port);
    if (server.listener < 0) {
        ff_network_wakeup_close(&server.wakeup);
        return server.listener;
    }

    ret = pthread_create(&server_thread, NULL, serve_headerless_eof, &server);
    if (ret) {
        closesocket(server.listener);
        ff_network_wakeup_close(&server.wakeup);
        return AVERROR(ret);
    }

    snprintf(url, sizeof(url), "http://127.0.0.1:%d/stream", port);
    av_dict_set(&options, "reconnect", "1", 0);
    av_dict_set(&options, "reconnect_on_network_error", "1", 0);
    av_dict_set(&options, "reconnect_delay_max", "0", 0);
    av_dict_set(&options, "reconnect_max_retries", "1", 0);
    av_dict_set(&options, "rw_timeout", "3000000", 0);
    ret = avio_open2(&input, url, AVIO_FLAG_READ, NULL, &options);
    av_dict_free(&options);
    if (ret >= 0) {
        do {
            ret = avio_read(input, buffer, sizeof(buffer));
        } while (ret > 0);
        avio_closep(&input);
    }

    ff_network_wakeup_signal(&server.wakeup);
    pthread_join(server_thread, NULL);
    ff_network_wakeup_close(&server.wakeup);

    if (server.result < 0) {
        fprintf(stderr, "No-nested-retries fixture failed: %s\n",
                av_err2str(server.result));
        return server.result;
    }
    if (server.reconnects != 1) {
        fprintf(stderr, "Expected single reconnect attempt without nesting, got %d\n",
                server.reconnects);
        return AVERROR_INVALIDDATA;
    }
    if (ret != AVERROR(EIO)) {
        fprintf(stderr, "Expected AVERROR(EIO) after single reconnect attempt, got %s\n",
                av_err2str(ret));
        return AVERROR_INVALIDDATA;
    }
    return 0;
}

typedef struct StreamedReconnect503Server {
    int listener;
    int reconnects;
    int result;
} StreamedReconnect503Server;

static void *serve_streamed_503_accept_ranges(void *opaque)
{
    static const char initial_response[] =
        "HTTP/1.1 200 OK\r\n"
        "Content-Length: 64\r\n"
        "Connection: close\r\n"
        "\r\n"
        "01234567";
    static const char retryable_503_response[] =
        "HTTP/1.1 503 Service Unavailable\r\n"
        "Accept-Ranges: bytes\r\n"
        "Content-Length: 0\r\n"
        "Connection: close\r\n"
        "\r\n";
    static const char recovered_response[] =
        "HTTP/1.1 200 OK\r\n"
        "Content-Length: 16\r\n"
        "Connection: close\r\n"
        "\r\n"
        "RECOVERED_STREAM";
    StreamedReconnect503Server *server = opaque;
    int result = 0;

    for (int request_index = 0; request_index < 3; request_index++) {
        char request[4096] = "";
        int client = accept_client(server->listener);

        if (client < 0) {
            result = client;
            break;
        }

        result = read_request(client, request, sizeof(request));
        if (result >= 0 && request_index > 0) {
            server->reconnects++;
            if (av_stristr(request, "\r\nRange: bytes=8-") ||
                (av_stristr(request, "\r\nRange:") &&
                 !av_stristr(request, "\r\nRange: bytes=0-\r\n")))
                result = AVERROR_INVALIDDATA;
        }
        if (result >= 0) {
            const char *response = request_index == 0 ? initial_response
                                 : request_index == 1 ? retryable_503_response
                                 : recovered_response;
            result = write_response(client, response);
        }

        closesocket(client);
        if (result < 0)
            break;
    }

    closesocket(server->listener);
    server->result = result;
    return NULL;
}

static int test_reconnect_streamed_503_accept_ranges_preserves_target(void)
{
    static const char expected[] = "01234567RECOVERED_STREAM";
    StreamedReconnect503Server server = { .listener = -1 };
    AVDictionary *options = NULL;
    AVIOContext *input = NULL;
    pthread_t server_thread;
    char url[128];
    uint8_t received[32] = { 0 };
    int total = 0;
    int port, ret;

    server.listener = open_listener(&port);
    if (server.listener < 0)
        return server.listener;

    ret = pthread_create(&server_thread, NULL,
                         serve_streamed_503_accept_ranges, &server);
    if (ret) {
        closesocket(server.listener);
        return AVERROR(ret);
    }

    snprintf(url, sizeof(url), "http://127.0.0.1:%d/stream", port);
    av_dict_set(&options, "reconnect", "1", 0);
    av_dict_set(&options, "reconnect_streamed", "1", 0);
    av_dict_set(&options, "reconnect_on_http_error", "503", 0);
    av_dict_set(&options, "reconnect_delay_max", "1", 0);
    av_dict_set(&options, "reconnect_max_retries", "2", 0);
    av_dict_set(&options, "rw_timeout", "3000000", 0);
    ret = avio_open2(&input, url, AVIO_FLAG_READ, NULL, &options);
    av_dict_free(&options);
    if (ret >= 0) {
        if (input->seekable) {
            fprintf(stderr, "Expected streamed input (seekable=0), got %d\n",
                    input->seekable);
            ret = AVERROR_INVALIDDATA;
        } else {
            while (total < (int)sizeof(received)) {
                ret = avio_read(input, received + total,
                                sizeof(received) - total);
                if (ret <= 0)
                    break;
                total += ret;
            }
        }
        avio_closep(&input);
    }

    pthread_join(server_thread, NULL);
    if (server.result < 0) {
        fprintf(stderr, "Streamed 503 Accept-Ranges fixture failed: %s\n",
                av_err2str(server.result));
        return server.result;
    }
    if (server.reconnects != 2) {
        fprintf(stderr, "Expected 2 streamed reconnect attempts, got %d\n",
                server.reconnects);
        return AVERROR_INVALIDDATA;
    }
    if (ret != AVERROR_EOF || total != (int)strlen(expected) ||
        memcmp(received, expected, strlen(expected))) {
        fprintf(stderr, "Streamed 503 recovery mismatch (total=%d, ret=%s)\n",
                total, av_err2str(ret));
        return AVERROR_INVALIDDATA;
    }
    return 0;
}

typedef struct InvalidContentRangeServer {
    int listener;
    int reconnects;
    int result;
    FFNetWakeup wakeup;
} InvalidContentRangeServer;

static void *serve_invalid_content_range(void *opaque)
{
    static const char initial_response[] =
        "HTTP/1.1 200 OK\r\n"
        "Content-Length: 64\r\n"
        "Accept-Ranges: bytes\r\n"
        "Connection: close\r\n"
        "\r\n"
        "01234567";
    static const char invalid_range_response[] =
        "HTTP/1.1 206 Partial Content\r\n"
        "Content-Range: bytes 10-5/64\r\n"
        "Content-Length: 56\r\n"
        "Connection: close\r\n"
        "\r\n";
    InvalidContentRangeServer *server = opaque;
    char request[4096] = "";
    int client = accept_client(server->listener);
    int result = 0;

    if (client < 0) {
        result = client;
        goto out;
    }

    result = read_request(client, request, sizeof(request));
    if (result >= 0)
        result = write_response(client, initial_response);
    closesocket(client);
    if (result < 0)
        goto out;

    for (;;) {
        int wait_ret;

        do {
            wait_ret = ff_network_wait_fd_wakeup(server->listener, 0,
                                                 IO_TIMEOUT_US / 1000,
                                                 &server->wakeup);
        } while (wait_ret == AVERROR(EINTR));
        if (wait_ret == AVERROR_EXIT)
            break;
        if (wait_ret < 0) {
            result = wait_ret;
            break;
        }

        client = accept(server->listener, NULL, NULL);
        if (client < 0) {
            result = ff_neterrno();
            break;
        }
        if (ff_socket_nonblock(client, 1) < 0) {
            closesocket(client);
            result = AVERROR(EIO);
            break;
        }

        server->reconnects++;
        memset(request, 0, sizeof(request));
        result = read_request(client, request, sizeof(request));
        if (result >= 0 && !av_stristr(request, "\r\nRange: bytes=8-"))
            result = AVERROR_INVALIDDATA;
        if (result >= 0)
            result = write_response(client, invalid_range_response);
        closesocket(client);
        if (result < 0)
            break;
    }

out:
    closesocket(server->listener);
    server->result = result;
    return NULL;
}

static int test_reconnect_invalid_content_range_stops_immediately(void)
{
    InvalidContentRangeServer server = { .listener = -1 };
    AVDictionary *options = NULL;
    AVIOContext *input = NULL;
    pthread_t server_thread;
    char url[128];
    uint8_t buffer[32];
    int port, ret;

    ret = ff_network_wakeup_open(&server.wakeup);
    if (ret < 0)
        return ret;
    server.listener = open_listener(&port);
    if (server.listener < 0) {
        ff_network_wakeup_close(&server.wakeup);
        return server.listener;
    }

    ret = pthread_create(&server_thread, NULL,
                         serve_invalid_content_range, &server);
    if (ret) {
        closesocket(server.listener);
        ff_network_wakeup_close(&server.wakeup);
        return AVERROR(ret);
    }

    snprintf(url, sizeof(url), "http://127.0.0.1:%d/stream", port);
    av_dict_set(&options, "reconnect", "1", 0);
    av_dict_set(&options, "reconnect_on_network_error", "1", 0);
    av_dict_set(&options, "reconnect_delay_max", "1", 0);
    av_dict_set(&options, "reconnect_max_retries", "2", 0);
    av_dict_set(&options, "rw_timeout", "3000000", 0);
    ret = avio_open2(&input, url, AVIO_FLAG_READ, NULL, &options);
    av_dict_free(&options);
    if (ret >= 0) {
        do {
            ret = avio_read(input, buffer, sizeof(buffer));
        } while (ret > 0);
        avio_closep(&input);
    }

    ff_network_wakeup_signal(&server.wakeup);
    pthread_join(server_thread, NULL);
    ff_network_wakeup_close(&server.wakeup);

    if (server.result < 0) {
        fprintf(stderr, "Invalid Content-Range fixture failed: %s\n",
                av_err2str(server.result));
        return server.result;
    }
    if (server.reconnects != 1) {
        fprintf(stderr, "Expected single reopen on invalid Content-Range, got %d\n",
                server.reconnects);
        return AVERROR_INVALIDDATA;
    }
    if (ret != AVERROR_INVALIDDATA) {
        fprintf(stderr, "Expected AVERROR_INVALIDDATA on invalid Content-Range, got %s\n",
                av_err2str(ret));
        return AVERROR_INVALIDDATA;
    }
    return 0;
}

int main(void)
{
    int ret;

    ret = ff_network_init();
    if (ret < 0)
        return 1;

    if ((ret = test_reconnect_propagates_403()) < 0 ||
        (ret = test_force_reconnect_skips_soft_seek()) < 0 ||
        (ret = test_redirect_seek_does_not_reuse_cdn_socket()) < 0 ||
        (ret = test_reconnect_delay_total_max_not_exceeded()) < 0 ||
        (ret = test_interrupt_does_not_retry()) < 0 ||
        (ret = test_hard_seek_rollback_restores_location_and_exports_http_code()) < 0 ||
        (ret = test_reconnect_recovers_headerless_eof()) < 0 ||
        (ret = test_reconnect_exhausted_headerless_eof_returns_eio()) < 0 ||
        (ret = test_reconnect_no_nested_network_error_retries()) < 0 ||
        (ret = test_reconnect_streamed_503_accept_ranges_preserves_target()) < 0 ||
        (ret = test_reconnect_invalid_content_range_stops_immediately()) < 0) {
        ff_network_close();
        return 1;
    }

    ff_network_close();
    return 0;
}
