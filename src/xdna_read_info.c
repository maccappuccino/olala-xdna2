#define _POSIX_C_SOURCE 200809L
#include <drm/amdxdna_accel.h>
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/ioctl.h>
#include <time.h>
#include <unistd.h>

static int get(int fd, uint32_t type, void *value, uint32_t size) {
    struct amdxdna_drm_get_info query = {
        .param = type, .buffer_size = size, .buffer = (uintptr_t) value,
    };
    return ioctl(fd, DRM_IOCTL_AMDXDNA_GET_INFO, &query) == 0 ? 0 : errno;
}

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : "/dev/accel/accel0";
    const long samples = argc > 2 ? strtol(argv[2], NULL, 10) : 1;
    if (samples < 1) {
        return EXIT_FAILURE;
    }
    const int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        perror(path);
        return EXIT_FAILURE;
    }
    struct amdxdna_drm_query_aie_metadata meta = {0};
    int err = get(fd, DRM_AMDXDNA_QUERY_AIE_METADATA, &meta, sizeof(meta));
    printf("{\"geometry_errno\":%d,\"columns\":%u,\"rows\":%u,\"compute_rows\":%u,"
           "\"memory_rows\":%u,\"shim_rows\":%u,\"core_dma\":%u,\"memory_dma\":%u,\"shim_dma\":%u}\n",
           err, meta.cols, meta.rows, meta.core.row_count, meta.mem.row_count,
           meta.shim.row_count, meta.core.dma_channel_count, meta.mem.dma_channel_count,
           meta.shim.dma_channel_count);
    for (long i = 0; i < samples; ++i) {
        struct amdxdna_drm_query_clock_metadata clock = {0};
        struct amdxdna_drm_get_power_mode mode = {0};
        struct amdxdna_drm_get_resource_info res = {0};
        struct amdxdna_drm_query_sensor sensor[2] = {0};
        struct timespec stamp;
        clock_gettime(CLOCK_MONOTONIC, &stamp);
        const int ce = get(fd, DRM_AMDXDNA_QUERY_CLOCK_METADATA, &clock, sizeof(clock));
        const int me = get(fd, DRM_AMDXDNA_GET_POWER_MODE, &mode, sizeof(mode));
        const int re = get(fd, DRM_AMDXDNA_QUERY_RESOURCE_INFO, &res, sizeof(res));
        const int se = get(fd, DRM_AMDXDNA_QUERY_SENSORS, sensor, sizeof(sensor));
        printf("{\"time_ns\":%lld,\"clock_errno\":%d,\"mp_mhz\":%u,\"h_mhz\":%u,"
               "\"mode_errno\":%d,\"mode\":%u,\"resource_errno\":%d,\"h_max\":%llu,"
               "\"tops_max_resource\":%llu,\"tops_curr_resource\":%llu,"
               "\"sensor_errno\":%d,\"sensors\":[[%u,%u,%d],[%u,%u,%d]]}\n",
               (long long) stamp.tv_sec * 1000000000 + stamp.tv_nsec, ce,
               clock.mp_npu_clock.freq_mhz, clock.h_clock.freq_mhz, me, mode.power_mode,
               re, (unsigned long long) res.npu_clk_max, (unsigned long long) res.npu_tops_max,
               (unsigned long long) res.npu_tops_curr, se,
               sensor[0].type, sensor[0].input, sensor[0].unitm,
               sensor[1].type, sensor[1].input, sensor[1].unitm);
        fflush(stdout);
        if (i + 1 < samples) {
            nanosleep(&(const struct timespec) { .tv_nsec = 100000000 }, NULL);
        }
    }
    close(fd);
    return EXIT_SUCCESS;
}
