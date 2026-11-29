// D104 G12b: is peer access available at all on this Windows/ROCm pair?
//
// Queries only - no data is moved. That matters because the direct device-to-
// device copy path (ggml_cuda_Memcpy2DPeerAsync with peer copies enabled) put
// four GPU watchdog recoveries on the machine on 2026-09-27 (D104 7.22), so the
// capability question must be answered without provoking the same traffic.
//
// Build (same recipe as the other D104 probes):
//   clang++ -x hip --offload-arch=gfx1201 -O2 -std=gnu++17 -D__HIP_PLATFORM_AMD__=1 \
//     -isystem "C:/Program Files/AMD/ROCm/7.2/include" \
//     scripts/research/d104_p2p_capability_probe.hip -o build_logs/d104-p2p-capability.exe

#include <hip/hip_runtime.h>

#include <cstdio>

static const char * err_name(hipError_t e) {
    const char * name = hipGetErrorName(e);
    return name != nullptr ? name : "?";
}

int main() {
    int devices = 0;
    if (hipGetDeviceCount(&devices) != hipSuccess) {
        printf("hipGetDeviceCount failed: %s\n", err_name(hipGetLastError()));
        return 1;
    }

    int runtime_version = 0;
    int driver_version  = 0;
    (void) hipRuntimeGetVersion(&runtime_version);
    (void) hipDriverGetVersion(&driver_version);
    printf("devices=%d hip_runtime=%d hip_driver=%d\n", devices, runtime_version, driver_version);

    for (int d = 0; d < devices; ++d) {
        hipDeviceProp_t props = {};
        if (hipGetDeviceProperties(&props, d) != hipSuccess) {
            printf("dev%d: hipGetDeviceProperties failed\n", d);
            continue;
        }
        printf("dev%d %s arch=%s\n", d, props.name, props.gcnArchName);
    }

    for (int src = 0; src < devices; ++src) {
        for (int dst = 0; dst < devices; ++dst) {
            if (src == dst) {
                continue;
            }
            int can_access = -1;
            const hipError_t q = hipDeviceCanAccessPeer(&can_access, src, dst);
            printf("canAccessPeer(%d->%d) err=%d(%s) can=%d\n",
                   src, dst, (int) q, err_name(q), can_access);
            if (q == hipSuccess && can_access == 1) {
                (void) hipSetDevice(src);
                const hipError_t e = hipDeviceEnablePeerAccess(dst, 0);
                printf("  enablePeerAccess(%d->%d) err=%d(%s)\n", src, dst, (int) e, err_name(e));
            }
            int atomic_supported = -1;
            const hipError_t a = hipDeviceGetP2PAttribute(
                &atomic_supported, hipDevP2PAttrNativeAtomicSupported, src, dst);
            printf("  p2pAttr(%d->%d) native_atomic err=%d(%s) val=%d\n",
                   src, dst, (int) a, err_name(a), atomic_supported);
        }
    }

    (void) hipDeviceSynchronize();
    printf("probe done (no copies were issued)\n");
    return 0;
}
