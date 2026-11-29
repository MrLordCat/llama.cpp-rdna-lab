// Read-only Windows ADL clock probe for D104. No driver settings are changed.
// Based on AMD's public ADL OverdriveN sample and ADLODNPerformanceStatus ABI.
// Build: g++ -O2 -std=c++17 scripts/research/d104_adl_clocks.cpp -o build_logs/d104-adl-clocks.exe
//
// Run initial discovery only while no GPU benchmark/server is active.
// Usage: d104-adl-clocks.exe [adapter-index samples interval-ms]
// PMLog sensor 1/2 values are GFX/MEM clocks in MHz (ADL SDK enum).

#include <windows.h>

#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <thread>
#include <vector>

struct performance_status {
    int core_clock;
    int memory_clock;
    int dcef_clock;
    int gfx_clock;
    int uvd_clock;
    int vce_clock;
    int gpu_activity_percent;
    int current_core_level;
    int current_memory_level;
    int current_dcef_level;
    int current_gfx_level;
    int uvd_level;
    int vce_level;
    int current_bus_speed;
    int current_bus_lanes;
    int maximum_bus_lanes;
    int vddc;
    int vddci;
};

struct adapter_info {
    int size;
    int index;
    char udid[256];
    int bus;
    int device;
    int function;
    int vendor;
    char name[256];
    char display[256];
    int present;
    int exists;
    char driver_path[256];
    char driver_path_ext[256];
    char pnp[256];
    int os_display_index;
};
static_assert(sizeof(adapter_info) == 1572);

struct pmlog_sensor {
    int supported;
    int value;
};
struct pmlog_output {
    int size;
    pmlog_sensor sensors[256];
};

using main_create = int (*)(void * (__stdcall *)(int), int);
using main_destroy = int (*)();
using adapter_count = int (*)(int *);
using status_get = int (*)(void *, int, performance_status *);
using main_create2 = int (*)(void * (__stdcall *)(int), int, void **);
using main_destroy2 = int (*)(void *);
using adapter_count2 = int (*)(void *, int *);
using adapter_info_get = int (*)(void *, adapter_info *, int);
using pmlog_support = int (*)(void *, int, int *, int);
using pmlog_sensors = int (*)(void *, int, int *, int **);
using pmlog_device_create = int (*)(void *, int, unsigned int *);
using pmlog_device_destroy = int (*)(void *, unsigned int);
using pmlog_start = int (*)(void *, int, int, int, int *, unsigned int *, void **, int);
using pmlog_read = int (*)(void *, int, int, int *, void **, pmlog_output *);
using pmlog_stop = int (*)(void *, int, unsigned int *);

static void * __stdcall adl_alloc(int bytes) {
    return std::malloc((size_t) bytes);
}

int main(int argc, char ** argv) {
    HMODULE dll = LoadLibraryW(L"atiadlxx.dll");
    if (!dll) {
        std::fprintf(stderr, "atiadlxx.dll unavailable\n");
        return 1;
    }
    const auto create = (main_create) GetProcAddress(dll, "ADL_Main_Control_Create");
    const auto destroy = (main_destroy) GetProcAddress(dll, "ADL_Main_Control_Destroy");
    const auto count = (adapter_count) GetProcAddress(dll, "ADL_Adapter_NumberOfAdapters_Get");
    const auto get = (status_get) GetProcAddress(dll, "ADL2_OverdriveN_PerformanceStatus_Get");
    if (!create || !destroy || !count || !get) {
        std::fprintf(stderr, "required ADL exports unavailable\n");
        FreeLibrary(dll);
        return 2;
    }
    const int init = create(adl_alloc, 1);
    if (init != 0) {
        std::fprintf(stderr, "ADL_Main_Control_Create=%d\n", init);
        FreeLibrary(dll);
        return 3;
    }
    int adapters = 0;
    const int count_rc = count(&adapters);
    std::printf("adapter_count: rc=%d count=%d\n", count_rc, adapters);
    if (count_rc == 0 && adapters > 0 && adapters < 32) {
        for (int adapter = 0; adapter < adapters; ++adapter) {
            performance_status s{};
            const int rc = get(nullptr, adapter, &s);
            std::printf(
                "adapter=%d rc=%d core=%d gfx=%d memory=%d activity=%d core_level=%d gfx_level=%d memory_level=%d bus=%d lanes=%d\n",
                adapter, rc, s.core_clock, s.gfx_clock, s.memory_clock,
                s.gpu_activity_percent, s.current_core_level, s.current_gfx_level,
                s.current_memory_level, s.current_bus_speed, s.current_bus_lanes);
        }
    }
    destroy();
    const auto create2 = (main_create2) GetProcAddress(dll, "ADL2_Main_Control_Create");
    const auto destroy2 = (main_destroy2) GetProcAddress(dll, "ADL2_Main_Control_Destroy");
    const auto count2 = (adapter_count2) GetProcAddress(dll, "ADL2_Adapter_NumberOfAdapters_Get");
    const auto info = (adapter_info_get) GetProcAddress(dll, "ADL2_Adapter_AdapterInfo_Get");
    const auto support = (pmlog_support) GetProcAddress(dll, "ADL2_Overdrive8_PMLog_ShareMemory_Support");
    const auto sensors = (pmlog_sensors) GetProcAddress(dll, "ADL2_Overdrive8_PMLogSenorType_Support_Get");
    const auto device_create = (pmlog_device_create) GetProcAddress(dll, "ADL2_Device_PMLog_Device_Create");
    const auto device_destroy = (pmlog_device_destroy) GetProcAddress(dll, "ADL2_Device_PMLog_Device_Destroy");
    const auto start = (pmlog_start) GetProcAddress(dll, "ADL2_Overdrive8_PMLog_ShareMemory_Start");
    const auto read = (pmlog_read) GetProcAddress(dll, "ADL2_Overdrive8_PMLog_ShareMemory_Read");
    const auto stop = (pmlog_stop) GetProcAddress(dll, "ADL2_Overdrive8_PMLog_ShareMemory_Stop");
    if (create2 && destroy2 && count2 && info && support && sensors) {
        void * context = nullptr;
        const int init2 = create2(adl_alloc, 1, &context);
        std::printf("ADL2_Main_Control_Create=%d context=%p\n", init2, context);
        if (init2 == 0) {
            int n2 = 0;
            const int n2_rc = count2(context, &n2);
            std::printf("ADL2_Adapter_NumberOfAdapters_Get=%d count=%d\n", n2_rc, n2);
            if (n2_rc == 0 && n2 > 0 && n2 < 32) {
                std::vector<adapter_info> adapters_info((size_t) n2);
                const int info_rc = info(context, adapters_info.data(), (int) (adapters_info.size() * sizeof(adapter_info)));
                std::printf("ADL2_Adapter_AdapterInfo_Get=%d\n", info_rc);
                for (int adapter = 0; adapter < n2; ++adapter) {
                    if (info_rc == 0) {
                        const auto & a = adapters_info[(size_t) adapter];
                        std::printf("adapter_info: ordinal=%d index=%d bus=%d device=%d present=%d exists=%d name=%s\n",
                            adapter, a.index, a.bus, a.device, a.present, a.exists, a.name);
                    }
                    int supported = 0;
                    const int rc = support(context, adapter, &supported, 0);
                    int sensor_count = 0;
                    int * sensor_list = nullptr;
                    const int sensor_rc = rc == 0 && supported ?
                        sensors(context, adapter, &sensor_count, &sensor_list) : -1;
                    bool gfx = false;
                    bool memory = false;
                    if (sensor_rc == 0 && sensor_count >= 0 && sensor_count < 256 && sensor_list) {
                        for (int i = 0; i < sensor_count; ++i) {
                            gfx |= sensor_list[i] == 1;
                            memory |= sensor_list[i] == 2;
                        }
                    }
                    std::printf("PMLog adapter=%d rc=%d supported=%d sensors_rc=%d count=%d gfx=%d memory=%d\n",
                        adapter, rc, supported, sensor_rc, sensor_count, gfx, memory);
                }
                if (argc > 1 && device_create && device_destroy && start && read && stop) {
                    const int adapter = std::atoi(argv[1]);
                    const int samples = argc > 2 ? std::atoi(argv[2]) : 5;
                    const int interval_ms = argc > 3 ? std::atoi(argv[3]) : 100;
                    if (adapter >= 0 && adapter < n2 && samples > 0 && samples <= 5000 &&
                        interval_ms >= 10 && interval_ms <= 1000) {
                        unsigned int device = 0;
                        const int device_rc = device_create(context, adapter, &device);
                        std::printf("PMLog device_create adapter=%d bus=%d rc=%d handle=%u\n",
                            adapter, adapters_info[(size_t) adapter].bus, device_rc, device);
                        if (device_rc == 0) {
                            void * shared = nullptr;
                            const int start_rc = start(context, adapter, interval_ms, -1, nullptr, &device, &shared, 0);
                            std::printf("PMLog start rc=%d shared=%p\n", start_rc, shared);
                            if (start_rc == 0) {
                                int sensor_ids[] = {1, 2, 19, 20, 23, 27};
                                const auto monitor_start = std::chrono::steady_clock::now();
                                for (int i = 0; i < samples; ++i) {
                                    std::this_thread::sleep_for(std::chrono::milliseconds(interval_ms));
                                    pmlog_output output{};
                                    const int read_rc = read(context, adapter, 6, sensor_ids, &shared, &output);
                                    const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                        std::chrono::steady_clock::now() - monitor_start).count();
                                    std::printf("PMLog sample=%d elapsed_ms=%lld adapter=%d bus=%d rc=%d gfx_supported=%d gfx_mhz=%d mem_supported=%d mem_mhz=%d gfx_active=%d mem_active=%d asic_power=%d hotspot=%d\n",
                                        i, (long long) elapsed_ms, adapter, adapters_info[(size_t) adapter].bus, read_rc,
                                        output.sensors[1].supported, output.sensors[1].value,
                                        output.sensors[2].supported, output.sensors[2].value,
                                        output.sensors[19].value, output.sensors[20].value,
                                        output.sensors[23].value, output.sensors[27].value);
                                    std::fflush(stdout);
                                }
                                std::printf("PMLog stop rc=%d\n", stop(context, adapter, &device));
                            }
                            std::printf("PMLog device_destroy rc=%d\n", device_destroy(context, device));
                        }
                    }
                }
            }
            destroy2(context);
        }
    } else {
        std::printf("ADL2 PMLog exports unavailable\n");
    }
    FreeLibrary(dll);
    return count_rc == 0 ? 0 : 4;
}