// Reuse the frozen cached arithmetic; execute two independent full layer shapes.
// Both devices stay active. This is a point gate, not a production TPS claim.
#define main d143_cached_probe_entry
#include "d143_fp8_lt_cache_probe.hip"
#undef main

int main(int argc,char ** argv) {
    if(argc!=5 || std::strcmp(argv[1],"--run-gpu")!=0) {
        std::fprintf(stderr,"Expected --run-gpu FROZEN_Q4_WEIGHTS REAL_ACTIVATIONS 5\n");return 2;
    }
    try {
        if(std::stoi(argv[4])!=5)throw std::runtime_error("exactly five pairs required");
        for(int device:{1,0}) {
            HIP_OK(hipSetDevice(device));hipDeviceProp_t properties{};
            HIP_OK(hipGetDeviceProperties(&properties,device));
            if(std::string(properties.gcnArchName).find("gfx1201")!=0 || properties.warpSize!=32)
                throw std::runtime_error("both gfx1201 wave32 devices required");
        }
        constexpr int M=17408,N=1024,K=5120;
        const auto q=read_exact<Q4Block>(argv[2],size_t(M)*K/256);
        const auto input=read_exact<float>(argv[3],size_t(N)*K);
        std::array<std::vector<Q4Block>,2> rows{q,q};
        d143_matched_cache=true;
        std::printf("{\"devices\":[1,0],\"mode\":\"replicated_full_layer_shape\",\"instances\":2,\"per_device_shape\":[17408,1024,5120],\"baseline_and_candidate_weights_cached\":true,\"production_TPS_claim\":false}\n");
        run_dual(rows,input,M,N,K,5,"real_activation_full_layer_shape");
        return 0;
    } catch(const std::exception & e) {
        std::fprintf(stderr,"D143 FULL SHAPE ERROR: %s\n",e.what());return 1;
    }
}