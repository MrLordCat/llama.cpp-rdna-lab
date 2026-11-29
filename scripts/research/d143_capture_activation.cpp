// D143 real-activation diagnostic. Explicit dual ROCm model execution only.
// Public evaluation callback; no runtime/backend patch or performance claim.
#include "llama.h"
#include "ggml-backend.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

template<typename T> std::vector<T> read_file(const char * path) {
    std::ifstream in(path,std::ios::binary|std::ios::ate);
    if(!in)throw std::runtime_error("cannot read input");
    const auto size=in.tellg();
    if(size<0 || size%sizeof(T))throw std::runtime_error("invalid input size");
    std::vector<T> values(size_t(size)/sizeof(T));
    in.seekg(0);in.read(reinterpret_cast<char *>(values.data()),size);
    if(!in)throw std::runtime_error("truncated input");
    return values;
}
struct Capture {
    const char * output;
    const std::vector<unsigned char> & weights;
    bool saved=false;
    std::string error;
    static bool callback(ggml_tensor * tensor,bool ask,void * opaque) {
        auto & self=*static_cast<Capture *>(opaque);
        if(self.saved)return ask?false:true;
        if(tensor->op!=GGML_OP_MUL_MAT || !tensor->src[0] || !tensor->src[1] ||
           std::strcmp(ggml_get_name(tensor->src[0]),"blk.3.ffn_gate.weight")!=0)return ask?false:true;
        auto * a=tensor->src[0];auto * b=tensor->src[1];
        const bool match=a->type==GGML_TYPE_Q4_K && a->ne[0]==5120 && a->ne[1]==17408 &&
                         b->type==GGML_TYPE_F32 && b->ne[0]==5120 && b->ne[1]==1024 &&
                         b->ne[2]==1 && b->ne[3]==1 && ggml_is_contiguous(b);
        if(ask)return match;
        try {
            if(!match)throw std::runtime_error("unexpected capture shape/type");
            if(ggml_nbytes(a)!=self.weights.size())throw std::runtime_error("Q4 export size mismatch");
            std::vector<unsigned char> actual(self.weights.size());
            ggml_backend_tensor_get(a,actual.data(),0,actual.size());
            if(actual!=self.weights)throw std::runtime_error("loaded model weights differ from frozen Q4 export");
            std::vector<float> input(5120*1024);
            if(ggml_nbytes(b)!=input.size()*sizeof(float))throw std::runtime_error("F32 byte count mismatch");
            ggml_backend_tensor_get(b,input.data(),0,input.size()*sizeof(float));
            for(float v:input)if(!std::isfinite(v))throw std::runtime_error("non-finite real activation");
            std::ofstream out(self.output,std::ios::binary);
            out.write(reinterpret_cast<const char *>(input.data()),input.size()*sizeof(float));
            if(!out)throw std::runtime_error("capture write failed");
            self.saved=true;
            std::printf("{\"capture\":\"blk.3.ffn_gate.weight\",\"input_shape\":[5120,1024],\"input_bytes\":%zu,\"Q4_weights_match\":true,\"finite\":true}\n",input.size()*sizeof(float));
            return true;
        } catch(const std::exception & e) {
            self.error=e.what();return false;
        }
    }
};
struct Backend {
    explicit Backend(const char * directory) {
        ggml_backend_load_all_from_path(directory);llama_backend_init();
    }
    ~Backend(){llama_backend_free();}
};
int main(int argc,char ** argv) {
    if(argc!=7 || std::strcmp(argv[1],"--run-gpu")!=0) {
        std::fprintf(stderr,"Expected --run-gpu MODEL PROMPT OUTPUT BACKEND_DIR FROZEN_Q4_WEIGHTS\n");return 2;
    }
    try {
        if(std::ifstream(argv[4],std::ios::binary))throw std::runtime_error("refusing to overwrite capture");
        const auto text=read_file<char>(argv[3]);
        const auto weights=read_file<unsigned char>(argv[6]);
        Backend backend(argv[5]);
        ggml_backend_dev_t devices[]={ggml_backend_dev_by_name("ROCm1"),ggml_backend_dev_by_name("ROCm0"),nullptr};
        if(!devices[0]||!devices[1])throw std::runtime_error("both ROCm devices required");
        const float split[]={1,1};
        auto mp=llama_model_default_params();mp.devices=devices;mp.n_gpu_layers=999;
        mp.split_mode=LLAMA_SPLIT_MODE_LAYER;mp.tensor_split=split;
        std::unique_ptr<llama_model,decltype(&llama_model_free)> model(llama_model_load_from_file(argv[2],mp),llama_model_free);
        if(!model)throw std::runtime_error("model load failed");
        Capture capture{argv[4],weights};
        auto cp=llama_context_default_params();
        cp.n_ctx=49152;cp.n_batch=8192;cp.n_ubatch=1024;cp.n_seq_max=1;
        cp.n_threads=8;cp.n_threads_batch=8;
        cp.type_k=GGML_TYPE_Q8_0;cp.type_v=GGML_TYPE_Q8_0;
        cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.cb_eval=Capture::callback;cp.cb_eval_user_data=&capture;
        std::unique_ptr<llama_context,decltype(&llama_free)> ctx(llama_init_from_model(model.get(),cp),llama_free);
        if(!ctx)throw std::runtime_error("context initialization failed");
        const auto * vocab=llama_model_get_vocab(model.get());
        int count=llama_tokenize(vocab,text.data(),int(text.size()),nullptr,0,true,true);
        if(count>=0)throw std::runtime_error("unexpected tokenizer count");
        std::vector<llama_token> tokens(size_t(-count));
        count=llama_tokenize(vocab,text.data(),int(text.size()),tokens.data(),int(tokens.size()),true,true);
        if(count<1024)throw std::runtime_error("frozen prompt is too short");
        std::printf("{\"devices\":[\"ROCm1\",\"ROCm0\"],\"split\":\"layer\",\"tensor_split\":[1,1],\"ctx\":49152,\"tokens\":1024,\"KV\":\"q8_0/q8_0\",\"performance_claim\":false}\n");
        const int result=llama_decode(ctx.get(),llama_batch_get_one(tokens.data(),1024));
        llama_synchronize(ctx.get());
        if(!capture.error.empty())throw std::runtime_error(capture.error);
        if(result || !capture.saved)throw std::runtime_error("capture node not observed or decode failed");
        return 0;
    } catch(const std::exception & e) {
        std::fprintf(stderr,"D143 CAPTURE ERROR: %s\n",e.what());return 1;
    }
}