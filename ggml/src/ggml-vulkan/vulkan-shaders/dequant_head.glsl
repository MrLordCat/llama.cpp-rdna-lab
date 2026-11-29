#extension GL_EXT_control_flow_attributes : require
#extension GL_EXT_shader_16bit_storage : require

layout (push_constant) uniform parameter
{
    uint M;
    uint K;
    uint stride_a;
    uint stride_b;
#ifdef DEQUANT_F8_SCALE
    uint batch_stride;
#endif
    uint nel;
} p;

#include "types.glsl"
