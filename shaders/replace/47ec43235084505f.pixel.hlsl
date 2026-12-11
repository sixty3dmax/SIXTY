// 47ec43235084505f, pixel: PS_DeferredTextured_942fcba4 (world deferred G-buffer + voxel cutaway occlusion).
// Identical to b0e293b1b8fa5a77 except Table B offsets: camBuf at 192u (0x0c0) and camCBV at 352u (0x160).

#define VOX_CAM_BUF_TABLE_B_OFF 192u
#define VOX_CAM_CBV_TABLE_B_OFF 352u
#include "deferred_textured_voxel.hlsli"
