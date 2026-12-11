// b0e293b1b8fa5a77, pixel: PS_DeferredTextured_a9c57b97 (world deferred G-buffer + voxel cutaway occlusion).
// Identical to 47ec43235084505f except Table B offsets: camBuf at 224u (0x0e0) and camCBV at 416u (0x1a0).

#define VOX_CAM_BUF_TABLE_B_OFF 224u
#define VOX_CAM_CBV_TABLE_B_OFF 416u
#include "deferred_textured_voxel.hlsli"
