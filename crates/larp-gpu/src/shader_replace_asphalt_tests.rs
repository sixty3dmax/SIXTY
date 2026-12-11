//! Regression fixtures for tiled PBR: the fixtures model quad-neighbour collectives,
//! not a whole scene render. The source-contract checks tie the cases to the HLSL.

const SHADER: &str = include_str!("../../../shaders/replace/tiled_pbr_lighting.hlsli");

#[test]
fn tiled_pbr_specular_only_point_lights_survive_mixed_quads() {
    let sphere = |radius: f32, dist: f32, att: f32| {
        let inv_dist_squared = 1.0 / (dist * dist);
        (
            att * radius * radius * inv_dist_squared,
            att * inv_dist_squared,
        )
    };
    let (diff_guard, spec_att) = sphere(0.0, 4.0, 1.0);
    assert_eq!((diff_guard, spec_att), (0.0, 0.0625));
    let masked = [false, true, false, true];
    let (diff, spec) = ([1.0, diff_guard, 0.0, 0.0], [1.0, spec_att, 8.0, 0.0]);
    let votes: [bool; 4] = std::array::from_fn(|i| masked[i] && (diff[i] > 0.0 || spec[i] > 0.0));
    assert_eq!(votes, [false, true, false, false]);
    assert!(votes.iter().any(|&live| live));
    assert!(SHADER.contains("brdfGuard <= 0.0f && specAtt <= 0.0f"));
    assert!(SHADER.contains("laneContributes = brdfGuard > 0.0f || specAtt > 0.0f"));
    assert!(SHADER.contains("quad_sum_f(laneContributes ? 1.0f : 0.0f)"));
}

#[test]
fn tiled_pbr_quad_membership_synchronizes_mixed_and_empty_tiles() {
    for has_tile in 0u8..16 {
        for membership in 0u8..16 {
            for shadow in 0u8..16 {
                let light_bits: [u32; 4] = std::array::from_fn(|lane| {
                    let active = (has_tile & membership & (1 << lane)) != 0;
                    if active { 1 << (lane & 1) } else { 0 }
                });
                let mut pending = light_bits.iter().fold(0, |a, b| a | b);
                let mut seen = [0u32; 4];
                while pending != 0 {
                    let l = 1u32 << pending.trailing_zeros();
                    pending ^= l;
                    // Every lane reaches the vote. Inactive lanes supply zero;
                    // the vote is identical to a per-lane scalar reference OR.
                    let vote: [bool; 4] = std::array::from_fn(|i| {
                        (light_bits[i] & l) != 0 && (shadow & (1 << i)) != 0
                    });
                    if vote.iter().any(|&v| v) {
                        for i in 0..4 {
                            if vote[i] {
                                seen[i] |= l;
                            }
                        }
                    }
                }
                for i in 0..4 {
                    assert_eq!(
                        seen[i],
                        if (shadow & (1 << i)) != 0 {
                            light_bits[i]
                        } else {
                            0
                        }
                    );
                }
            }
        }
    }
    assert!(SHADER.contains("uint waveMask = quad_or_u(myMask)"));
    assert!(SHADER.contains("if (hasLightBit &&"));
    assert!(SHADER.contains("isGlintMat && laneContributes"));
    assert!(!SHADER.contains("WaveActiveAllTrue(brdfGuard <= 0.0f)"));
}

#[test]
fn tiled_pbr_zero_and_near_zero_ibl_rows_produce_finite_hdr_weights() {
    for y in [0.0f32, 1e-12, 1e-8, 1e-6, 0.000099, 0.0001, 0.01, 0.5, 1.0] {
        for f0 in [0.0f32, 0.04, 0.5, 1.0] {
            for x in [0.0f32, 0.1, 1.0] {
                let f = f0 * y + (1.0 - f0) * x;
                let ms = 1.0 + f0 * (y.max(1e-4).recip() - 1.0);
                assert!((f * ms).is_finite());
                assert!(((1.0 - f) * y).is_finite());
                if y >= 1e-4 {
                    assert_eq!(ms, 1.0 + f0 * (y.recip() - 1.0));
                }
            }
        }
    }
    assert!(SHADER.contains("const float3 brdfLUT ="));
    assert!(SHADER.contains("rcp(max(1e-4f, brdfLUT.y))"));
    assert!(!SHADER.contains("rcp(brdfLUT.y)"));
}
