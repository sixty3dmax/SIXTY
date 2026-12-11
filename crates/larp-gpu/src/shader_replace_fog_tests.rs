//! CPU property checks for the integer part of Gather_19's fog volume walk.
//! No claim about end-to-end image or timings. Keep all words between the
//! summary endpoints: no assumption about interior zero summary bits.

#[test]
fn fog_low_bit_walk_preserves_all_indices_in_order() {
    fn check(mut word: u32) {
        let mut reference = word;
        let mut last = None;
        while word != 0 {
            let index = word.trailing_zeros();
            assert_eq!(reference.trailing_zeros(), index);
            assert!(last.is_none_or(|p| p < index));
            last = Some(index);
            reference ^= 1u32 << index;
            word &= word - 1;
            assert_eq!(word, reference);
        }
        assert_eq!(reference, 0);
    }
    for w in 0..=u16::MAX as u32 {
        check(w);
        check(w << 16);
        check((w << 16) | (!w & 0xffff));
    }
    check(u32::MAX);
}

#[test]
fn fog_word_reduction_is_uniform_over_active_wave32_or_wave64_lanes() {
    // Sparse active lanes, including cases with physical lane 0 inactive;
    // the reference OR and subsequent first-active-lane broadcast see the same lanes.
    for width in [32usize, 64] {
        let mut seed = 0x45da_a912u32;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        for case in 0..256 {
            let active: Vec<_> = (0..width).filter(|i| (i + case) % 5 != 0).collect();
            let words: Vec<[u32; 5]> = (0..width).map(|_| std::array::from_fn(|_| rnd())).collect();
            let summary = match case % 4 { 0 => 0, 1 => 1, 2 => 0b10001, _ => 0b11111 };
            let mut before = Vec::new();
            let mut after = Vec::new();
            if summary != 0u32 {
                for index in summary.trailing_zeros()..=(31 - summary.leading_zeros()) {
                    let wave_or = active.iter().fold(0, |or, &lane| or | words[lane][index as usize]);
                    for bit in 0..32 {
                        if wave_or & (1u32 << bit) != 0 {
                            before.push(index * 32 + bit);
                        }
                    }
                    let mut word = wave_or;
                    while word != 0 {
                        after.push(index * 32 + word.trailing_zeros());
                        word &= word - 1;
                    }
                }
            }
            assert_eq!(before, after);
            if summary == 0b10001 {
                assert!(after.iter().any(|&vol| (32..128).contains(&vol)));
            }
        }
    }
}
