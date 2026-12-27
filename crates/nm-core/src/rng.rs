/// Deterministic Xoshiro256++ PRNG (Blackman & Vigna, 2018).
///
/// Zero external dependencies, 256-bit state, passes BigCrush, suitable for
/// deterministic simplex tie-breaking, perturbation, heuristics, and B&B workers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Xoshiro256PlusPlus {
    state: [u64; 4],
}

impl Xoshiro256PlusPlus {
    /// Creates a new generator seeded via SplitMix64 from a 64-bit seed.
    pub fn seed_from_u64(mut seed: u64) -> Self {
        let mut s = [0u64; 4];
        for slot in &mut s {
            *slot = splitmix64(&mut seed);
        }
        // Guard against the degenerate all-zero state (impossible with SplitMix64,
        // but kept defensive).
        if s == [0, 0, 0, 0] {
            s[0] = 0x9e37_79b9_7f4a_7c15;
        }
        Self { state: s }
    }

    /// Constructs directly from a raw 4-word state. Panics if all words are zero.
    pub fn from_state(state: [u64; 4]) -> Self {
        assert!(
            state != [0, 0, 0, 0],
            "Xoshiro256PlusPlus state must not be all zeros"
        );
        Self { state }
    }

    /// Returns the internal 256-bit state.
    #[inline]
    pub fn state(&self) -> [u64; 4] {
        self.state
    }

    /// Generates the next uniform 64-bit unsigned integer.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.state[0]
            .wrapping_add(self.state[3])
            .rotate_left(23)
            .wrapping_add(self.state[0]);

        let t = self.state[1] << 17;

        self.state[2] ^= self.state[0];
        self.state[3] ^= self.state[1];
        self.state[1] ^= self.state[2];
        self.state[0] ^= self.state[3];

        self.state[2] ^= t;
        self.state[3] = self.state[3].rotate_left(45);

        result
    }

    /// Generates a uniform `f64` in `[0.0, 1.0)` using the top 53 bits.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1u64 << 53) as f64);
        ((self.next_u64() >> 11) as f64) * SCALE
    }

    /// Generates a uniform `f64` in `[low, high)`.
    #[inline]
    pub fn gen_range_f64(&mut self, low: f64, high: f64) -> f64 {
        debug_assert!(low < high);
        low + self.next_f64() * (high - low)
    }

    /// Generates a uniform `usize` in `0..bound` without modulo bias (Lemire's method).
    #[inline]
    pub fn next_usize(&mut self, bound: usize) -> usize {
        assert!(bound > 0, "bound must be > 0");
        let bound_u64 = bound as u64;
        let threshold = bound_u64.wrapping_neg() % bound_u64;
        loop {
            let r = self.next_u64();
            let wide = (r as u128) * (bound_u64 as u128);
            let lo = wide as u64;
            if lo >= threshold {
                return (wide >> 64) as usize;
            }
        }
    }

    /// Generates a uniform `usize` in `low..high`.
    #[inline]
    pub fn gen_range_usize(&mut self, low: usize, high: usize) -> usize {
        assert!(low < high, "low must be < high");
        low + self.next_usize(high - low)
    }

    /// In-place Fisher-Yates shuffle.
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        let n = slice.len();
        if n <= 1 {
            return;
        }
        for i in (1..n).rev() {
            let j = self.next_usize(i + 1);
            slice.swap(i, j);
        }
    }

    /// Advances the generator by 2^128 steps. Useful for spawning independent
    /// deterministic streams for parallel B&B worker threads.
    pub fn jump(&mut self) {
        const JUMP: [u64; 4] = [
            0x180e_c6d3_3cfd_0aba,
            0xd5a6_1266_f0c9_392c,
            0xa958_2618_e03f_c9aa,
            0x39ab_dc45_29b1_661c,
        ];
        let mut s0 = 0u64;
        let mut s1 = 0u64;
        let mut s2 = 0u64;
        let mut s3 = 0u64;
        for &j in &JUMP {
            for b in 0..64 {
                if (j & (1u64 << b)) != 0 {
                    s0 ^= self.state[0];
                    s1 ^= self.state[1];
                    s2 ^= self.state[2];
                    s3 ^= self.state[3];
                }
                let _ = self.next_u64();
            }
        }
        self.state = [s0, s1, s2, s3];
    }

    /// Returns a forked child stream and advances `self` by 2^128 steps so the parent
    /// and every forked child occupy mutually non-overlapping 2^128-step streams.
    pub fn fork(&mut self) -> Self {
        let child = self.clone();
        self.jump();
        child
    }
}

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_sequence() {
        let mut a = Xoshiro256PlusPlus::seed_from_u64(42);
        let mut b = Xoshiro256PlusPlus::seed_from_u64(42);
        for _ in 0..1000 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
    }

    #[test]
    fn f64_in_unit_interval() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(12345);
        let mut sum = 0.0;
        let n = 10_000;
        for _ in 0..n {
            let v = rng.next_f64();
            assert!((0.0..1.0).contains(&v));
            sum += v;
        }
        let mean = sum / (n as f64);
        assert!((mean - 0.5).abs() < 0.02, "unexpected mean {mean}");
    }

    #[test]
    fn shuffle_preserves_multiset() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(7);
        let mut data: Vec<usize> = (0..100).collect();
        rng.shuffle(&mut data);
        assert_ne!(data, (0..100).collect::<Vec<_>>());
        data.sort_unstable();
        assert_eq!(data, (0..100).collect::<Vec<_>>());
    }

    #[test]
    fn jump_produces_distinct_streams() {
        let mut a = Xoshiro256PlusPlus::seed_from_u64(99);
        let mut b = a.clone();
        b.jump();
        assert_ne!(a.next_u64(), b.next_u64());
    }

    #[test]
    fn fork_produces_mutually_distinct_streams() {
        let mut parent = Xoshiro256PlusPlus::seed_from_u64(2026);
        let mut c1 = parent.fork();
        let mut c2 = parent.fork();
        assert_ne!(parent.state(), c1.state());
        assert_ne!(parent.state(), c2.state());
        assert_ne!(c1.state(), c2.state());
        let vp = parent.next_u64();
        let v1 = c1.next_u64();
        let v2 = c2.next_u64();
        assert_ne!(vp, v1);
        assert_ne!(vp, v2);
        assert_ne!(v1, v2);
    }
}
