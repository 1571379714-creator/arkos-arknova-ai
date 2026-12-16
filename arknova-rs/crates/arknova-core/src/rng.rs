//! Deterministic RNG layer:
//! - `PyMt19937`: 100% bit-exact CPython 3.12 `random.Random` Mersenne Twister (for Parity & tests).
//! - `Xoshiro256PlusPlus`: fast 256-bit PRNG (for production self-play & determinization).

const N: usize = 624;
const M: usize = 397;
const MATRIX_A: u32 = 0x9908_b0df;
const UPPER_MASK: u32 = 0x8000_0000;
const LOWER_MASK: u32 = 0x7fff_ffff;

/// CPython 3.12 bit-exact MT19937 (`random.Random`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PyMt19937 {
    mt: [u32; N],
    index: usize,
}

impl PyMt19937 {
    /// Seed identically to CPython `random.Random(seed)` for non-negative integer `seed`.
    pub fn from_seed_u64(seed: u64) -> Self {
        let mut rng = Self {
            mt: [0u32; N],
            index: N,
        };
        rng.seed_u64(seed);
        rng
    }

    /// Seed identically to CPython `random.Random(seed)` for signed integer `seed`.
    pub fn from_seed_i64(seed: i64) -> Self {
        Self::from_seed_u64(seed.unsigned_abs())
    }

    pub fn seed_u64(&mut self, seed: u64) {
        if seed <= u32::MAX as u64 {
            let key = [seed as u32];
            self.init_by_array(&key);
        } else {
            let key = [seed as u32, (seed >> 32) as u32];
            self.init_by_array(&key);
        }
    }

    fn init_genrand(&mut self, s: u32) {
        self.mt[0] = s;
        for i in 1..N {
            let prev = self.mt[i - 1];
            self.mt[i] = 1812433253u32
                .wrapping_mul(prev ^ (prev >> 30))
                .wrapping_add(i as u32);
        }
        self.index = N;
    }

    fn init_by_array(&mut self, init_key: &[u32]) {
        debug_assert!(!init_key.is_empty());
        self.init_genrand(19650218);
        let mut i: usize = 1;
        let mut j: usize = 0;
        let mut k: usize = N.max(init_key.len());
        while k > 0 {
            let prev = self.mt[i - 1];
            self.mt[i] = (self.mt[i] ^ ((prev ^ (prev >> 30)).wrapping_mul(1664525)))
                .wrapping_add(init_key[j])
                .wrapping_add(j as u32);
            i += 1;
            j += 1;
            if i >= N {
                self.mt[0] = self.mt[N - 1];
                i = 1;
            }
            if j >= init_key.len() {
                j = 0;
            }
            k -= 1;
        }
        for _ in 0..(N - 1) {
            let prev = self.mt[i - 1];
            self.mt[i] = (self.mt[i] ^ ((prev ^ (prev >> 30)).wrapping_mul(1566083941)))
                .wrapping_sub(i as u32);
            i += 1;
            if i >= N {
                self.mt[0] = self.mt[N - 1];
                i = 1;
            }
        }
        self.mt[0] = 0x8000_0000;
    }

    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        if self.index >= N {
            self.twist();
        }
        let mut y = self.mt[self.index];
        self.index += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^= y >> 18;
        y
    }

    fn twist(&mut self) {
        for kk in 0..(N - M) {
            let y = (self.mt[kk] & UPPER_MASK) | (self.mt[kk + 1] & LOWER_MASK);
            self.mt[kk] = self.mt[kk + M] ^ (y >> 1) ^ if (y & 1) != 0 { MATRIX_A } else { 0 };
        }
        for kk in (N - M)..(N - 1) {
            let y = (self.mt[kk] & UPPER_MASK) | (self.mt[kk + 1] & LOWER_MASK);
            self.mt[kk] = self.mt[kk + M - N] ^ (y >> 1) ^ if (y & 1) != 0 { MATRIX_A } else { 0 };
        }
        let y = (self.mt[N - 1] & UPPER_MASK) | (self.mt[0] & LOWER_MASK);
        self.mt[N - 1] = self.mt[M - 1] ^ (y >> 1) ^ if (y & 1) != 0 { MATRIX_A } else { 0 };
        self.index = 0;
    }

    /// Exact equivalent of CPython `Random.getrandbits(k)` for `0 <= k <= 32`.
    #[inline]
    pub fn getrandbits_u32(&mut self, k: u32) -> u32 {
        if k == 0 {
            return 0;
        }
        debug_assert!(k <= 32);
        self.next_u32() >> (32 - k)
    }

    /// Exact equivalent of CPython 3.12 `Random._randbelow_with_getrandbits(n)` for `1 <= n <= 2^32`.
    /// Note: Even for `n == 1`, CPython computes `k = 1` and consumes `getrandbits(1)` until `r < 1`.
    #[inline]
    pub fn randbelow(&mut self, n: usize) -> usize {
        assert!(n > 0 && n <= (u32::MAX as usize) + 1);
        let k = usize::BITS - n.leading_zeros();
        loop {
            let r = self.getrandbits_u32(k) as usize;
            if r < n {
                return r;
            }
        }
    }

    #[inline]
    pub fn randrange(&mut self, stop: usize) -> usize {
        self.randbelow(stop)
    }

    /// Exact equivalent of CPython 3.12 `Random.shuffle(x)`.
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        if slice.len() <= 1 {
            return;
        }
        for i in (1..slice.len()).rev() {
            let j = self.randbelow(i + 1);
            slice.swap(i, j);
        }
    }

    /// Exact equivalent of CPython 3.12 `Random.choice(seq)`.
    pub fn choice<'a, T>(&mut self, slice: &'a [T]) -> Option<&'a T> {
        if slice.is_empty() {
            return None;
        }
        let idx = self.randbelow(slice.len());
        Some(&slice[idx])
    }
}

/// Fast 256-bit Xoshiro256++ PRNG for high-throughput MCTS self-play & determinization.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Xoshiro256PlusPlus {
    s: [u64; 4],
}

impl Xoshiro256PlusPlus {
    pub fn from_seed_u64(mut seed: u64) -> Self {
        let mut s = [0u64; 4];
        for slot in &mut s {
            // SplitMix64 seeding
            seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            *slot = z ^ (z >> 31);
        }
        Self { s }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = (self.s[0].wrapping_add(self.s[3]))
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    #[inline]
    pub fn randbelow(&mut self, n: usize) -> usize {
        assert!(n > 0);
        if n == 1 {
            return 0;
        }
        // Lemire's nearly-divisionless unbiased range reduction
        let n64 = n as u64;
        let mut x = self.next_u64();
        let mut m = (x as u128) * (n64 as u128);
        let mut l = m as u64;
        if l < n64 {
            let t = n64.wrapping_neg() % n64;
            while l < t {
                x = self.next_u64();
                m = (x as u128) * (n64 as u128);
                l = m as u64;
            }
        }
        (m >> 64) as usize
    }

    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        if slice.len() <= 1 {
            return;
        }
        for i in (1..slice.len()).rev() {
            let j = self.randbelow(i + 1);
            slice.swap(i, j);
        }
    }

    pub fn choice<'a, T>(&mut self, slice: &'a [T]) -> Option<&'a T> {
        if slice.is_empty() {
            return None;
        }
        let idx = self.randbelow(slice.len());
        Some(&slice[idx])
    }
}

/// Unified RNG enum used inside `GameState`: zero virtual dispatch overhead,
/// switchable between CPython bit-exact Parity mode and fast production mode.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GameRng {
    PyMt(Box<PyMt19937>),
    Fast(Xoshiro256PlusPlus),
}

impl GameRng {
    pub fn py_compat(seed: u64) -> Self {
        Self::PyMt(Box::new(PyMt19937::from_seed_u64(seed)))
    }

    pub fn fast(seed: u64) -> Self {
        Self::Fast(Xoshiro256PlusPlus::from_seed_u64(seed))
    }

    #[inline]
    pub fn randrange(&mut self, stop: usize) -> usize {
        match self {
            Self::PyMt(r) => r.randrange(stop),
            Self::Fast(r) => r.randbelow(stop),
        }
    }

    #[inline]
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        match self {
            Self::PyMt(r) => r.shuffle(slice),
            Self::Fast(r) => r.shuffle(slice),
        }
    }

    #[inline]
    pub fn choice<'a, T>(&mut self, slice: &'a [T]) -> Option<&'a T> {
        match self {
            Self::PyMt(r) => r.choice(slice),
            Self::Fast(r) => r.choice(slice),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpython_312_seed0_reference_vectors() {
        let mut rng = PyMt19937::from_seed_u64(0);
        let got: Vec<u32> = (0..5).map(|_| rng.next_u32()).collect();
        assert_eq!(
            got,
            vec![3626764237, 1654615998, 3255389356, 3823568514, 1806341205]
        );
    }

    #[test]
    fn cpython_312_seed42_shuffle_reference() {
        let mut rng = PyMt19937::from_seed_u64(42);
        let mut xs: Vec<usize> = (0..10).collect();
        rng.shuffle(&mut xs);
        assert_eq!(xs, vec![7, 3, 2, 8, 5, 6, 9, 4, 0, 1]);
    }

    #[test]
    fn xoshiro_basic_properties() {
        let mut rng = GameRng::fast(20261205);
        let mut xs: Vec<usize> = (0..58).collect();
        rng.shuffle(&mut xs);
        let mut sorted = xs.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..58).collect::<Vec<_>>());
        assert_ne!(xs, sorted);
    }
}
