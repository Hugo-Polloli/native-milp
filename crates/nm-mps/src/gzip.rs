//! Pure-Rust RFC 1951 (DEFLATE) and RFC 1952 (Gzip) decompressor.
//!
//! Features:
//! - Slicing-by-8 compile-time CRC32 (IEEE 802.3, polynomial 0xEDB88320).
//! - Two-level lookup-table Huffman decoder (10-bit primary table in L1 cache).
//! - Uncompressed (BTYPE 00), Fixed Huffman (BTYPE 01), and Dynamic Huffman (BTYPE 10).
//! - Full RFC 1952 header validation (FEXTRA, FNAME, FCOMMENT, FHCRC) and trailer checks
//!   (CRC32 + ISIZE), including multi-member concatenated gzip streams.

use std::io::{self, Read};
use std::sync::OnceLock;

use crate::error::MpsError;

// ---------------------------------------------------------------------------
// Slicing-by-8 CRC32 (IEEE 802.3)
// ---------------------------------------------------------------------------

const CRC32_TABLES: [[u32; 256]; 8] = build_crc32_tables();

const fn build_crc32_tables() -> [[u32; 256]; 8] {
    let mut tables = [[0u32; 256]; 8];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            if c & 1 != 0 {
                c = 0xEDB8_8320 ^ (c >> 1);
            } else {
                c >>= 1;
            }
            k += 1;
        }
        tables[0][i] = c;
        i += 1;
    }

    let mut t = 1;
    while t < 8 {
        let mut i = 0;
        while i < 256 {
            let prev = tables[t - 1][i];
            tables[t][i] = tables[0][(prev & 0xFF) as usize] ^ (prev >> 8);
            i += 1;
        }
        t += 1;
    }
    tables
}

/// Computes the IEEE 802.3 CRC32 checksum of `data`.
pub fn crc32(data: &[u8]) -> u32 {
    crc32_update(0, data)
}

/// Incrementally updates a CRC32 checksum with `data`.
pub fn crc32_update(prev_crc: u32, data: &[u8]) -> u32 {
    let mut crc = !prev_crc;
    let mut chunks = data.chunks_exact(8);
    for chunk in &mut chunks {
        let lo = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) ^ crc;
        let hi = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        crc = CRC32_TABLES[7][(lo & 0xFF) as usize]
            ^ CRC32_TABLES[6][((lo >> 8) & 0xFF) as usize]
            ^ CRC32_TABLES[5][((lo >> 16) & 0xFF) as usize]
            ^ CRC32_TABLES[4][((lo >> 24) & 0xFF) as usize]
            ^ CRC32_TABLES[3][(hi & 0xFF) as usize]
            ^ CRC32_TABLES[2][((hi >> 8) & 0xFF) as usize]
            ^ CRC32_TABLES[1][((hi >> 16) & 0xFF) as usize]
            ^ CRC32_TABLES[0][((hi >> 24) & 0xFF) as usize];
    }
    for &b in chunks.remainder() {
        crc = CRC32_TABLES[0][((crc ^ b as u32) & 0xFF) as usize] ^ (crc >> 8);
    }
    !crc
}

/// Returns true if `data` starts with the RFC 1952 gzip magic bytes `0x1F 0x8B`.
#[inline]
pub fn is_gzip(data: &[u8]) -> bool {
    data.len() >= 2 && data[0] == 0x1F && data[1] == 0x8B
}

// ---------------------------------------------------------------------------
// Fast LSB-first BitReader
// ---------------------------------------------------------------------------

struct BitReader<'a> {
    buf: &'a [u8],
    pos: usize,
    bitbuf: u64,
    bitcnt: u32,
}

impl<'a> BitReader<'a> {
    #[inline]
    fn new(buf: &'a [u8], pos: usize) -> Self {
        Self {
            buf,
            pos,
            bitbuf: 0,
            bitcnt: 0,
        }
    }

    /// Ensures at least 32 bits are buffered when enough input remains.
    /// Keeps bitcnt in [0, 63] with zero dirty bits above bitcnt.
    #[inline(always)]
    fn refill(&mut self) {
        if self.bitcnt < 32 {
            if self.pos + 4 <= self.buf.len() {
                let word = u32::from_le_bytes([
                    self.buf[self.pos],
                    self.buf[self.pos + 1],
                    self.buf[self.pos + 2],
                    self.buf[self.pos + 3],
                ]) as u64;
                self.bitbuf |= word << self.bitcnt;
                self.pos += 4;
                self.bitcnt += 32;
            } else {
                while self.bitcnt <= 56 && self.pos < self.buf.len() {
                    self.bitbuf |= (self.buf[self.pos] as u64) << self.bitcnt;
                    self.pos += 1;
                    self.bitcnt += 8;
                }
            }
        }
    }

    #[inline(always)]
    fn peek_bits(&self, n: u32) -> u32 {
        (self.bitbuf & ((1u64 << n) - 1)) as u32
    }

    #[inline(always)]
    fn consume_bits(&mut self, n: u32) -> Result<(), MpsError> {
        if self.bitcnt < n {
            return Err(MpsError::UnexpectedEof(
                "DEFLATE stream ended mid-symbol".to_string(),
            ));
        }
        self.bitbuf >>= n;
        self.bitcnt -= n;
        Ok(())
    }

    #[inline(always)]
    fn read_bits(&mut self, n: u32) -> Result<u32, MpsError> {
        if n == 0 {
            return Ok(0);
        }
        if self.bitcnt < n {
            self.refill();
            if self.bitcnt < n {
                return Err(MpsError::UnexpectedEof(
                    "DEFLATE stream ended while reading bits".to_string(),
                ));
            }
        }
        let val = (self.bitbuf & ((1u64 << n) - 1)) as u32;
        self.bitbuf >>= n;
        self.bitcnt -= n;
        Ok(val)
    }

    #[inline]
    fn align_to_byte(&mut self) {
        let drop = self.bitcnt & 7;
        self.bitbuf >>= drop;
        self.bitcnt -= drop;
    }

    /// Exact byte offset in `self.buf` after aligning to a byte boundary.
    #[inline]
    fn byte_pos(&self) -> usize {
        self.pos - (self.bitcnt >> 3) as usize
    }

    /// Resets reader directly to a byte-aligned position (used after stored blocks).
    #[inline]
    fn set_byte_pos(&mut self, new_pos: usize) {
        self.pos = new_pos;
        self.bitbuf = 0;
        self.bitcnt = 0;
    }
}

// ---------------------------------------------------------------------------
// Two-Level Canonical Huffman Lookup Table
// ---------------------------------------------------------------------------

const MAX_BITS: usize = 15;
const PRIMARY_BITS: u32 = 10;
const PRIMARY_SIZE: usize = 1 << PRIMARY_BITS;
const PRIMARY_MASK: u32 = (PRIMARY_SIZE as u32) - 1;
const SUBTABLE_FLAG: u32 = 0x8000_0000;

struct HuffTable {
    /// Entry format:
    /// - 0: invalid code
    /// - Direct (bit 31 == 0): `(symbol << 8) | len`
    /// - Subtable pointer (bit 31 == 1): `SUBTABLE_FLAG | (sub_offset << 8) | sub_bits`
    primary: [u32; PRIMARY_SIZE],
    secondary: Vec<u32>,
    is_empty: bool,
}

#[inline]
fn reverse_bits(mut v: u32, len: u32) -> u32 {
    v = v.reverse_bits();
    v >> (32 - len)
}

impl HuffTable {
    /// Builds a canonical Huffman decoding table from symbol code lengths.
    ///
    /// If `allow_empty` is true (distance tables), an all-zero table is accepted per RFC 1951.
    /// Single-symbol length-1 trees are accepted for all tables per RFC 1951 / zlib.
    fn build(lengths: &[u8], allow_empty: bool) -> Result<Self, MpsError> {
        let mut bl_count = [0u32; MAX_BITS + 1];
        let mut max_len = 0usize;
        let mut num_syms = 0usize;

        for &len in lengths {
            let l = len as usize;
            if l > MAX_BITS {
                return Err(MpsError::InvalidDeflate(format!(
                    "Huffman code length {} exceeds maximum {}",
                    l, MAX_BITS
                )));
            }
            if l > 0 {
                bl_count[l] += 1;
                if l > max_len {
                    max_len = l;
                }
                num_syms += 1;
            }
        }

        if num_syms == 0 {
            if allow_empty {
                return Ok(Self {
                    primary: [0; PRIMARY_SIZE],
                    secondary: Vec::new(),
                    is_empty: true,
                });
            }
            return Err(MpsError::InvalidDeflate(
                "Huffman tree has zero symbols".to_string(),
            ));
        }

        // Check Kraft inequality for oversubscribed / incomplete trees.
        let mut left: i32 = 1;
        for bits in 1..=MAX_BITS {
            left <<= 1;
            left -= bl_count[bits] as i32;
            if left < 0 {
                return Err(MpsError::InvalidDeflate(
                    "oversubscribed Huffman code tree".to_string(),
                ));
            }
        }
        if left > 0 {
            // Incomplete tree: RFC 1951 / zlib permits a single-symbol tree of length 1.
            let single_len1 = num_syms == 1 && bl_count[1] == 1;
            if !single_len1 {
                return Err(MpsError::InvalidDeflate(
                    "incomplete Huffman code tree".to_string(),
                ));
            }
        }

        // Assign canonical codes (MSB-first).
        let mut next_code = [0u32; MAX_BITS + 1];
        let mut code = 0u32;
        for bits in 1..=max_len {
            code = (code + bl_count[bits - 1]) << 1;
            next_code[bits] = code;
        }

        let mut primary = [0u32; PRIMARY_SIZE];
        let mut secondary = Vec::new();

        // First pass: fill direct entries (len <= PRIMARY_BITS) and measure subtable widths.
        let mut sub_max_bits = [0u8; PRIMARY_SIZE];
        let mut long_codes: Vec<(u32, u8, u16)> = Vec::new();

        for (sym, &len_u8) in lengths.iter().enumerate() {
            let len = len_u8 as usize;
            if len == 0 {
                continue;
            }
            let c = next_code[len];
            next_code[len] += 1;
            let rev = reverse_bits(c, len as u32);

            if len <= PRIMARY_BITS as usize {
                let entry = ((sym as u32) << 8) | (len as u32);
                let step = 1usize << len;
                let mut idx = rev as usize;
                while idx < PRIMARY_SIZE {
                    primary[idx] = entry;
                    idx += step;
                }
            } else {
                let prefix = (rev & PRIMARY_MASK) as usize;
                let extra = (len - PRIMARY_BITS as usize) as u8;
                if extra > sub_max_bits[prefix] {
                    sub_max_bits[prefix] = extra;
                }
                long_codes.push((rev, len_u8, sym as u16));
            }
        }

        // Allocate subtables for prefixes that have codes longer than PRIMARY_BITS.
        if !long_codes.is_empty() {
            for prefix in 0..PRIMARY_SIZE {
                let extra = sub_max_bits[prefix];
                if extra > 0 {
                    let offset = secondary.len() as u32;
                    let size = 1usize << extra;
                    secondary.resize(secondary.len() + size, 0);
                    primary[prefix] = SUBTABLE_FLAG | (offset << 8) | (extra as u32);
                }
            }

            for (rev, len_u8, sym) in long_codes {
                let prefix = (rev & PRIMARY_MASK) as usize;
                let p_entry = primary[prefix];
                let sub_offset = ((p_entry & !SUBTABLE_FLAG) >> 8) as usize;
                let sub_bits = (p_entry & 0xFF) as usize;
                let sub_size = 1usize << sub_bits;
                let suffix_len = (len_u8 as usize) - (PRIMARY_BITS as usize);
                let suffix = (rev >> PRIMARY_BITS) as usize;
                let entry = ((sym as u32) << 8) | (suffix_len as u32);
                let step = 1usize << suffix_len;
                let mut idx = suffix;
                while idx < sub_size {
                    secondary[sub_offset + idx] = entry;
                    idx += step;
                }
            }
        }

        Ok(Self {
            primary,
            secondary,
            is_empty: false,
        })
    }

    /// Decodes one symbol from `br`. Caller should ensure `br.refill()` was called.
    #[inline(always)]
    fn decode(&self, br: &mut BitReader<'_>) -> Result<u32, MpsError> {
        if self.is_empty {
            return Err(MpsError::InvalidDeflate(
                "attempted to decode from empty Huffman table".to_string(),
            ));
        }
        if br.bitcnt < 15 {
            br.refill();
        }
        let idx = (br.bitbuf & PRIMARY_MASK as u64) as usize;
        let entry = self.primary[idx];
        if entry == 0 {
            return Err(MpsError::InvalidDeflate(
                "invalid Huffman code in primary table".to_string(),
            ));
        }
        if entry & SUBTABLE_FLAG == 0 {
            let len = entry & 0xFF;
            if br.bitcnt < len {
                return Err(MpsError::UnexpectedEof(
                    "DEFLATE stream truncated inside Huffman code".to_string(),
                ));
            }
            br.bitbuf >>= len;
            br.bitcnt -= len;
            return Ok(entry >> 8);
        }

        // Two-level lookup for codes longer than PRIMARY_BITS.
        if br.bitcnt < PRIMARY_BITS {
            return Err(MpsError::UnexpectedEof(
                "DEFLATE stream truncated before subtable lookup".to_string(),
            ));
        }
        let sub_offset = ((entry & !SUBTABLE_FLAG) >> 8) as usize;
        let sub_bits = entry & 0xFF;
        let sub_idx = ((br.bitbuf >> PRIMARY_BITS) & ((1u64 << sub_bits) - 1)) as usize;
        let sub_entry = self.secondary[sub_offset + sub_idx];
        if sub_entry == 0 {
            return Err(MpsError::InvalidDeflate(
                "invalid Huffman code in secondary table".to_string(),
            ));
        }
        let suffix_len = sub_entry & 0xFF;
        let total_len = PRIMARY_BITS + suffix_len;
        if br.bitcnt < total_len {
            return Err(MpsError::UnexpectedEof(
                "DEFLATE stream truncated inside long Huffman code".to_string(),
            ));
        }
        br.bitbuf >>= total_len;
        br.bitcnt -= total_len;
        Ok(sub_entry >> 8)
    }
}

// ---------------------------------------------------------------------------
// RFC 1951 Tables (Fixed Huffman, Length/Distance Bases & Extra Bits)
// ---------------------------------------------------------------------------

struct FixedTables {
    litlen: HuffTable,
    dist: HuffTable,
}

fn fixed_tables() -> &'static FixedTables {
    static FIXED: OnceLock<FixedTables> = OnceLock::new();
    FIXED.get_or_init(|| {
        let mut litlen_lens = [0u8; 288];
        for i in 0..=143 {
            litlen_lens[i] = 8;
        }
        for i in 144..=255 {
            litlen_lens[i] = 9;
        }
        for i in 256..=279 {
            litlen_lens[i] = 7;
        }
        for i in 280..=287 {
            litlen_lens[i] = 8;
        }
        let dist_lens = [5u8; 32];
        FixedTables {
            litlen: HuffTable::build(&litlen_lens, false).expect("valid fixed litlen table"),
            dist: HuffTable::build(&dist_lens, false).expect("valid fixed dist table"),
        }
    })
}

const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];

const LEN_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];

const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];

const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

const CODELEN_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

// ---------------------------------------------------------------------------
// DEFLATE Block Decoder
// ---------------------------------------------------------------------------

fn decode_huffman_block(
    br: &mut BitReader<'_>,
    litlen: &HuffTable,
    dist_table: &HuffTable,
    out: &mut Vec<u8>,
    member_start: usize,
) -> Result<(), MpsError> {
    loop {
        if br.bitcnt < 32 {
            br.refill();
        }
        let sym = litlen.decode(br)?;
        if sym < 256 {
            out.push(sym as u8);
        } else if sym == 256 {
            return Ok(());
        } else if sym <= 285 {
            let len_idx = (sym - 257) as usize;
            let extra_len_bits = LEN_EXTRA[len_idx] as u32;
            let extra_len = if extra_len_bits > 0 {
                if br.bitcnt < extra_len_bits {
                    br.refill();
                }
                let v = br.peek_bits(extra_len_bits);
                br.consume_bits(extra_len_bits)?;
                v as usize
            } else {
                0
            };
            let match_len = LEN_BASE[len_idx] as usize + extra_len;

            let dist_sym = dist_table.decode(br)? as usize;
            if dist_sym >= 30 {
                return Err(MpsError::InvalidDeflate(format!(
                    "invalid distance symbol {}",
                    dist_sym
                )));
            }
            let extra_dist_bits = DIST_EXTRA[dist_sym] as u32;
            let extra_dist = if extra_dist_bits > 0 {
                if br.bitcnt < extra_dist_bits {
                    br.refill();
                }
                let v = br.peek_bits(extra_dist_bits);
                br.consume_bits(extra_dist_bits)?;
                v as usize
            } else {
                0
            };
            let dist = DIST_BASE[dist_sym] as usize + extra_dist;

            let produced = out.len() - member_start;
            if dist == 0 || dist > produced {
                return Err(MpsError::InvalidDeflate(format!(
                    "LZ77 distance {} exceeds current member output size {}",
                    dist, produced
                )));
            }

            let src_start = out.len() - dist;
            if dist >= match_len {
                out.extend_from_within(src_start..src_start + match_len);
            } else if dist == 1 {
                let b = out[src_start];
                out.resize(out.len() + match_len, b);
            } else {
                // Overlapping RLE copy via doubling chunks.
                let mut remaining = match_len;
                let mut avail = dist;
                while remaining > 0 {
                    let take = remaining.min(avail);
                    let start = out.len() - avail;
                    out.extend_from_within(start..start + take);
                    remaining -= take;
                    avail += take;
                }
            }
        } else {
            return Err(MpsError::InvalidDeflate(format!(
                "invalid literal/length symbol {}",
                sym
            )));
        }
    }
}

fn decode_dynamic_trees(br: &mut BitReader<'_>) -> Result<(HuffTable, HuffTable), MpsError> {
    let hlit = br.read_bits(5)? as usize + 257;
    let hdist = br.read_bits(5)? as usize + 1;
    let hclen = br.read_bits(4)? as usize + 4;

    if hlit > 286 || hdist > 32 {
        return Err(MpsError::InvalidDeflate(format!(
            "invalid dynamic header HLIT={} HDIST={}",
            hlit, hdist
        )));
    }

    let mut codelen_lens = [0u8; 19];
    for i in 0..hclen {
        codelen_lens[CODELEN_ORDER[i]] = br.read_bits(3)? as u8;
    }
    let codelen_table = HuffTable::build(&codelen_lens, false)?;

    let total = hlit + hdist;
    let mut lengths = [0u8; 286 + 32];
    let mut idx = 0usize;

    while idx < total {
        let sym = codelen_table.decode(br)?;
        match sym {
            0..=15 => {
                lengths[idx] = sym as u8;
                idx += 1;
            }
            16 => {
                if idx == 0 {
                    return Err(MpsError::InvalidDeflate(
                        "code length repeat 16 with no previous length".to_string(),
                    ));
                }
                let repeat = br.read_bits(2)? as usize + 3;
                if idx + repeat > total {
                    return Err(MpsError::InvalidDeflate(
                        "code length repeat 16 overflows table".to_string(),
                    ));
                }
                let prev = lengths[idx - 1];
                lengths[idx..idx + repeat].fill(prev);
                idx += repeat;
            }
            17 => {
                let repeat = br.read_bits(3)? as usize + 3;
                if idx + repeat > total {
                    return Err(MpsError::InvalidDeflate(
                        "code length repeat 17 overflows table".to_string(),
                    ));
                }
                lengths[idx..idx + repeat].fill(0);
                idx += repeat;
            }
            18 => {
                let repeat = br.read_bits(7)? as usize + 11;
                if idx + repeat > total {
                    return Err(MpsError::InvalidDeflate(
                        "code length repeat 18 overflows table".to_string(),
                    ));
                }
                lengths[idx..idx + repeat].fill(0);
                idx += repeat;
            }
            _ => {
                return Err(MpsError::InvalidDeflate(format!(
                    "invalid code length symbol {}",
                    sym
                )));
            }
        }
    }

    if lengths[256] == 0 {
        return Err(MpsError::InvalidDeflate(
            "dynamic literal/length tree missing end-of-block symbol 256".to_string(),
        ));
    }

    let litlen = HuffTable::build(&lengths[..hlit], false)?;
    let dist = HuffTable::build(&lengths[hlit..total], true)?;
    Ok((litlen, dist))
}

/// Decompresses a raw RFC 1951 DEFLATE stream starting at `start_pos` in `input`,
/// appending output to `out`, and returns the byte offset immediately after the
/// DEFLATE stream (aligned to a byte boundary).
fn decompress_deflate_into(
    input: &[u8],
    start_pos: usize,
    out: &mut Vec<u8>,
) -> Result<usize, MpsError> {
    let member_start = out.len();
    let mut br = BitReader::new(input, start_pos);

    loop {
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;

        match btype {
            0 => {
                // Stored (uncompressed) block.
                br.align_to_byte();
                let pos = br.byte_pos();
                if pos + 4 > input.len() {
                    return Err(MpsError::UnexpectedEof(
                        "truncated stored DEFLATE block header".to_string(),
                    ));
                }
                let len = u16::from_le_bytes([input[pos], input[pos + 1]]);
                let nlen = u16::from_le_bytes([input[pos + 2], input[pos + 3]]);
                if len != !nlen {
                    return Err(MpsError::InvalidDeflate(format!(
                        "stored block LEN/NLEN mismatch: 0x{:04x} vs 0x{:04x}",
                        len, nlen
                    )));
                }
                let data_start = pos + 4;
                let data_end = data_start + len as usize;
                if data_end > input.len() {
                    return Err(MpsError::UnexpectedEof(
                        "truncated stored DEFLATE block payload".to_string(),
                    ));
                }
                out.extend_from_slice(&input[data_start..data_end]);
                br.set_byte_pos(data_end);
            }
            1 => {
                let ft = fixed_tables();
                decode_huffman_block(&mut br, &ft.litlen, &ft.dist, out, member_start)?;
            }
            2 => {
                let (litlen, dist) = decode_dynamic_trees(&mut br)?;
                decode_huffman_block(&mut br, &litlen, &dist, out, member_start)?;
            }
            _ => {
                return Err(MpsError::InvalidDeflate(
                    "reserved DEFLATE block type 3".to_string(),
                ));
            }
        }

        if bfinal != 0 {
            br.align_to_byte();
            return Ok(br.byte_pos());
        }
    }
}

/// Decompresses a raw RFC 1951 DEFLATE buffer.
pub fn decompress_deflate(input: &[u8]) -> Result<Vec<u8>, MpsError> {
    let mut out = Vec::with_capacity(input.len().saturating_mul(4));
    decompress_deflate_into(input, 0, &mut out)?;
    Ok(out)
}

// ---------------------------------------------------------------------------
// RFC 1952 Gzip Decompressor (single & multi-member)
// ---------------------------------------------------------------------------

const FLG_FHCRC: u8 = 0x02;
const FLG_FEXTRA: u8 = 0x04;
const FLG_FNAME: u8 = 0x08;
const FLG_FCOMMENT: u8 = 0x10;
const FLG_RESERVED: u8 = 0xE0;

/// Decompresses a complete RFC 1952 gzip byte slice (including multi-member streams).
/// Verifies header flags, optional FHCRC, and per-member CRC32 and ISIZE trailers.
pub fn decompress_gzip(input: &[u8]) -> Result<Vec<u8>, MpsError> {
    if input.len() < 18 {
        return Err(MpsError::InvalidGzipHeader(
            "input shorter than minimum 18-byte gzip member".to_string(),
        ));
    }

    // Heuristic preallocation: use final member ISIZE if sane, capped to avoid OOM on bad hints.
    let hint_isize = u32::from_le_bytes([
        input[input.len() - 4],
        input[input.len() - 3],
        input[input.len() - 2],
        input[input.len() - 1],
    ]) as usize;
    let cap = if hint_isize > input.len() && hint_isize <= 256 * 1024 * 1024 {
        hint_isize
    } else {
        input.len().saturating_mul(4)
    };
    let mut out = Vec::with_capacity(cap);

    let mut pos = 0usize;
    while pos < input.len() {
        let member_header_start = pos;
        if pos + 10 > input.len() {
            return Err(MpsError::InvalidGzipHeader(
                "truncated gzip member header".to_string(),
            ));
        }
        if input[pos] != 0x1F || input[pos + 1] != 0x8B {
            return Err(MpsError::InvalidGzipHeader(format!(
                "bad magic bytes 0x{:02x} 0x{:02x} at offset {}",
                input[pos],
                input[pos + 1],
                pos
            )));
        }
        if input[pos + 2] != 8 {
            return Err(MpsError::InvalidGzipHeader(format!(
                "unsupported compression method {} (expected 8 = DEFLATE)",
                input[pos + 2]
            )));
        }
        let flg = input[pos + 3];
        if flg & FLG_RESERVED != 0 {
            return Err(MpsError::InvalidGzipHeader(format!(
                "reserved gzip header flags set: 0x{:02x}",
                flg
            )));
        }
        pos += 10; // ID1, ID2, CM, FLG, MTIME(4), XFL, OS

        if flg & FLG_FEXTRA != 0 {
            if pos + 2 > input.len() {
                return Err(MpsError::InvalidGzipHeader(
                    "truncated FEXTRA length".to_string(),
                ));
            }
            let xlen = u16::from_le_bytes([input[pos], input[pos + 1]]) as usize;
            pos += 2;
            if pos + xlen > input.len() {
                return Err(MpsError::InvalidGzipHeader(
                    "truncated FEXTRA payload".to_string(),
                ));
            }
            pos += xlen;
        }

        if flg & FLG_FNAME != 0 {
            match input[pos..].iter().position(|&b| b == 0) {
                Some(rel) => pos += rel + 1,
                None => {
                    return Err(MpsError::InvalidGzipHeader(
                        "unterminated FNAME string".to_string(),
                    ))
                }
            }
        }

        if flg & FLG_FCOMMENT != 0 {
            match input[pos..].iter().position(|&b| b == 0) {
                Some(rel) => pos += rel + 1,
                None => {
                    return Err(MpsError::InvalidGzipHeader(
                        "unterminated FCOMMENT string".to_string(),
                    ))
                }
            }
        }

        if flg & FLG_FHCRC != 0 {
            if pos + 2 > input.len() {
                return Err(MpsError::InvalidGzipHeader(
                    "truncated FHCRC field".to_string(),
                ));
            }
            let expected_crc16 = u16::from_le_bytes([input[pos], input[pos + 1]]);
            let actual_crc16 = (crc32(&input[member_header_start..pos]) & 0xFFFF) as u16;
            if expected_crc16 != actual_crc16 {
                return Err(MpsError::InvalidGzipHeader(format!(
                    "FHCRC mismatch: expected 0x{:04x}, actual 0x{:04x}",
                    expected_crc16, actual_crc16
                )));
            }
            pos += 2;
        }

        let member_out_start = out.len();
        pos = decompress_deflate_into(input, pos, &mut out)?;

        if pos + 8 > input.len() {
            return Err(MpsError::UnexpectedEof(
                "truncated gzip 8-byte trailer".to_string(),
            ));
        }
        let expected_crc = u32::from_le_bytes([
            input[pos],
            input[pos + 1],
            input[pos + 2],
            input[pos + 3],
        ]);
        let expected_isize = u32::from_le_bytes([
            input[pos + 4],
            input[pos + 5],
            input[pos + 6],
            input[pos + 7],
        ]);
        pos += 8;

        let member_bytes = &out[member_out_start..];
        let actual_crc = crc32(member_bytes);
        if actual_crc != expected_crc {
            return Err(MpsError::CrcMismatch {
                expected: expected_crc,
                actual: actual_crc,
            });
        }
        let actual_isize = member_bytes.len() as u32; // mod 2^32 per RFC 1952
        if actual_isize != expected_isize {
            return Err(MpsError::IsizeMismatch {
                expected: expected_isize,
                actual: actual_isize,
            });
        }
    }

    Ok(out)
}

/// Reads all bytes from `reader` and decompresses them as a gzip stream.
pub fn decompress_gzip_reader<R: Read>(mut reader: R) -> Result<Vec<u8>, MpsError> {
    let mut compressed = Vec::new();
    reader.read_to_end(&mut compressed)?;
    decompress_gzip(&compressed)
}

/// Streaming `std::io::Read` wrapper over a gzip source.
pub struct GzipReader<R: Read> {
    inner: Option<R>,
    decoded: Vec<u8>,
    cursor: usize,
}

impl<R: Read> GzipReader<R> {
    pub fn new(reader: R) -> Self {
        Self {
            inner: Some(reader),
            decoded: Vec::new(),
            cursor: 0,
        }
    }
}

impl<R: Read> Read for GzipReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if let Some(reader) = self.inner.take() {
            self.decoded = decompress_gzip_reader(reader)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
            self.cursor = 0;
        }
        if self.cursor >= self.decoded.len() {
            return Ok(0);
        }
        let n = (self.decoded.len() - self.cursor).min(buf.len());
        buf[..n].copy_from_slice(&self.decoded[self.cursor..self.cursor + n]);
        self.cursor += n;
        Ok(n)
    }
}

/// Helper for tests: wraps raw uncompressed data into a valid RFC 1952 gzip member
/// using stored DEFLATE blocks (BTYPE 00). Useful for self-contained roundtrip tests.
pub fn compress_gzip_stored(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() + 32);
    // Standard 10-byte gzip header.
    out.extend_from_slice(&[0x1F, 0x8B, 0x08, 0x00, 0, 0, 0, 0, 0x00, 0x03]);
    if data.is_empty() {
        // Single empty final stored block.
        out.push(0x01); // BFINAL=1, BTYPE=00
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(!0u16).to_le_bytes());
    } else {
        let mut offset = 0usize;
        while offset < data.len() {
            let chunk_len = (data.len() - offset).min(65535);
            let is_final = offset + chunk_len == data.len();
            out.push(if is_final { 0x01 } else { 0x00 });
            let len_u16 = chunk_len as u16;
            out.extend_from_slice(&len_u16.to_le_bytes());
            out.extend_from_slice(&(!len_u16).to_le_bytes());
            out.extend_from_slice(&data[offset..offset + chunk_len]);
            offset += chunk_len;
        }
    }
    let c = crc32(data);
    out.extend_from_slice(&c.to_le_bytes());
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out
}
