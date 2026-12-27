use std::io::Read;

use crate::error::MpsError;
use crate::gzip::{
    compress_gzip_stored, crc32, decompress_deflate, decompress_gzip, decompress_gzip_reader,
    is_gzip, GzipReader,
};
use crate::lp_format::parse_lp;
use crate::mps::{parse_mps, parse_mps_bytes, parse_mps_fixed};
use crate::{ObjSense, RowSense, VarType};

// ---------------------------------------------------------------------------
// Gzip / DEFLATE / CRC32 Tests
// ---------------------------------------------------------------------------

#[test]
fn test_crc32_standard_vector() {
    // IEEE 802.3 standard check value for ASCII "123456789" is 0xCBF43926.
    assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
    assert_eq!(crc32(b""), 0x0000_0000);
    // Test slicing-by-8 path (>= 8 bytes) plus remainder.
    let data: Vec<u8> = (0..1000).map(|i| (i * 31 + 7) as u8).collect();
    // Reference bitwise CRC32
    let mut ref_crc = 0xFFFF_FFFFu32;
    for &b in &data {
        ref_crc ^= b as u32;
        for _ in 0..8 {
            if ref_crc & 1 != 0 {
                ref_crc = (ref_crc >> 1) ^ 0xEDB8_8320;
            } else {
                ref_crc >>= 1;
            }
        }
    }
    assert_eq!(crc32(&data), !ref_crc);
}

#[test]
fn test_gzip_stored_roundtrip_and_multi_block() {
    // Empty payload
    let gz_empty = compress_gzip_stored(b"");
    assert!(is_gzip(&gz_empty));
    assert_eq!(decompress_gzip(&gz_empty).unwrap(), b"");

    // Multi-block (> 65535 bytes) stored gzip
    let payload: Vec<u8> = (0..150_000).map(|i| ((i * 17 + 3) & 0xFF) as u8).collect();
    let gz = compress_gzip_stored(&payload);
    assert_eq!(decompress_gzip(&gz).unwrap(), payload);

    // Streaming GzipReader check
    let mut reader = GzipReader::new(&gz[..]);
    let mut out = Vec::new();
    reader.read_to_end(&mut out).unwrap();
    assert_eq!(out, payload);
}

#[test]
fn test_gzip_fixed_huffman_and_rfc_vectors() {
    // Real zlib/gzip fixed Huffman vector for "Hello, world!\n" (BTYPE=01).
    let gz_fixed: &[u8] = &[
        0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0xff, 0xf3, 0x48, 0xcd, 0xc9, 0xc9,
        0xd7, 0x51, 0x28, 0xcf, 0x2f, 0xca, 0x49, 0x51, 0xe4, 0x02, 0x00, 0x18, 0xa7, 0x55, 0x7b,
        0x0e, 0x00, 0x00, 0x00,
    ];
    assert_eq!(decompress_gzip(gz_fixed).unwrap(), b"Hello, world!\n");

    // Real zlib/gzip fixed Huffman RLE vector (dist=1, len=19) for 20 x 'a'.
    let gz_rle: &[u8] = &[
        0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0xff, 0x4b, 0x4c, 0xc4, 0x04, 0x00,
        0xce, 0x8b, 0x6f, 0x26, 0x14, 0x00, 0x00, 0x00,
    ];
    assert_eq!(decompress_gzip(gz_rle).unwrap(), b"aaaaaaaaaaaaaaaaaaaa");

    // Raw DEFLATE fixed Huffman for overlapping dist=3, len=10 ("ABCABCABCABCA").
    let mut bits: Vec<u8> = Vec::new();
    let push_bits = |bits: &mut Vec<u8>, val: u32, n: u32| {
        for i in 0..n {
            bits.push(((val >> i) & 1) as u8);
        }
    };
    let push_bits_msb = |bits: &mut Vec<u8>, val: u32, n: u32| {
        for i in (0..n).rev() {
            bits.push(((val >> i) & 1) as u8);
        }
    };
    push_bits(&mut bits, 1, 1); // BFINAL=1
    push_bits(&mut bits, 1, 2); // BTYPE=01 (fixed Huffman)
    push_bits_msb(&mut bits, 48 + 65, 8); // 'A'
    push_bits_msb(&mut bits, 48 + 66, 8); // 'B'
    push_bits_msb(&mut bits, 48 + 67, 8); // 'C'
    push_bits_msb(&mut bits, 264 - 256, 7); // length 10
    push_bits_msb(&mut bits, 2, 5); // distance 3
    push_bits_msb(&mut bits, 0, 7); // EOB = 256

    let mut raw_deflate = vec![0u8; (bits.len() + 7) / 8];
    for (idx, &b) in bits.iter().enumerate() {
        raw_deflate[idx / 8] |= b << (idx % 8);
    }
    assert_eq!(decompress_deflate(&raw_deflate).unwrap(), b"ABCABCABCABCA");
}

#[test]
fn test_gzip_real_zlib_dynamic_huffman_mps() {
    // Real zlib level-9 dynamic Huffman (BTYPE=10) gzipped 40-column MPS file.
    let gz_dyn: &[u8] = &[
        0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0xff, 0x75, 0x97, 0xbb, 0x4e, 0xc3,
        0x40, 0x14, 0x44, 0x7b, 0x7f, 0xc5, 0x7e, 0xc2, 0xde, 0xb9, 0x7e, 0x96, 0x01, 0x22, 0x10,
        0x82, 0x44, 0x32, 0x20, 0x4a, 0x1a, 0x1a, 0x9a, 0x54, 0x14, 0xe4, 0xef, 0x89, 0x88, 0x90,
        0xa5, 0x99, 0x1d, 0x37, 0x89, 0x74, 0xac, 0x29, 0xb2, 0xe7, 0xc8, 0xce, 0x61, 0xf7, 0xbc,
        0x2f, 0xdf, 0x5f, 0xa7, 0xf3, 0xc7, 0xe7, 0xf9, 0xd4, 0xad, 0xc7, 0xf7, 0x97, 0xae, 0x1c,
        0xca, 0xf1, 0xe6, 0xb1, 0x2b, 0x4f, 0x65, 0x8d, 0xae, 0xdc, 0x97, 0x15, 0x5d, 0xd9, 0x97,
        0x35, 0xbb, 0xdb, 0xe3, 0xd3, 0xdb, 0xf3, 0xe1, 0x72, 0xc3, 0xe5, 0xfa, 0xa9, 0xb5, 0x96,
        0xbf, 0xeb, 0x72, 0xef, 0xf5, 0x4b, 0x09, 0x22, 0x6b, 0x14, 0x47, 0x20, 0x24, 0x78, 0x0d,
        0x44, 0xb6, 0x35, 0x21, 0x10, 0x02, 0x5e, 0x4b, 0x22, 0xdb, 0x9a, 0x10, 0x08, 0x49, 0x5e,
        0xeb, 0x89, 0x6c, 0x6b, 0x42, 0x20, 0xa4, 0xe7, 0xb5, 0x81, 0xc8, 0xb6, 0x26, 0x04, 0x42,
        0x06, 0x5e, 0x1b, 0x89, 0x6c, 0x6b, 0x42, 0xf4, 0x14, 0x46, 0x5e, 0x9b, 0x88, 0x6c, 0x6b,
        0x42, 0xf4, 0x14, 0x26, 0x5e, 0x9b, 0x89, 0x34, 0x0c, 0x99, 0xec, 0x29, 0xcc, 0xbc, 0xb6,
        0x10, 0x69, 0x18, 0x32, 0xdb, 0x53, 0x58, 0xc4, 0xde, 0x4a, 0xa8, 0xa1, 0xc8, 0xe2, 0x8e,
        0x21, 0x34, 0x86, 0x20, 0xa4, 0x8e, 0x84, 0xad, 0x21, 0xa4, 0x86, 0x00, 0x21, 0x95, 0x24,
        0x6c, 0x0e, 0x21, 0x39, 0x44, 0x12, 0x52, 0x4b, 0xc2, 0xf6, 0x10, 0xd2, 0x43, 0xf4, 0x84,
        0x54, 0x93, 0xb0, 0x41, 0x84, 0x04, 0x11, 0x03, 0x21, 0xf5, 0x24, 0x6c, 0x11, 0x21, 0x45,
        0xc4, 0x48, 0x48, 0x45, 0x09, 0x9b, 0x44, 0x48, 0x12, 0x31, 0x11, 0x52, 0x51, 0xc2, 0x36,
        0x11, 0xd2, 0x44, 0xcc, 0x84, 0x1a, 0xa2, 0xd8, 0x28, 0x42, 0xa2, 0x88, 0x85, 0x50, 0x43,
        0x14, 0x5b, 0x45, 0x48, 0x15, 0xa8, 0x84, 0x1a, 0xa2, 0xd8, 0x2a, 0x20, 0x55, 0x20, 0x08,
        0xa9, 0x28, 0xb0, 0x55, 0x40, 0x9f, 0x11, 0x20, 0xa4, 0xa2, 0xc0, 0x56, 0x01, 0xa9, 0x02,
        0x49, 0x48, 0x45, 0x81, 0xad, 0x02, 0x52, 0x05, 0x7a, 0x42, 0x2a, 0x0a, 0x6c, 0x15, 0x90,
        0x2a, 0x30, 0x10, 0x52, 0x51, 0x60, 0xab, 0x80, 0x54, 0x81, 0x91, 0x90, 0x8a, 0x02, 0x5b,
        0x05, 0xa4, 0x0a, 0x4c, 0x84, 0x54, 0x14, 0xd8, 0x2a, 0x20, 0x55, 0x60, 0x26, 0xd4, 0x10,
        0xc5, 0x56, 0x01, 0xa9, 0x02, 0x0b, 0xa1, 0x86, 0x28, 0xb6, 0x0a, 0x48, 0x15, 0x59, 0x09,
        0x35, 0x44, 0xb1, 0x55, 0xa4, 0x54, 0x91, 0x41, 0x48, 0x45, 0x49, 0x5b, 0x45, 0x4a, 0x15,
        0x09, 0x42, 0x2a, 0x4a, 0xda, 0x2a, 0x52, 0x5f, 0x9d, 0x92, 0x90, 0x8a, 0x92, 0xb6, 0x8a,
        0x94, 0x2a, 0xb2, 0x27, 0xa4, 0xa2, 0xa4, 0xad, 0x22, 0xa5, 0x8a, 0x1c, 0x08, 0xa9, 0x28,
        0x69, 0xab, 0x48, 0xa9, 0x22, 0x47, 0x42, 0x2a, 0x4a, 0xda, 0x2a, 0x52, 0xaa, 0xc8, 0x89,
        0x90, 0x8a, 0x92, 0xb6, 0x8a, 0x94, 0x2a, 0x72, 0x26, 0xd4, 0x10, 0xc5, 0x56, 0x91, 0x52,
        0x45, 0x2e, 0x84, 0x1a, 0xa2, 0xd8, 0x2a, 0x52, 0xaa, 0xe8, 0x2b, 0xa1, 0x86, 0x28, 0x8d,
        0x2a, 0xd6, 0x87, 0xeb, 0x5f, 0x8a, 0xcb, 0xa7, 0xbe, 0xdb, 0xd4, 0xca, 0x6c, 0xfb, 0xd5,
        0x05, 0xe5, 0x3f, 0xaa, 0xdd, 0xfe, 0x70, 0xb7, 0x7b, 0xdd, 0x75, 0xbf, 0x07, 0x1e, 0x08,
        0x15, 0xdf, 0x0c, 0x00, 0x00,
    ];
    let p = parse_mps_bytes(gz_dyn).unwrap();
    assert_eq!(p.name, "tiny_dyn");
    assert_eq!(p.n_rows, 3);
    assert_eq!(p.n_cols, 40);
    assert_eq!(p.nnz(), 80);
    assert_eq!(p.col_costs[0], 1.0);
    assert_eq!(p.col_costs[39], 40.0);
    assert_eq!(p.row_upper[0], 500.0);
    assert_eq!(p.row_lower[1], 10.0);
}

#[test]
fn test_gzip_dynamic_huffman_and_header_flags() {
    // Build a valid RFC 1951 dynamic Huffman DEFLATE block with long (>10-bit) codes
    // and wrap in a gzip member with FEXTRA + FNAME + FCOMMENT + FHCRC!
    // We create a 12-symbol canonical tree with depths up to 11 bits to exercise the
    // two-level lookup table (PRIMARY_BITS = 10 -> secondary subtable).
    //
    // Lengths for 12 symbols with Kraft sum = 1:
    // l=1 (1), l=2 (1), l=3 (1), l=4 (1), l=5 (1), l=6 (1),
    // l=7 (1), l=8 (1), l=9 (1), l=10 (1), l=11 (2).
    // Sum = 1/2 + 1/4 + ... + 1/1024 + 2/2048 = 1. Exact!
    // Symbols:
    //   'a' (97): len 1 (code 0)
    //   'b' (98): len 2 (code 10)
    //   'c' (99): len 3 (code 110)
    //   'd' (100): len 4 (code 1110)
    //   'e' (101): len 5 (code 11110)
    //   'f' (102): len 6 (code 111110)
    //   'g' (103): len 7 (code 1111110)
    //   'h' (104): len 8 (code 11111110)
    //   'i' (105): len 9 (code 111111110)
    //   'j' (106): len 10 (code 1111111110)
    //   'k' (107): len 11 (code 11111111110)
    //   EOB (256): len 11 (code 11111111111)
    let mut bits: Vec<u8> = Vec::new();
    let push_bits = |bits: &mut Vec<u8>, val: u32, n: u32| {
        for i in 0..n {
            bits.push(((val >> i) & 1) as u8);
        }
    };
    let push_bits_msb = |bits: &mut Vec<u8>, val: u32, n: u32| {
        for i in (0..n).rev() {
            bits.push(((val >> i) & 1) as u8);
        }
    };

    // BFINAL=1, BTYPE=10 (dynamic)
    push_bits(&mut bits, 1, 1);
    push_bits(&mut bits, 2, 2);
    // HLIT = 257 (0), HDIST = 1 (0), HCLEN = 19 (15)
    push_bits(&mut bits, 0, 5);
    push_bits(&mut bits, 0, 5);
    push_bits(&mut bits, 15, 4);

    // Code-length alphabet (19 entries in CODELEN_ORDER):
    // Give 16 symbols length 4 so Kraft sum = 16/16 = 1!
    // Active codelen symbols: 0,1,2,3,4,5,6,7,8,9,10,11,16,17,18,12 -> 16 symbols of length 4.
    let codelen_order = [
        16usize, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];
    let mut cl_lens = [0u8; 19];
    for s in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 16, 17, 18] {
        cl_lens[s] = 4;
    }
    for &s in &codelen_order {
        push_bits(&mut bits, cl_lens[s] as u32, 3);
    }
    // Canonical codes for cl_lens (sorted by symbol id since all have len 4):
    // sym 0->0, 1->1, ..., 12->12, 16->13, 17->14, 18->15
    let cl_code = |s: usize| -> u32 {
        if s <= 12 {
            s as u32
        } else {
            match s {
                16 => 13,
                17 => 14,
                18 => 15,
                _ => unreachable!(),
            }
        }
    };

    // Emit 257 litlen lengths + 1 dist length (0):
    // 0..97: 97 zeros using sym 18 (repeat 0 for 11+86 = 97)
    push_bits_msb(&mut bits, cl_code(18), 4);
    push_bits(&mut bits, 97 - 11, 7);
    // 97..=107: lengths 1..=11
    for l in 1..=11 {
        push_bits_msb(&mut bits, cl_code(l), 4);
    }
    // 108..256: 148 zeros -> 138 (sym 18, extra 127) + 10 (sym 17, extra 7)
    push_bits_msb(&mut bits, cl_code(18), 4);
    push_bits(&mut bits, 138 - 11, 7);
    push_bits_msb(&mut bits, cl_code(17), 4);
    push_bits(&mut bits, 10 - 3, 3);
    // 256 (EOB): length 11
    push_bits_msb(&mut bits, cl_code(11), 4);
    // dist[0]: length 0 (tests empty distance tree allowed in RFC 1951!)
    push_bits_msb(&mut bits, cl_code(0), 4);

    // Emit payload: "abcdefghijkka"
    let emit_sym = |bits: &mut Vec<u8>, ch: u8| {
        let len = (ch - b'a' + 1) as u32; // 1..=11
        let code = if len < 11 {
            ((1u32 << (len - 1)) - 1) << 1
        } else {
            0b111_1111_1110u32
        };
        push_bits_msb(bits, code, len);
    };
    let expected = b"abcdefghijkka";
    for &c in expected {
        emit_sym(&mut bits, c);
    }
    // EOB: 11 ones
    push_bits_msb(&mut bits, 0b111_1111_1111u32, 11);

    let mut deflate_bytes = vec![0u8; (bits.len() + 7) / 8];
    for (idx, &b) in bits.iter().enumerate() {
        deflate_bytes[idx / 8] |= b << (idx % 8);
    }

    // Wrap in gzip with FEXTRA + FNAME + FCOMMENT + FHCRC.
    let mut gz = Vec::new();
    let flg = 0x02 | 0x04 | 0x08 | 0x10;
    gz.extend_from_slice(&[0x1F, 0x8B, 0x08, flg, 1, 2, 3, 4, 0, 3]);
    // FEXTRA: 4 bytes
    gz.extend_from_slice(&4u16.to_le_bytes());
    gz.extend_from_slice(b"ABCD");
    // FNAME
    gz.extend_from_slice(b"test.mps\0");
    // FCOMMENT
    gz.extend_from_slice(b"unit test comment\0");
    // FHCRC
    let hcrc = (crc32(&gz) & 0xFFFF) as u16;
    gz.extend_from_slice(&hcrc.to_le_bytes());
    // DEFLATE payload
    gz.extend_from_slice(&deflate_bytes);
    // Trailer
    gz.extend_from_slice(&crc32(expected).to_le_bytes());
    gz.extend_from_slice(&(expected.len() as u32).to_le_bytes());

    let decoded = decompress_gzip(&gz).unwrap();
    assert_eq!(decoded, expected);

    // Multi-member concatenation of two gzip members!
    let mut multi = gz.clone();
    multi.extend_from_slice(&compress_gzip_stored(b"_SECOND_MEMBER"));
    let decoded_multi = decompress_gzip_reader(&multi[..]).unwrap();
    assert_eq!(decoded_multi, b"abcdefghijkka_SECOND_MEMBER");
}

#[test]
fn test_gzip_error_detection() {
    let mut gz = compress_gzip_stored(b"integrity check");
    // Corrupt CRC32
    let len = gz.len();
    gz[len - 8] ^= 0x01;
    assert!(matches!(
        decompress_gzip(&gz),
        Err(MpsError::CrcMismatch { .. })
    ));

    // Corrupt ISIZE (restore CRC first)
    gz[len - 8] ^= 0x01;
    gz[len - 4] ^= 0x01;
    assert!(matches!(
        decompress_gzip(&gz),
        Err(MpsError::IsizeMismatch { .. })
    ));

    // Corrupt magic
    let mut bad_magic = compress_gzip_stored(b"abc");
    bad_magic[0] = 0x00;
    assert!(matches!(
        decompress_gzip(&bad_magic),
        Err(MpsError::InvalidGzipHeader(_))
    ));
}

// ---------------------------------------------------------------------------
// MPS Parser Tests
// ---------------------------------------------------------------------------

#[test]
fn test_mps_ranges_sign_rules() {
    let mps = "\
* RANGES sign convention test
NAME          ranges_test
ROWS
 N  OBJ
 L  R_L_POS
 L  R_L_NEG
 G  R_G_POS
 G  R_G_NEG
 E  R_E_POS
 E  R_E_NEG
 E  R_E_ZERO
 L  R_L_ZERO
COLUMNS
    x         OBJ       1.0
    x         R_L_POS   1.0
    x         R_L_NEG   1.0
    x         R_G_POS   1.0
    x         R_G_NEG   1.0
    x         R_E_POS   1.0
    x         R_E_NEG   1.0
    x         R_E_ZERO  1.0
    x         R_L_ZERO  1.0
RHS
    RHS1      R_L_POS   10.0   R_L_NEG   10.0
    RHS1      R_G_POS   10.0   R_G_NEG   10.0
    RHS1      R_E_POS   10.0   R_E_NEG   10.0
    RHS1      R_E_ZERO  10.0   R_L_ZERO  10.0
RANGES
    RNG1      R_L_POS   3.0    R_L_NEG   -3.0
    RNG1      R_G_POS   3.0    R_G_NEG   -3.0
    RNG1      R_E_POS   3.0    R_E_NEG   -3.0
    RNG1      R_E_ZERO  0.0    R_L_ZERO  0.0
ENDATA
";
    let p = parse_mps(mps).unwrap();
    assert_eq!(p.name, "ranges_test");
    assert_eq!(p.n_rows, 8);
    assert_eq!(p.n_cols, 1);

    // L with +3 or -3 -> [7, 10]
    assert_eq!(p.row_senses[0], RowSense::Range);
    assert_eq!((p.row_lower[0], p.row_upper[0]), (7.0, 10.0));
    assert_eq!((p.rhs[0], p.range_vals[0]), (7.0, 3.0));
    assert_eq!((p.row_lower[1], p.row_upper[1]), (7.0, 10.0));

    // G with +3 or -3 -> [10, 13]
    assert_eq!(p.row_senses[2], RowSense::Range);
    assert_eq!((p.row_lower[2], p.row_upper[2]), (10.0, 13.0));
    assert_eq!((p.rhs[2], p.range_vals[2]), (10.0, 3.0));
    assert_eq!((p.row_lower[3], p.row_upper[3]), (10.0, 13.0));

    // E with +3 -> [10, 13], E with -3 -> [7, 10]
    assert_eq!(p.row_senses[4], RowSense::Range);
    assert_eq!((p.row_lower[4], p.row_upper[4]), (10.0, 13.0));
    assert_eq!((p.rhs[4], p.range_vals[4]), (10.0, 3.0));

    assert_eq!(p.row_senses[5], RowSense::Range);
    assert_eq!((p.row_lower[5], p.row_upper[5]), (7.0, 10.0));
    assert_eq!((p.rhs[5], p.range_vals[5]), (7.0, 3.0));

    // Zero range collapses to Eq [10, 10]
    assert_eq!(p.row_senses[6], RowSense::Eq);
    assert_eq!((p.row_lower[6], p.row_upper[6]), (10.0, 10.0));
    assert_eq!(p.row_senses[7], RowSense::Eq);
    assert_eq!((p.row_lower[7], p.row_upper[7]), (10.0, 10.0));
}

#[test]
fn test_mps_bounds_and_intorg_semantics() {
    let mps = "\
NAME          bounds_intorg
ROWS
 N  OBJ
 L  R1
COLUMNS
    M1        'MARKER'                 'INTORG'
    i_bare    OBJ       1      R1       1
    i_lo0     OBJ       1      R1       1
    i_lo5     OBJ       1      R1       1
    i_up5     OBJ       1      R1       1
    i_pl      OBJ       1      R1       1
    i_mi      OBJ       1      R1       1
    i_fr      OBJ       1      R1       1
    i_fx3     OBJ       1      R1       1
    i_bv      OBJ       1      R1       1
    i_li2     OBJ       1      R1       1
    i_ui7     OBJ       1      R1       1
    M2        'MARKER'                 'INTEND'
    c_def     OBJ       1      R1       1
    c_lo_up   OBJ       1      R1       1
    c_mi_up   OBJ       1      R1       1
    c_fr      OBJ       1      R1       1
    c_bv      OBJ       1      R1       1
    c_li_ui   OBJ       1      R1       1
RHS
    R1        100.0
BOUNDS
 LO BND       i_lo0     0
 LO BND       i_lo5     5
 UP BND       i_up5     5
 PL BND       i_pl
 MI BND       i_mi
 FR BND       i_fr
 FX BND       i_fx3     3
 BV BND       i_bv
 LI BND       i_li2     2
 UI BND       i_ui7     7
 LO BND       c_lo_up   -2.5
 UP BND       c_lo_up   4.5
 MI BND       c_mi_up
 UP BND       c_mi_up   0.0
 FR BND       c_fr
 BV BND       c_bv
 LI BND       c_li_ui   1
 UI BND       c_li_ui   9
ENDATA
";
    let p = parse_mps(mps).unwrap();
    let get = |name: &str| {
        let j = p.col_names.iter().position(|n| n == name).unwrap();
        (p.col_lower[j], p.col_upper[j], p.var_types[j])
    };

    // Empty RHS set name parsed cleanly
    assert_eq!(p.row_upper[0], 100.0);

    // INTORG without any BOUNDS -> [0, 1] Binary
    assert_eq!(get("i_bare"), (0.0, 1.0, VarType::Binary));
    // INTORG with LO -> [lo, +inf] Integer (matches HiGHS/MIPLIB 2017)
    assert_eq!(get("i_lo0"), (0.0, f64::INFINITY, VarType::Integer));
    assert_eq!(get("i_lo5"), (5.0, f64::INFINITY, VarType::Integer));
    assert_eq!(get("i_up5"), (0.0, 5.0, VarType::Integer));
    assert_eq!(get("i_pl"), (0.0, f64::INFINITY, VarType::Integer));
    assert_eq!(
        get("i_mi"),
        (f64::NEG_INFINITY, f64::INFINITY, VarType::Integer)
    );
    assert_eq!(
        get("i_fr"),
        (f64::NEG_INFINITY, f64::INFINITY, VarType::Integer)
    );
    assert_eq!(get("i_fx3"), (3.0, 3.0, VarType::Integer));
    assert_eq!(get("i_bv"), (0.0, 1.0, VarType::Binary));
    assert_eq!(get("i_li2"), (2.0, f64::INFINITY, VarType::Integer));
    assert_eq!(get("i_ui7"), (0.0, 7.0, VarType::Integer));

    // Continuous and BOUNDS-upgraded variables
    assert_eq!(get("c_def"), (0.0, f64::INFINITY, VarType::Continuous));
    assert_eq!(get("c_lo_up"), (-2.5, 4.5, VarType::Continuous));
    assert_eq!(get("c_mi_up"), (f64::NEG_INFINITY, 0.0, VarType::Continuous));
    assert_eq!(
        get("c_fr"),
        (f64::NEG_INFINITY, f64::INFINITY, VarType::Continuous)
    );
    assert_eq!(get("c_bv"), (0.0, 1.0, VarType::Binary));
    assert_eq!(get("c_li_ui"), (1.0, 9.0, VarType::Integer));
}

#[test]
fn test_mps_sc_si_clean_error() {
    let mps_sc = "\
NAME sc_test
ROWS
 N OBJ
 L R1
COLUMNS
 x OBJ 1
 x R1  1
BOUNDS
 SC BND x 10
ENDATA
";
    assert!(matches!(
        parse_mps(mps_sc),
        Err(MpsError::UnsupportedBoundType { bound_type, .. }) if bound_type == "SC"
    ));

    let mps_si = mps_sc.replace("SC BND", "SI BND");
    assert!(matches!(
        parse_mps(&mps_si),
        Err(MpsError::UnsupportedBoundType { bound_type, .. }) if bound_type == "SI"
    ));
}

#[test]
fn test_mps_unsupported_sections_return_error() {
    // SOS1 regression case: previously silently skipped, yielding LP optimum -8 instead of -6.
    let mps_sos1 = "\
NAME sos1_test
ROWS
 N obj
 L r1
COLUMNS
 x obj -1 r1 1
 y obj -2 r1 1
RHS
 R r1 5
BOUNDS
 UP B x 3
 UP B y 3
SOS
 S1 s1
    x 1
    y 2
ENDATA
";
    let err = parse_mps(mps_sos1).unwrap_err();
    assert!(matches!(
        err,
        MpsError::UnsupportedSection { line: 13, ref section } if section == "SOS"
    ));
    assert!(err.to_string().contains("unsupported MPS section 'SOS'"));
    // Also rejected in gzipped and fixed-format inputs.
    let gz_sos1 = compress_gzip_stored(mps_sos1.as_bytes());
    assert!(matches!(
        parse_mps_bytes(&gz_sos1),
        Err(MpsError::UnsupportedSection { line: 13, ref section }) if section == "SOS"
    ));
    let mps_sos_fixed = "\
NAME          FIXED_SOS
ROWS
 N  OBJ
 L  R1
COLUMNS
    X1        OBJ       -1.0
    X1        R1        1.0
RHS
    RHS1      R1        5.0
BOUNDS
 UP BND       X1        3.0
SOS
 S1 S1
    X1        1.0
ENDATA
";
    assert!(matches!(
        parse_mps_fixed(mps_sos_fixed.as_bytes()),
        Err(MpsError::UnsupportedSection { line: 12, ref section }) if section == "SOS"
    ));

    // All 6 unsupported MPS sections must return UnsupportedSection.
    let cases: [(&str, &str); 6] = [
        ("SOS", "SOS\n S1 s1\n    x 1\n"),
        ("INDICATORS", "INDICATORS\n IF r1 b 1\n"),
        ("QUADOBJ", "QUADOBJ\n    x x 2.0\n"),
        ("QMATRIX", "QMATRIX\n    x x 2.0\n"),
        ("LAZYCONS", "LAZYCONS\n L lazy1\n"),
        ("USERCUTS", "USERCUTS\n L cut1\n"),
    ];
    for (expected_section, extra) in cases {
        let mps = format!(
            "\
NAME unsupported_{expected_section}
ROWS
 N obj
 L r1
COLUMNS
 M1 'MARKER' 'INTORG'
 b obj -1
 M2 'MARKER' 'INTEND'
 x obj -1 r1 1
RHS
 R r1 1
BOUNDS
 BV B b
 UP B x 5
{extra}ENDATA
"
        );
        let err = parse_mps(&mps).unwrap_err();
        assert!(
            matches!(
                err,
                MpsError::UnsupportedSection { line: 15, ref section } if section == expected_section
            ),
            "expected UnsupportedSection('{expected_section}') at line 15, got {err:?}"
        );
        assert!(
            err.to_string()
                .contains(&format!("unsupported MPS section '{expected_section}'")),
            "unexpected error display: {err}"
        );
    }
}

#[test]
fn test_mps_crossed_bounds_and_empty_integer_domain_pass_through() {
    let crossed = "\
NAME crossed_bounds
ROWS
 N obj
 L r1
COLUMNS
 x obj -1 r1 1
RHS
 R r1 100
BOUNDS
 LO B x 3
 UP B x 2
ENDATA
";
    let p = parse_mps(crossed).unwrap();
    assert_eq!(p.col_lower, vec![3.0]);
    assert_eq!(p.col_upper, vec![2.0]);
    assert_eq!(p.var_types, vec![VarType::Continuous]);

    let empty_int = "\
NAME empty_int_domain
ROWS
 N obj
 L r1
COLUMNS
 M1 'MARKER' 'INTORG'
 x obj -1 r1 1
 M2 'MARKER' 'INTEND'
RHS
 R r1 100
BOUNDS
 LO B x 2.2
 UP B x 2.8
ENDATA
";
    let p_int = parse_mps(empty_int).unwrap();
    assert_eq!(p_int.col_lower, vec![2.2]);
    assert_eq!(p_int.col_upper, vec![2.8]);
    assert_eq!(p_int.var_types, vec![VarType::Integer]);
}

#[test]
fn test_mps_duplicates_objname_objsense_negzero_sci_and_gzip() {
    let mps = "\
* Comment line with $ and symbols
NAME          complex_case
OBJSENSE
  MAX
OBJNAME
  OBJ_SECOND

ROWS
 N  OBJ_FIRST
 N  OBJ_SECOND
 L  R1
 E  R2
 G  R3
COLUMNS
    x1        OBJ_FIRST  99.0   OBJ_SECOND 1.5e+1
    x1        OBJ_SECOND -2.5   R1         3.0
    x1        R1         -3.0   R2         2.5D-1   $ inline comment
    x1        R2         0.75
    x2        OBJ_SECOND -0.0   R1         -0.0
    x2        R3         4.0
RHS
    RHS_A     OBJ_SECOND 10.0   R2         5.0
    RHS_B     R2         999.0
BOUNDS
    UP        x1         20.0
    BV        x2
ENDATA
";
    // Test both plain and gzipped roundtrip!
    let gz = compress_gzip_stored(mps.as_bytes());
    let p = parse_mps_bytes(&gz).unwrap();

    assert_eq!(p.sense, ObjSense::Max);
    assert_eq!(p.obj_name, "OBJ_SECOND");
    assert_eq!(p.obj_offset, -10.0);
    assert_eq!(p.n_rows, 3);
    assert_eq!(p.n_cols, 2);

    // Duplicate obj entries accumulated: 15.0 + (-2.5) = 12.5
    assert_eq!(p.col_costs[0], 12.5);
    // Negative zero canonicalized to +0.0
    assert_eq!(p.col_costs[1], 0.0);
    assert!(!p.col_costs[1].is_sign_negative());

    // Column x1: R1 had 3.0 + (-3.0) = 0.0 (cancelled and stripped!), R2 had 0.25 + 0.75 = 1.0
    assert_eq!(p.col_starts, vec![0, 1, 2]);
    assert_eq!(p.row_indices, vec![1, 2]);
    assert_eq!(p.values, vec![1.0, 4.0]);

    // RHS_B ignored, RHS_A kept
    assert_eq!(p.row_lower[1], 5.0);
    assert_eq!(p.row_upper[1], 5.0);

    // Blank BOUNDS set name parsed cleanly
    assert_eq!(p.col_upper[0], 20.0);
    assert_eq!(p.var_types[1], VarType::Binary);
    assert_eq!((p.col_lower[1], p.col_upper[1]), (0.0, 1.0));

    // CSR transpose check
    let (row_starts, col_idx, vals) = p.to_csr();
    assert_eq!(row_starts, vec![0, 0, 1, 2]);
    assert_eq!(col_idx, vec![0, 1]);
    assert_eq!(vals, vec![1.0, 4.0]);
}

#[test]
fn test_mps_fixed_format_with_spaces_in_names() {
    // Fixed-format MPS columns:
    // Field 1: 2..=3, Field 2: 5..=12, Field 3: 15..=22, Field 4: 25..=36
    let mps = "\
NAME          FIXED 1
ROWS
 N  OBJ ROW
 L  ROW 1
COLUMNS
    VAR 1     OBJ ROW   2.5
    VAR 1     ROW 1     3.0
RHS
              ROW 1     12.0
BOUNDS
 UP           VAR 1     8.0
ENDATA
";
    let p = parse_mps_fixed(mps.as_bytes()).unwrap();
    assert_eq!(p.name, "FIXED 1");
    assert_eq!(p.obj_name, "OBJ ROW");
    assert_eq!(p.row_names, vec!["ROW 1"]);
    assert_eq!(p.col_names, vec!["VAR 1"]);
    assert_eq!(p.col_costs, vec![2.5]);
    assert_eq!(p.values, vec![3.0]);
    assert_eq!(p.row_upper, vec![12.0]);
    assert_eq!(p.col_upper, vec![8.0]);
}

// ---------------------------------------------------------------------------
// LP Format Parser Tests
// ---------------------------------------------------------------------------

#[test]
fn test_lp_format_parser() {
    let lp = "\
\\ Simple mixed-integer LP test
Maximize
  profit: 3 x1 + 2.5 x2 - x3 + 10
Subject To
  cap1: 2 x1 + x2 + x1 <= 20
  demand: x2 - 0.5 x3 >= 4
  bal: x1 + x2 + x3 = 12
Bounds
  -5 <= x1 <= 10
  x2 free
  x3 >= 0
General
  x1
Binary
  x3
End
";
    let p = parse_lp(lp).unwrap();
    assert_eq!(p.sense, ObjSense::Max);
    assert_eq!(p.obj_name, "profit");
    assert_eq!(p.obj_offset, 10.0);
    assert_eq!(p.n_rows, 3);
    assert_eq!(p.n_cols, 3);
    assert_eq!(p.row_names, vec!["cap1", "demand", "bal"]);
    assert_eq!(p.row_senses, vec![RowSense::Le, RowSense::Ge, RowSense::Eq]);
    assert_eq!(p.rhs, vec![20.0, 4.0, 12.0]);

    // Check column ordering (from objective: x1, x2, x3) and duplicate accumulation in cap1 (2+1=3).
    assert_eq!(p.col_names, vec!["x1", "x2", "x3"]);
    assert_eq!(p.col_costs, vec![3.0, 2.5, -1.0]);
    assert_eq!(p.col_lower, vec![-5.0, f64::NEG_INFINITY, 0.0]);
    assert_eq!(p.col_upper, vec![10.0, f64::INFINITY, 1.0]);
    assert_eq!(
        p.var_types,
        vec![VarType::Integer, VarType::Continuous, VarType::Binary]
    );
    // Column x1 has cap1: 3.0, bal: 1.0
    assert_eq!(&p.row_indices[p.col_starts[0]..p.col_starts[1]], &[0, 2]);
    assert_eq!(&p.values[p.col_starts[0]..p.col_starts[1]], &[3.0, 1.0]);
}
