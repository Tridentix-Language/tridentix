//! Blockchain primitives: exact bigint/fixed-point math, hashes, Merkle
//! proofs, and ed25519 signatures. All deterministic — no unseeded
//! randomness, no float rounding in money paths.

use crate::interpreter::{RuntimeError, Value};
use crate::tridentix_rt_object;
use std::sync::Arc;

pub type RResult<T> = Result<T, RuntimeError>;

fn type_err(msg: impl Into<String>) -> RuntimeError {
    RuntimeError::TypeError(msg.into())
}

// ---------------------------------------------------------------------------
// Byte / hex plumbing
// ---------------------------------------------------------------------------

/// Bytes of a value: Str -> UTF-8, List<Int> -> raw bytes (each 0..=255).
pub fn value_bytes(v: &Value) -> RResult<Vec<u8>> {
    match v {
        Value::Str(s) => Ok(s.as_bytes().to_vec()),
        Value::List(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                match item {
                    Value::Int(n) if (0..=255).contains(n) => out.push(*n as u8),
                    other => {
                        return Err(type_err(format!(
                            "byte list expects ints in 0..=255, got {}",
                            other
                        )))
                    }
                }
            }
            Ok(out)
        }
        other => Err(type_err(format!(
            "expected string or byte list, got {}",
            other
        ))),
    }
}

pub fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0xf) as usize] as char);
    }
    s
}

pub fn hex_decode(s: &str) -> RResult<Vec<u8>> {
    let b = s.as_bytes();
    if b.len() % 2 != 0 {
        return Err(type_err("hex string has odd length"));
    }
    let nib = |c: u8| -> RResult<u8> {
        match c {
            b'0'..=b'9' => Ok(c - b'0'),
            b'a'..=b'f' => Ok(c - b'a' + 10),
            b'A'..=b'F' => Ok(c - b'A' + 10),
            _ => Err(type_err(format!("invalid hex character '{}'", c as char))),
        }
    };
    let mut out = Vec::with_capacity(b.len() / 2);
    for pair in b.chunks_exact(2) {
        out.push((nib(pair[0])? << 4) | nib(pair[1])?);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Hashes
// ---------------------------------------------------------------------------

use sha2::Digest;

fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut h = sha2::Sha256::new();
    h.update(data);
    h.finalize().into()
}

/// Keccak-256 sponge built on the raw Keccak-f[1600] permutation exposed by
/// the `keccak` crate (rate 136 bytes, pad10*1 with domain 0x01 — the
/// pre-NIST variant used by Ethereum, distinct from SHA3-256).
fn keccak256_bytes(data: &[u8]) -> [u8; 32] {
    const RATE: usize = 136; // (1600 - 2*256) / 8
    let mut out = [0u8; 32];
    keccak::Keccak::new().with_f1600(|perm| {
        let mut st = [0u64; 25];
        let mut i = 0;
        while i + RATE <= data.len() {
            xor_rate(&mut st, &data[i..i + RATE]);
            perm(&mut st);
            i += RATE;
        }
        let rem = &data[i..];
        let mut block = [0u8; RATE];
        block[..rem.len()].copy_from_slice(rem);
        block[rem.len()] ^= 0x01;
        block[RATE - 1] |= 0x80;
        xor_rate(&mut st, &block);
        perm(&mut st);
        for (j, lane) in st.iter().take(4).enumerate() {
            out[j * 8..j * 8 + 8].copy_from_slice(&lane.to_le_bytes());
        }
    });
    out
}

fn xor_rate(st: &mut [u64; 25], block: &[u8]) {
    for (lane, chunk) in st.iter_mut().zip(block.chunks_exact(8)) {
        *lane ^= u64::from_le_bytes(chunk.try_into().unwrap());
    }
}

fn blake3_bytes(data: &[u8]) -> [u8; 32] {
    *blake3::hash(data).as_bytes()
}

/// sha256 / keccak256 / blake3 over a string or byte list -> hex string.
pub fn hash_builtin(name: &str, v: &Value) -> RResult<Value> {
    let bytes = value_bytes(v)?;
    let digest = match name {
        "sha256" => sha256_bytes(&bytes),
        "keccak256" => keccak256_bytes(&bytes),
        "blake3" => blake3_bytes(&bytes),
        _ => unreachable!("hash_builtin called with {}", name),
    };
    Ok(Value::Str(hex_encode(&digest)))
}

// ---------------------------------------------------------------------------
// Canonical encoding + stable hash (for state roots / commitments)
// ---------------------------------------------------------------------------

/// Deterministic byte encoding of any value. Map/struct keys are sorted so
/// the encoding does not depend on insertion order.
///
/// Floats are rejected outright: IEEE-754 rounding and NaN make them
/// unsuitable for state roots and proofs. `Value::Tensor` is f64-backed, so
/// it is rejected too — convert with `tensor.to_ints(t)` first if the data
/// is integral. Use `fixed()`/`bigint()` for exact decimals. Fails on values
/// with no stable meaning (closures, rand state, actor handles, futures,
/// weak refs).
pub fn canonical_bytes(v: &Value) -> RResult<Vec<u8>> {
    let mut out = Vec::new();
    canon(v, &mut out)?;
    Ok(out)
}

fn canon(v: &Value, out: &mut Vec<u8>) -> RResult<()> {
    match v {
        Value::Int(n) => {
            out.push(b'i');
            out.extend_from_slice(&n.to_be_bytes());
        }
        Value::Float(_) => {
            return Err(type_err(
                "canonical encoding does not support float (rounding/NaN ambiguity); use fixed() or bigint()",
            ))
        }
        Value::Str(s) => {
            out.push(b's');
            out.extend_from_slice(&(s.len() as u64).to_be_bytes());
            out.extend_from_slice(s.as_bytes());
        }
        Value::Bool(b) => {
            out.push(if *b { b't' } else { b'f' });
        }
        Value::List(items) => {
            out.push(b'l');
            out.extend_from_slice(&(items.len() as u64).to_be_bytes());
            for item in items {
                canon(item, out)?;
            }
        }
        Value::Tensor { .. } => {
            return Err(type_err(
                "canonical encoding does not support float-backed tensors; convert with tensor.to_ints() first",
            ))
        }
        Value::Enum(t, var, args) => {
            out.push(b'e');
            canon(&Value::Str(t.clone()), out)?;
            canon(&Value::Str(var.clone()), out)?;
            canon(&Value::List(args.clone()), out)?;
        }
        Value::BigInt(n) => {
            out.push(b'g');
            // to_bytes_be -> (sign, big-endian magnitude bytes)
            let (_, digits) = n.to_bytes_be();
            out.extend_from_slice(&(digits.len() as u64).to_be_bytes());
            out.extend_from_slice(&digits);
        }
        Value::Fixed(m) => {
            out.push(b'x');
            out.extend_from_slice(&m.to_be_bytes());
        }
        Value::Unit => out.push(b'u'),
        Value::Struct(name, cell) => {
            out.push(b'r');
            out.extend_from_slice(&(name.len() as u64).to_be_bytes());
            out.extend_from_slice(name.as_bytes());
            canon_fields(&tridentix_rt_object::lock_fields(cell), out)?;
        }
        Value::Map(cell) => {
            out.push(b'm');
            canon_fields(&tridentix_rt_object::lock_fields(cell), out)?;
        }
        other => {
            return Err(type_err(format!(
                "stable_hash(): value of type {} has no canonical encoding",
                other
            )))
        }
    }
    Ok(())
}

fn canon_fields(
    fields: &tridentix_rt_object::FieldMap,
    out: &mut Vec<u8>,
) -> RResult<()> {
    let mut keys: Vec<&String> = fields.keys().collect();
    keys.sort();
    out.extend_from_slice(&(keys.len() as u64).to_be_bytes());
    for k in keys {
        canon(&Value::Str(k.clone()), out)?;
        canon(&fields[k], out)?;
    }
    Ok(())
}

/// sha256 hex of the canonical encoding — a deterministic commitment to any
/// value (state root, payload hash, etc.).
pub fn stable_hash(v: &Value) -> RResult<Value> {
    let bytes = canonical_bytes(v)?;
    Ok(Value::Str(hex_encode(&sha256_bytes(&bytes))))
}

// ---------------------------------------------------------------------------
// BigInt
// ---------------------------------------------------------------------------

fn as_bigint(v: &Value) -> RResult<Arc<num_bigint::BigInt>> {
    match v {
        Value::BigInt(n) => Ok(n.clone()),
        Value::Int(i) => Ok(Arc::new(num_bigint::BigInt::from(*i))),
        other => Err(type_err(format!("expected bigint, got {}", other))),
    }
}

/// `bigint(x)`: from int, decimal/hex string, or another bigint.
pub fn bigint_parse(v: &Value) -> RResult<Value> {
    match v {
        Value::BigInt(_) => Ok(v.clone()),
        Value::Int(i) => Ok(Value::BigInt(Arc::new(num_bigint::BigInt::from(*i)))),
        Value::Str(s) => {
            let s = s.trim();
            let (digits, radix) = if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
                (hex, 16)
            } else {
                (s, 10)
            };
            num_bigint::BigInt::parse_bytes(digits.as_bytes(), radix)
                .map(|n| Value::BigInt(Arc::new(n)))
                .ok_or_else(|| type_err(format!("bigint(): cannot parse '{}'", s)))
        }
        other => Err(type_err(format!("bigint(): expected int or string, got {}", other))),
    }
}

pub fn bigint_binop(name: &str, a: &Value, b: &Value) -> RResult<Value> {
    let (x, y) = (as_bigint(a)?, as_bigint(b)?);
    let n = match name {
        "bigint_add" => x.as_ref() + y.as_ref(),
        "bigint_sub" => x.as_ref() - y.as_ref(),
        "bigint_mul" => x.as_ref() * y.as_ref(),
        "bigint_div" => {
            if y.sign() == num_bigint::Sign::NoSign {
                return Err(type_err("bigint_div(): division by zero"));
            }
            // num-bigint `/` truncates toward zero, matching int division.
            x.as_ref() / y.as_ref()
        }
        "bigint_mod" => {
            if y.sign() == num_bigint::Sign::NoSign {
                return Err(type_err("bigint_mod(): division by zero"));
            }
            x.as_ref() % y.as_ref()
        }
        _ => unreachable!("bigint_binop called with {}", name),
    };
    Ok(Value::BigInt(Arc::new(n)))
}

pub fn bigint_unop(name: &str, a: &Value) -> RResult<Value> {
    let x = as_bigint(a)?;
    let n = match name {
        "bigint_neg" => -x.as_ref(),
        "bigint_abs" => {
            if x.sign() == num_bigint::Sign::Minus {
                -x.as_ref()
            } else {
                x.as_ref().clone()
            }
        }
        _ => unreachable!("bigint_unop called with {}", name),
    };
    Ok(Value::BigInt(Arc::new(n)))
}

/// `bigint_cmp(a, b)` -> -1 | 0 | 1.
pub fn bigint_cmp(a: &Value, b: &Value) -> RResult<Value> {
    let (x, y) = (as_bigint(a)?, as_bigint(b)?);
    Ok(Value::Int(x.as_ref().cmp(y.as_ref()) as i64))
}

/// `bigint_pow(base, exp_int)` — exponent capped so a huge power can't
/// exhaust memory before the result is even produced.
pub fn bigint_pow(base: &Value, exp: &Value) -> RResult<Value> {
    let x = as_bigint(base)?;
    let e = match exp {
        Value::Int(n) if *n >= 0 => *n as u64,
        Value::Int(n) => return Err(type_err(format!("bigint_pow(): negative exponent {}", n))),
        other => return Err(type_err(format!("bigint_pow(): exponent must be int, got {}", other))),
    };
    const MAX_EXP: u64 = 1_000_000;
    if e > MAX_EXP {
        return Err(type_err(format!(
            "bigint_pow(): exponent {} exceeds limit {}",
            e, MAX_EXP
        )));
    }
    // Bound result bits before computing: bits(base) * exp.
    let base_bits = if x.sign() == num_bigint::Sign::NoSign { 1 } else { x.bits() };
    if base_bits.saturating_mul(e) > 64 * 1024 * 1024 {
        return Err(type_err("bigint_pow(): result would exceed 8 MiB"));
    }
    // Square-and-multiply; avoids relying on trait-provided pow signatures.
    let mut acc = num_bigint::BigInt::from(1u8);
    let mut base = x.as_ref().clone();
    let mut e = e;
    while e > 0 {
        if e & 1 == 1 {
            acc *= &base;
        }
        base = &base * &base;
        e >>= 1;
    }
    Ok(Value::BigInt(Arc::new(acc)))
}

/// `bigint_to_str` / `bigint_to_hex`.
pub fn bigint_to_str(v: &Value, radix: u32) -> RResult<Value> {
    let x = as_bigint(v)?;
    if radix == 10 {
        Ok(Value::Str(x.to_string()))
    } else {
        // to_str_radix already includes the '-' sign.
        Ok(Value::Str(x.to_str_radix(radix)))
    }
}

/// `bigint_to_int` — checked narrowing to i64.
pub fn bigint_to_int(v: &Value) -> RResult<Value> {
    let x = as_bigint(v)?;
    x.to_string()
        .parse::<i64>()
        .map(Value::Int)
        .map_err(|_| type_err(format!("bigint_to_int(): {} does not fit in int", x)))
}

/// `bigint_gcd(a, b)` — always non-negative. Euclidean loop on BigInt.
pub fn bigint_gcd(a: &Value, b: &Value) -> RResult<Value> {
    let (x, y) = (as_bigint(a)?, as_bigint(b)?);
    let mut u = if x.sign() == num_bigint::Sign::Minus { -x.as_ref() } else { x.as_ref().clone() };
    let mut v = if y.sign() == num_bigint::Sign::Minus { -y.as_ref() } else { y.as_ref().clone() };
    while v.sign() != num_bigint::Sign::NoSign {
        let r = u % &v;
        u = v;
        v = r;
    }
    Ok(Value::BigInt(Arc::new(u)))
}

// ---------------------------------------------------------------------------
// Fixed-point (scale = 1e8, stored as i64 mantissa)
// ---------------------------------------------------------------------------

pub const FIXED_SCALE: i64 = 100_000_000;
const FIXED_SCALE_I128: i128 = FIXED_SCALE as i128;

fn as_fixed(v: &Value) -> RResult<i64> {
    match v {
        Value::Fixed(m) => Ok(*m),
        other => Err(type_err(format!("expected fixed-point number, got {}", other))),
    }
}

fn checked_fixed(n: i128, what: &str) -> RResult<i64> {
    i64::try_from(n).map_err(|_| type_err(format!("fixed-point overflow in {}", what)))
}

/// `fixed(x)`: from int, bigint, or exact decimal string "12.34".
/// Floats are rejected — binary floating point cannot represent decimals
/// exactly, so money values must come from strings or integers. Use
/// `fixed_from_float` only for display/interchange, never for settlement.
pub fn fixed_parse(v: &Value) -> RResult<Value> {
    match v {
        Value::Fixed(_) => Ok(v.clone()),
        Value::Int(n) => checked_fixed((*n as i128) * FIXED_SCALE_I128, "fixed(int)").map(Value::Fixed),
        Value::BigInt(n) => {
            let scaled = n
                .checked_mul(&num_bigint::BigInt::from(FIXED_SCALE))
                .ok_or_else(|| type_err("fixed(): bigint overflow"))?;
            let m: i64 = scaled
                .to_string()
                .parse()
                .map_err(|_| type_err("fixed(): bigint does not fit fixed-point range"))?;
            Ok(Value::Fixed(m))
        }
        Value::Float(_) => Err(type_err(
            "fixed(): float input is not exact — use a decimal string, int, or bigint (fixed_from_float for display only)",
        )),
        Value::Str(s) => fixed_from_str(s),
        other => Err(type_err(format!("fixed(): expected int, bigint or string, got {}", other))),
    }
}

/// `fixed_from_float(x)` — explicit opt-in for approximate float input.
/// Rounds half away from zero to 8 decimals. For display/interchange only;
/// never use for payments or settlement.
pub fn fixed_from_float(v: &Value) -> RResult<Value> {
    match v {
        Value::Float(f) => {
            if !f.is_finite() {
                return Err(type_err("fixed_from_float(): non-finite float"));
            }
            checked_fixed((f * FIXED_SCALE as f64).round() as i128, "fixed_from_float")
                .map(Value::Fixed)
        }
        other => Err(type_err(format!(
            "fixed_from_float(): expected float, got {}",
            other
        ))),
    }
}

fn fixed_from_str(s: &str) -> RResult<Value> {
    let s = s.trim();
    let (neg, body) = match s.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, s.strip_prefix('+').unwrap_or(s)),
    };
    let (int_part, frac_part) = match body.split_once('.') {
        Some((i, f)) => (i, f),
        None => (body, ""),
    };
    if int_part.is_empty() || !int_part.bytes().all(|c| c.is_ascii_digit())
        || !frac_part.bytes().all(|c| c.is_ascii_digit())
        || frac_part.len() > 8
    {
        return Err(type_err(format!("fixed(): cannot parse '{}'", s)));
    }
    let int_v: i128 = if int_part.is_empty() { 0 } else { int_part.parse().map_err(|_| type_err(format!("fixed(): cannot parse '{}'", s)))? };
    let frac_v: i128 = if frac_part.is_empty() {
        0
    } else {
        // Right-pad fraction to 8 digits.
        let padded = format!("{:0<8}", frac_part);
        padded.parse().map_err(|_| type_err(format!("fixed(): cannot parse '{}'", s)))?
    };
    let mantissa = int_v * FIXED_SCALE_I128 + frac_v;
    let mantissa = if neg { -mantissa } else { mantissa };
    checked_fixed(mantissa, "fixed(str)").map(Value::Fixed)
}

/// Fixed-point binary ops. `fixed_mul`/`fixed_div` compute in i128 and
/// **truncate toward zero** (no rounding) — document this when displaying
/// results. All intermediates are bounds-checked before narrowing to i64.
pub fn fixed_binop(name: &str, a: &Value, b: &Value) -> RResult<Value> {
    let (x, y) = (as_fixed(a)?, as_fixed(b)?);
    let m = match name {
        "fixed_add" => x as i128 + y as i128,
        "fixed_sub" => x as i128 - y as i128,
        "fixed_mul" => {
            let p = (x as i128)
                .checked_mul(y as i128)
                .ok_or_else(|| type_err("fixed_mul(): intermediate overflow"))?;
            p / FIXED_SCALE_I128
        }
        "fixed_div" => {
            if y == 0 {
                return Err(type_err("fixed_div(): division by zero"));
            }
            let scaled = (x as i128)
                .checked_mul(FIXED_SCALE_I128)
                .ok_or_else(|| type_err("fixed_div(): intermediate overflow"))?;
            scaled / y as i128
        }
        _ => unreachable!("fixed_binop called with {}", name),
    };
    checked_fixed(m, name).map(Value::Fixed)
}

/// `fixed_cmp(a, b)` -> -1 | 0 | 1.
pub fn fixed_cmp(a: &Value, b: &Value) -> RResult<Value> {
    Ok(Value::Int(as_fixed(a)?.cmp(&as_fixed(b)?) as i64))
}

/// Decimal string for a fixed-point mantissa: up to 8 fractional digits,
/// trailing zeros trimmed ("12.5", "-0.00000001", "0").
pub fn fixed_mantissa_str(m: i64) -> String {
    let neg = m < 0;
    let abs = (m as i128).abs();
    let int_part = abs / FIXED_SCALE_I128;
    let mut frac = format!("{:08}", abs % FIXED_SCALE_I128);
    while frac.ends_with('0') {
        frac.pop();
    }
    let body = if frac.is_empty() {
        int_part.to_string()
    } else {
        format!("{}.{}", int_part, frac)
    };
    if neg {
        format!("-{}", body)
    } else {
        body
    }
}

/// `fixed_to_str`.
pub fn fixed_to_str(v: &Value) -> RResult<Value> {
    Ok(Value::Str(fixed_mantissa_str(as_fixed(v)?)))
}

/// `fixed_to_float` — display/interop only; never use for money math.
pub fn fixed_to_float(v: &Value) -> RResult<Value> {
    Ok(Value::Float(as_fixed(v)? as f64 / FIXED_SCALE as f64))
}

/// `fixed_to_int` — truncation toward zero.
pub fn fixed_to_int(v: &Value) -> RResult<Value> {
    let m = as_fixed(v)?;
    Ok(Value::Int(m / FIXED_SCALE))
}

// ---------------------------------------------------------------------------
// Merkle trees
//
// Domain separation: leaves are sha256(0x00 || canonical_bytes(item)),
// internal nodes are sha256(0x01 || left || right). This prevents a leaf
// preimage from ever colliding with an internal node hash.
//
// Level reduction: pairs are hashed left-to-right; an odd tail element is
// duplicated and hashed with itself (Bitcoin-style). `merkle_root`,
// `merkle_proof`, and `merkle_verify` all share these helpers, so they are
// consistent by construction.
//
// Empty list: `merkle_root([])` returns sha256 of the empty byte string
// (e3b0c442...). Proofs/verification are meaningless for empty trees since
// there is no leaf to prove.
// ---------------------------------------------------------------------------

const MERKLE_LEAF_TAG: u8 = 0x00;
const MERKLE_NODE_TAG: u8 = 0x01;

fn merkle_leaf(item: &Value) -> RResult<[u8; 32]> {
    let bytes = canonical_bytes(item)?;
    let mut buf = Vec::with_capacity(1 + bytes.len());
    buf.push(MERKLE_LEAF_TAG);
    buf.extend_from_slice(&bytes);
    Ok(sha256_bytes(&buf))
}

fn merkle_node(left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
    let mut buf = [0u8; 65];
    buf[0] = MERKLE_NODE_TAG;
    buf[1..33].copy_from_slice(left);
    buf[33..].copy_from_slice(right);
    sha256_bytes(&buf)
}

/// `merkle_root(list)` -> hex root. Empty list -> sha256 of empty input.
pub fn merkle_root(items: &[Value]) -> RResult<Value> {
    if items.is_empty() {
        return Ok(Value::Str(hex_encode(&sha256_bytes(&[]))));
    }
    let mut level: Vec<[u8; 32]> = items.iter().map(merkle_leaf).collect::<RResult<_>>()?;
    while level.len() > 1 {
        let mut next = Vec::with_capacity((level.len() + 1) / 2);
        for pair in level.chunks_exact(2) {
            next.push(merkle_node(&pair[0], &pair[1]));
        }
        if level.len() % 2 == 1 {
            let last = *level.last().unwrap();
            next.push(merkle_node(&last, &last));
        }
        level = next;
    }
    Ok(Value::Str(hex_encode(&level[0])))
}

/// `merkle_proof(list, index)` -> list of hex sibling hashes, leaf-first.
pub fn merkle_proof(items: &[Value], index: usize) -> RResult<Value> {
    if index >= items.len() {
        return Err(type_err(format!(
            "merkle_proof(): index {} out of bounds (length {})",
            index,
            items.len()
        )));
    }
    let mut level: Vec<[u8; 32]> = items.iter().map(merkle_leaf).collect::<RResult<_>>()?;
    let mut proof = Vec::new();
    let mut idx = index;
    while level.len() > 1 {
        let sibling = if idx % 2 == 0 {
            if idx + 1 < level.len() {
                level[idx + 1]
            } else {
                level[idx] // odd tail duplicates itself
            }
        } else {
            level[idx - 1]
        };
        proof.push(Value::Str(hex_encode(&sibling)));
        let mut next = Vec::with_capacity((level.len() + 1) / 2);
        for pair in level.chunks_exact(2) {
            next.push(merkle_node(&pair[0], &pair[1]));
        }
        if level.len() % 2 == 1 {
            let last = *level.last().unwrap();
            next.push(merkle_node(&last, &last));
        }
        idx /= 2;
        level = next;
    }
    Ok(Value::List(proof))
}

/// `merkle_verify(leaf, index, proof, expected_root_hex)` -> bool.
/// `leaf` is the raw list item; it is hashed exactly like `merkle_root` does.
/// `proof` is the sibling list from `merkle_proof`, leaf level first.
pub fn merkle_verify(leaf: &Value, index: usize, proof: &[Value], root_hex: &str) -> RResult<Value> {
    let expected = hex_decode(root_hex)?;
    if expected.len() != 32 {
        return Err(type_err("merkle_verify(): root must be 32-byte hex"));
    }
    let mut node = merkle_leaf(leaf)?;
    let mut idx = index;
    for p in proof {
        let sib_bytes = match p {
            Value::Str(s) => hex_decode(s)?,
            other => {
                return Err(type_err(format!(
                    "merkle_verify(): proof entries must be hex strings, got {}",
                    other
                )))
            }
        };
        if sib_bytes.len() != 32 {
            return Err(type_err("merkle_verify(): proof hash must be 32 bytes"));
        }
        let mut sib = [0u8; 32];
        sib.copy_from_slice(&sib_bytes);
        // Index bit selects side: even -> node is left child.
        node = if idx % 2 == 0 {
            merkle_node(&node, &sib)
        } else {
            merkle_node(&sib, &node)
        };
        idx /= 2;
    }
    Ok(Value::Bool(node[..] == expected[..]))
}

// ---------------------------------------------------------------------------
// ed25519 signatures
// ---------------------------------------------------------------------------

fn ed_pubkey_from_hex(hex: &str) -> RResult<ed25519_dalek::VerifyingKey> {
    let bytes = hex_decode(hex)?;
    if bytes.len() != 32 {
        return Err(type_err("ed25519: public key must be 32-byte hex"));
    }
    let mut arr = [0u8; 32];
    arr.copy_from_slice(&bytes);
    ed25519_dalek::VerifyingKey::from_bytes(&arr)
        .map_err(|_| type_err("ed25519: invalid public key"))
}

fn ed_seed_from_hex(hex: &str) -> RResult<[u8; 32]> {
    let bytes = hex_decode(hex)?;
    if bytes.len() != 32 {
        return Err(type_err("ed25519: secret seed must be 32-byte hex"));
    }
    let mut arr = [0u8; 32];
    arr.copy_from_slice(&bytes);
    Ok(arr)
}

/// `ed25519_keypair(seed_hex)` -> [secret_hex, public_hex]. Deterministic:
/// same seed always yields the same keypair.
pub fn ed25519_keypair(seed_hex: &str) -> RResult<Value> {
    let seed = ed_seed_from_hex(seed_hex)?;
    let signing = ed25519_dalek::SigningKey::from_bytes(&seed);
    let verifying = signing.verifying_key();
    Ok(Value::List(vec![
        Value::Str(hex_encode(&seed)),
        Value::Str(hex_encode(verifying.as_bytes())),
    ]))
}

/// `ed25519_sign(secret_hex, message)` -> signature hex (128 chars).
pub fn ed25519_sign(secret_hex: &str, msg: &Value) -> RResult<Value> {
    use ed25519_dalek::Signer;
    let seed = ed_seed_from_hex(secret_hex)?;
    let signing = ed25519_dalek::SigningKey::from_bytes(&seed);
    let bytes = value_bytes(msg)?;
    let sig = signing.sign(&bytes);
    Ok(Value::Str(hex_encode(&sig.to_bytes())))
}

/// `ed25519_verify(public_hex, message, signature_hex)` -> bool.
pub fn ed25519_verify(public_hex: &str, msg: &Value, sig_hex: &str) -> RResult<Value> {
    use ed25519_dalek::Verifier;
    let vk = ed_pubkey_from_hex(public_hex)?;
    let sig_bytes = hex_decode(sig_hex)?;
    let sig_arr: [u8; 64] = sig_bytes
        .try_into()
        .map_err(|_| type_err("ed25519: signature must be 64-byte hex"))?;
    let sig = ed25519_dalek::Signature::from_bytes(&sig_arr);
    let bytes = value_bytes(msg)?;
    Ok(Value::Bool(vk.verify(&bytes, &sig).is_ok()))
}

/// `ed25519_verify_batch(list)` — list of [public_hex, message, sig_hex].
/// Returns true iff every entry verifies.
///
/// This is a **sequential fail-fast loop** over `ed25519_verify`: it stops at
/// the first invalid entry and provides no multiscalar/batch cryptographic
/// speedup. Use it for convenience and early rejection, not for performance.
pub fn ed25519_verify_batch(items: &[Value]) -> RResult<Value> {
    for item in items {
        let triple = match item {
            Value::List(t) if t.len() == 3 => t,
            other => {
                return Err(type_err(format!(
                    "ed25519_verify_batch(): entries must be [pub, msg, sig] lists, got {}",
                    other
                )))
            }
        };
        let (p, m, s) = match (&triple[0], &triple[1], &triple[2]) {
            (Value::Str(p), _, Value::Str(s)) => (p.clone(), triple[1].clone(), s.clone()),
            _ => {
                return Err(type_err(
                    "ed25519_verify_batch(): pub and sig must be hex strings",
                ))
            }
        };
        let ok = match ed25519_verify(&p, &m, &s)? {
            Value::Bool(b) => b,
            _ => unreachable!(),
        };
        if !ok {
            return Ok(Value::Bool(false));
        }
    }
    Ok(Value::Bool(true))
}

// ---------------------------------------------------------------------------
// Payment batches, event indexing, and state consistency
// ---------------------------------------------------------------------------

/// Read a named field from a struct or map value (returns an owned clone —
/// the field map is behind a mutex).
fn field_of(v: &Value, name: &str, what: &str) -> RResult<Value> {
    let fields = match v {
        Value::Struct(_, cell) | Value::Map(cell) => tridentix_rt_object::lock_fields(cell),
        other => {
            return Err(type_err(format!(
                "{}: expected struct or map, got {}",
                what, other
            )))
        }
    };
    fields
        .get(name)
        .cloned()
        .ok_or_else(|| type_err(format!("{}: missing field '{}'", what, name)))
}

fn money_amount(v: &Value, who: &str) -> RResult<Money> {
    match v {
        Value::Fixed(m) => Ok(Money::Fixed(*m)),
        Value::BigInt(n) => Ok(Money::BigInt(n.as_ref().clone())),
        other => Err(type_err(format!(
            "payments_apply(): {} amount must be fixed or bigint, got {}",
            who, other
        ))),
    }
}

#[derive(Clone)]
enum Money {
    Fixed(i64),
    BigInt(num_bigint::BigInt),
}

impl Money {
    fn is_positive(&self) -> bool {
        match self {
            Money::Fixed(m) => *m > 0,
            Money::BigInt(n) => n.sign() == num_bigint::Sign::Plus,
        }
    }
    fn sub(&self, other: &Money) -> Option<Money> {
        match (self, other) {
            (Money::Fixed(a), Money::Fixed(b)) => a.checked_sub(*b).map(Money::Fixed),
            (Money::BigInt(a), Money::BigInt(b)) => Some(Money::BigInt(a - b)),
            _ => None,
        }
    }
    fn add(&self, other: &Money) -> Option<Money> {
        match (self, other) {
            (Money::Fixed(a), Money::Fixed(b)) => a.checked_add(*b).map(Money::Fixed),
            (Money::BigInt(a), Money::BigInt(b)) => Some(Money::BigInt(a + b)),
            _ => None,
        }
    }
    fn to_value(&self) -> Value {
        match self {
            Money::Fixed(m) => Value::Fixed(*m),
            Money::BigInt(n) => Value::BigInt(Arc::new(n.clone())),
        }
    }
}

/// `payments_apply(transfers, balances)` — atomic batch payment validation
/// and application.
///
/// `transfers` is a list of {from, to, amount} structs/maps; `amount` must be
/// fixed-point or bigint. `balances` is a map of account name -> fixed/bigint.
/// All amounts and balances in one batch must use the same representation
/// (all fixed or all bigint).
///
/// Validation is all-or-nothing: the first violation (bad field, non-positive
/// amount, mixed representation, insufficient funds) returns an error and no
/// state is produced — rollback is simply not using the result. Transfers are
/// applied in order, so later transfers see earlier debits/credits.
///
/// Returns a NEW balances map; the input map is never mutated.
pub fn payments_apply(transfers: &[Value], balances: &Value) -> RResult<Value> {
    let src_fields = match balances {
        Value::Map(cell) | Value::Struct(_, cell) => tridentix_rt_object::lock_fields(cell),
        other => {
            return Err(type_err(format!(
                "payments_apply(): balances must be a map or struct, got {}",
                other
            )))
        }
    };
    // Copy balances into owned Money values; detect the batch representation.
    let mut state: indexmap::IndexMap<String, Money> = indexmap::IndexMap::new();
    let mut repr: Option<bool> = None; // true = fixed, false = bigint
    for (k, v) in src_fields.iter() {
        let m = money_amount(v, &format!("balance of '{}'", k))?;
        let is_fixed = matches!(m, Money::Fixed(_));
        match repr {
            Some(r) if r != is_fixed => {
                return Err(type_err(
                    "payments_apply(): balances mix fixed and bigint — pick one representation",
                ))
            }
            None => repr = Some(is_fixed),
            _ => {}
        }
        state.insert(k.clone(), m);
    }

    for (i, t) in transfers.iter().enumerate() {
        let ctx = format!("payments_apply(): transfer #{}", i);
        let from_v = field_of(t, "from", &ctx)?;
        let to_v = field_of(t, "to", &ctx)?;
        let amount_v = field_of(t, "amount", &ctx)?;
        let (from, to) = match (&from_v, &to_v) {
            (Value::Str(f), Value::Str(t)) => (f.clone(), t.clone()),
            _ => {
                return Err(type_err(format!(
                    "{}: 'from' and 'to' must be account name strings",
                    ctx
                )))
            }
        };
        let amount = money_amount(&amount_v, &ctx)?;
        if !amount.is_positive() {
            return Err(type_err(format!(
                "{}: amount must be positive",
                ctx
            )));
        }
        let amount_is_fixed = matches!(amount, Money::Fixed(_));
        if let Some(r) = repr {
            if r != amount_is_fixed {
                return Err(type_err(format!(
                    "{}: amount representation does not match balances",
                    ctx
                )));
            }
        } else {
            repr = Some(amount_is_fixed);
        }

        // Debit first (validates funds), then credit.
        let bal = state.get(&from).cloned().ok_or_else(|| {
            type_err(format!("{}: unknown sender account '{}'", ctx, from))
        })?;
        let new_bal = bal.sub(&amount).ok_or_else(|| {
            type_err(format!("{}: cannot subtract amount", ctx))
        })?;
        // Invariant: balance after debit must not go negative (exact zero ok).
        match (&bal, &new_bal) {
            (Money::Fixed(b), Money::Fixed(n)) if *n < 0 => {
                return Err(type_err(format!(
                    "{}: insufficient funds in '{}'",
                    ctx, from
                )))
            }
            (Money::BigInt(b), Money::BigInt(n)) if n.sign() == num_bigint::Sign::Minus => {
                return Err(type_err(format!(
                    "{}: insufficient funds in '{}'",
                    ctx, from
                )))
            }
            _ => {}
        }
        state.insert(from, new_bal);

        let to_bal = state.get(&to).cloned();
        let new_to = match to_bal {
            Some(tb) => tb.add(&amount).ok_or_else(|| {
                type_err(format!("{}: credit overflow in '{}'", ctx, to))
            })?,
            None => {
                return Err(type_err(format!(
                    "{}: unknown recipient account '{}'",
                    ctx, to
                )))
            }
        };
        state.insert(to, new_to);
    }

    let mut out = indexmap::IndexMap::new();
    for (k, m) in state {
        out.insert(k, m.to_value());
    }
    Ok(Value::Map(Arc::new(std::sync::Mutex::new(out))))
}

/// `logs_index(events, key)` — group a list of event structs/maps by a field,
/// preserving order. Returns a map of key-string -> list of events. Missing
/// fields are an error so indexing never silently drops events.
pub fn logs_index(events: &[Value], key: &str) -> RResult<Value> {
    let mut groups: indexmap::IndexMap<String, Vec<Value>> = indexmap::IndexMap::new();
    for (i, ev) in events.iter().enumerate() {
        let kv = field_of(ev, key, &format!("logs_index(): event #{}", i))?;
        let k = match kv {
            Value::Str(s) => s.clone(),
            Value::Int(n) => n.to_string(),
            other => {
                return Err(type_err(format!(
                    "logs_index(): field '{}' must be string or int, got {}",
                    key, other
                )))
            }
        };
        groups.entry(k).or_default().push(ev.clone());
    }
    let mut out = indexmap::IndexMap::new();
    for (k, v) in groups {
        out.insert(k, Value::List(v));
    }
    Ok(Value::Map(Arc::new(std::sync::Mutex::new(out))))
}

/// `state_equal(a, b)` — strict deterministic equality for state
/// consistency checks. Both sides must have a canonical encoding (no
/// floats, float tensors, closures, or actor handles); otherwise an error
/// is returned rather than silently falling back to display comparison.
pub fn state_equal(a: &Value, b: &Value) -> RResult<Value> {
    let (x, y) = (canonical_bytes(a)?, canonical_bytes(b)?);
    Ok(Value::Bool(x == y))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn map_val(pairs: &[(&str, Value)]) -> Value {
        let mut m = indexmap::IndexMap::new();
        for (k, v) in pairs {
            m.insert(k.to_string(), v.clone());
        }
        Value::Map(Arc::new(std::sync::Mutex::new(m)))
    }

    fn bool_of(v: Value) -> bool {
        match v {
            Value::Bool(b) => b,
            other => panic!("expected bool, got {}", other),
        }
    }

    fn str_of(v: Value) -> String {
        match v {
            Value::Str(s) => s,
            other => panic!("expected string, got {}", other),
        }
    }

    fn fixed_str(v: Value) -> String {
        match v {
            Value::Fixed(_) => fixed_mantissa_str(as_fixed(&v).unwrap()),
            other => panic!("expected fixed, got {}", other),
        }
    }

    fn bigint_str(v: Value) -> String {
        match v {
            Value::BigInt(n) => n.to_string(),
            other => panic!("expected bigint, got {}", other),
        }
    }

    /// Value equality for tests: canonical bytes when possible, else Debug.
    fn veq(a: &Value, b: &Value) -> bool {
        match (canonical_bytes(a), canonical_bytes(b)) {
            (Ok(x), Ok(y)) => x == y,
            _ => format!("{:?}", a) == format!("{:?}", b),
        }
    }

    // ---- hashes ----

    #[test]
    fn test_hash_vectors() {
        assert_eq!(
            str_of(hash_builtin("sha256", &Value::Str("hello".into())).unwrap()),
            "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"
        );
        assert_eq!(
            str_of(hash_builtin("sha256", &Value::Str("".into())).unwrap()),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        // Keccak-256 (pre-NIST / Ethereum variant): known empty-input vector.
        assert_eq!(
            str_of(hash_builtin("keccak256", &Value::Str("".into())).unwrap()),
            "c5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470"
        );
        assert_eq!(
            str_of(hash_builtin("blake3", &Value::Str("".into())).unwrap()),
            "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
        );
        // Byte list input hashes identically to the equivalent string.
        let bytes = Value::List(vec![
            Value::Int(104), Value::Int(101), Value::Int(108),
            Value::Int(108), Value::Int(111),
        ]);
        assert!(veq(
            &hash_builtin("sha256", &bytes).unwrap(),
            &hash_builtin("sha256", &Value::Str("hello".into())).unwrap()
        ));
        // Invalid byte list rejected.
        assert!(hash_builtin("sha256", &Value::List(vec![Value::Int(300)])).is_err());
    }

    // ---- canonical encoding / stable_hash ----

    #[test]
    fn test_stable_hash_deterministic_and_order_independent() {
        let a = map_val(&[("x", Value::Int(1)), ("y", Value::Int(2))]);
        let b = map_val(&[("y", Value::Int(2)), ("x", Value::Int(1))]);
        assert_eq!(str_of(stable_hash(&a).unwrap()), str_of(stable_hash(&b).unwrap()));
        let c = map_val(&[("x", Value::Int(1)), ("y", Value::Int(3))]);
        assert_ne!(str_of(stable_hash(&a).unwrap()), str_of(stable_hash(&c).unwrap()));
        // Nested structures hash fine.
        assert!(stable_hash(&Value::List(vec![
            Value::Int(1),
            Value::Str("s".into()),
            Value::Bool(true),
            Value::BigInt(Arc::new(num_bigint::BigInt::from(42))),
            Value::Fixed(123),
        ]))
        .is_ok());
    }

    #[test]
    fn test_canonical_rejects_float_and_tensor() {
        assert!(canonical_bytes(&Value::Float(1.5)).is_err());
        assert!(canonical_bytes(&Value::Float(f64::NAN)).is_err());
        assert!(canonical_bytes(&Value::Tensor {
            data: vec![1.0, 2.0],
            shape: vec![2],
        })
        .is_err());
        // Nested float inside a list is also rejected.
        assert!(canonical_bytes(&Value::List(vec![Value::Float(0.1)])).is_err());
        assert!(stable_hash(&Value::Float(1.0)).is_err());
        // Non-canonical runtime values rejected.
        assert!(canonical_bytes(&Value::ActorHandle(1)).is_err());
    }

    // ---- bigint ----

    #[test]
    fn test_bigint_ops() {
        let a = bigint_parse(&Value::Str("123456789012345678901234567890".into())).unwrap();
        let b = bigint_parse(&Value::Str("987654321098765432109876543210".into())).unwrap();
        let product = bigint_binop("bigint_mul", &a, &b).unwrap();
        // Cross-check against num-bigint directly.
        let expect = num_bigint::BigInt::parse_bytes(b"123456789012345678901234567890", 10).unwrap()
            * num_bigint::BigInt::parse_bytes(b"987654321098765432109876543210", 10).unwrap();
        assert_eq!(bigint_str(product), expect.to_string());
        // div/mod truncate toward zero like int division.
        let neg7 = bigint_parse(&Value::Int(-7)).unwrap();
        let two = bigint_parse(&Value::Int(2)).unwrap();
        assert_eq!(bigint_str(bigint_binop("bigint_div", &neg7, &two).unwrap()), "-3");
        assert_eq!(bigint_str(bigint_binop("bigint_mod", &neg7, &two).unwrap()), "-1");
        // Division by zero errors.
        let zero = bigint_parse(&Value::Int(0)).unwrap();
        assert!(bigint_binop("bigint_div", &a, &zero).is_err());
        assert!(bigint_binop("bigint_mod", &a, &zero).is_err());
        // pow: exact, capped.
        assert_eq!(
            bigint_str(bigint_pow(&bigint_parse(&Value::Int(2)).unwrap(), &Value::Int(100)).unwrap()),
            "1267650600228229401496703205376"
        );
        assert!(bigint_pow(&bigint_parse(&Value::Int(2)).unwrap(), &Value::Int(-1)).is_err());
        assert!(bigint_pow(&bigint_parse(&Value::Int(2)).unwrap(), &Value::Int(2_000_000)).is_err());
        // to_int narrowing is checked.
        assert!(bigint_to_int(&bigint_parse(&Value::Str("99999999999999999999".into())).unwrap()).is_err());
        assert!(veq(
            &bigint_to_int(&bigint_parse(&Value::Int(-5)).unwrap()).unwrap(),
            &Value::Int(-5)
        ));
        // gcd, cmp, hex.
        assert_eq!(
            bigint_str(bigint_gcd(
                &bigint_parse(&Value::Int(1071)).unwrap(),
                &bigint_parse(&Value::Int(462)).unwrap(),
            ).unwrap()),
            "21"
        );
        assert!(veq(
            &bigint_cmp(&bigint_parse(&Value::Int(1)).unwrap(), &bigint_parse(&Value::Int(2)).unwrap()).unwrap(),
            &Value::Int(-1)
        ));
        assert_eq!(str_of(bigint_to_str(&bigint_parse(&Value::Int(255)).unwrap(), 16).unwrap()), "ff");
        assert_eq!(bigint_str(bigint_parse(&Value::Str("0xff".into())).unwrap()), "255");
        assert!(bigint_parse(&Value::Str("not a number".into())).is_err());
        assert_eq!(bigint_str(bigint_unop("bigint_abs", &neg7).unwrap()), "7");
    }

    // ---- fixed-point ----

    #[test]
    fn test_fixed_parse_and_ops() {
        // String, int, bigint inputs; float rejected.
        assert_eq!(fixed_str(fixed_parse(&Value::Str("19.99".into())).unwrap()), "19.99");
        assert_eq!(fixed_str(fixed_parse(&Value::Int(3)).unwrap()), "3");
        assert_eq!(
            fixed_str(fixed_parse(&Value::BigInt(Arc::new(num_bigint::BigInt::from(2)))).unwrap()),
            "2"
        );
        assert!(fixed_parse(&Value::Float(1.5)).is_err());
        assert!(fixed_parse(&Value::Float(f64::NAN)).is_err());
        // Explicit float opt-in: rounds half away from zero.
        assert_eq!(fixed_str(fixed_from_float(&Value::Float(1.005)).unwrap()), "1.005");
        assert!(fixed_from_float(&Value::Int(1)).is_err());
        // String edge cases: >8 decimals rejected, signs, padding.
        assert!(fixed_parse(&Value::Str("1.123456789".into())).is_err());
        assert_eq!(fixed_str(fixed_parse(&Value::Str("-0.5".into())).unwrap()), "-0.5");
        assert_eq!(fixed_str(fixed_parse(&Value::Str("0.25".into())).unwrap()), "0.25");
        // Bare ".25" / "5." are rejected — digits required on both sides of '.'.
        assert!(fixed_parse(&Value::Str(".25".into())).is_err());
        // mul/div truncate toward zero.
        let f1 = fixed_parse(&Value::Int(1)).unwrap();
        let f3 = fixed_parse(&Value::Str("3".into())).unwrap();
        assert_eq!(fixed_str(fixed_binop("fixed_div", &f1, &f3).unwrap()), "0.33333333");
        let n1 = fixed_parse(&Value::Int(-1)).unwrap();
        assert_eq!(fixed_str(fixed_binop("fixed_div", &n1, &f3).unwrap()), "-0.33333333");
        // mul exactness: 19.99 * 3 = 59.97
        let total = fixed_binop("fixed_mul",
            &fixed_parse(&Value::Str("19.99".into())).unwrap(),
            &fixed_parse(&Value::Int(3)).unwrap()).unwrap();
        assert_eq!(fixed_str(total), "59.97");
        // mul truncation: smallest unit * 0.5 -> 0
        let tiny = fixed_binop("fixed_mul",
            &fixed_parse(&Value::Str("0.00000001".into())).unwrap(),
            &fixed_parse(&Value::Str("0.5".into())).unwrap()).unwrap();
        assert_eq!(fixed_str(tiny), "0");
        // div by zero.
        let f0 = fixed_parse(&Value::Int(0)).unwrap();
        assert!(fixed_binop("fixed_div", &f1, &f0).is_err());
        // overflow: ~9e10 * 2 exceeds the i64 mantissa range.
        let big = fixed_parse(&Value::Str("90000000000".into())).unwrap();
        let two = fixed_parse(&Value::Int(2)).unwrap();
        assert!(fixed_binop("fixed_mul", &big, &two).is_err());
        // cmp / to_int / to_float / to_str.
        assert!(veq(
            &fixed_cmp(&fixed_parse(&Value::Str("2.5".into())).unwrap(),
                      &fixed_parse(&Value::Str("2.50".into())).unwrap()).unwrap(),
            &Value::Int(0)
        ));
        assert!(veq(
            &fixed_to_int(&fixed_parse(&Value::Str("-7.9".into())).unwrap()).unwrap(),
            &Value::Int(-7)
        ));
        assert_eq!(
            str_of(fixed_to_str(&fixed_parse(&Value::Str("12.50000000".into())).unwrap()).unwrap()),
            "12.5"
        );
        assert!(matches!(
            fixed_to_float(&fixed_parse(&Value::Str("1.5".into())).unwrap()).unwrap(),
            Value::Float(f) if (f - 1.5).abs() < 1e-12
        ));
        // fixed() on fixed is identity.
        let f = fixed_parse(&Value::Str("3.25".into())).unwrap();
        assert_eq!(fixed_str(fixed_parse(&f).unwrap()), "3.25");
    }

    // ---- merkle ----

    #[test]
    fn test_merkle_domain_separation() {
        // Leaf hash = sha256(0x00 || canonical), node = sha256(0x01 || l || r).
        let item = Value::Str("leaf".into());
        let canon = canonical_bytes(&item).unwrap();
        let mut leaf_buf = vec![MERKLE_LEAF_TAG];
        leaf_buf.extend_from_slice(&canon);
        assert_eq!(merkle_leaf(&item).unwrap(), sha256_bytes(&leaf_buf));
        let l = [1u8; 32];
        let r = [2u8; 32];
        let mut node_buf = vec![MERKLE_NODE_TAG];
        node_buf.extend_from_slice(&l);
        node_buf.extend_from_slice(&r);
        assert_eq!(merkle_node(&l, &r), sha256_bytes(&node_buf));
        assert_ne!(MERKLE_LEAF_TAG, MERKLE_NODE_TAG);
    }

    #[test]
    fn test_merkle_root_proof_verify_consistency() {
        // All sizes 1..=9 exercise even, odd-tail, and multi-level trees.
        for n in 1..=9usize {
            let items: Vec<Value> = (0..n).map(|i| Value::Str(format!("tx{}", i))).collect();
            let root = str_of(merkle_root(&items).unwrap());
            for i in 0..n {
                let proof = match merkle_proof(&items, i).unwrap() {
                    Value::List(p) => p,
                    _ => unreachable!(),
                };
                assert!(
                    bool_of(merkle_verify(&items[i], i, &proof, &root).unwrap()),
                    "proof failed for n={} i={}", n, i
                );
                // Wrong leaf at same index must fail.
                let wrong = Value::Str(format!("evil{}", i));
                assert!(!bool_of(merkle_verify(&wrong, i, &proof, &root).unwrap()));
                // Wrong index must fail (skip n=1: only index 0 exists).
                if n > 1 {
                    let other_idx = (i + 1) % n;
                    assert!(!bool_of(merkle_verify(&items[i], other_idx, &proof, &root).unwrap()));
                }
            }
        }
        // Tampered proof entry fails.
        let items: Vec<Value> = (0..4).map(|i| Value::Str(format!("t{}", i))).collect();
        let root = str_of(merkle_root(&items).unwrap());
        let mut proof = match merkle_proof(&items, 0).unwrap() {
            Value::List(p) => p,
            _ => unreachable!(),
        };
        proof[0] = Value::Str("00".repeat(32));
        assert!(!bool_of(merkle_verify(&items[0], 0, &proof, &root).unwrap()));
        // Out-of-bounds proof index errors; bad root hex errors.
        assert!(merkle_proof(&items, 4).is_err());
        assert!(merkle_verify(&items[0], 0, &[], "zz").is_err());
        assert!(merkle_verify(&items[0], 0, &[], &"00".repeat(31)).is_err());
        // Empty list root is the documented sha256-of-empty constant.
        assert_eq!(
            str_of(merkle_root(&[]).unwrap()),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        // Single-element tree: empty proof verifies.
        let single = vec![Value::Int(7)];
        let r1 = str_of(merkle_root(&single).unwrap());
        assert!(bool_of(merkle_verify(&Value::Int(7), 0, &[], &r1).unwrap()));
    }

    #[test]
    fn test_merkle_rejects_float_leaves() {
        // Floats cannot enter merkle trees (canonical encoding rejects them).
        assert!(merkle_root(&[Value::Float(1.0)]).is_err());
        assert!(merkle_root(&[Value::Str("ok".into()), Value::Float(2.0)]).is_err());
    }

    // ---- ed25519 ----

    #[test]
    fn test_ed25519_rfc8032_and_batch() {
        // RFC 8032 test vector 1 (empty message).
        let seed = "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60";
        let kp = ed25519_keypair(seed).unwrap();
        let (secret, public) = match &kp {
            Value::List(t) => (str_of(t[0].clone()), str_of(t[1].clone())),
            _ => unreachable!(),
        };
        assert_eq!(
            public,
            "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a"
        );
        let sig = str_of(ed25519_sign(&secret, &Value::Str("".into())).unwrap());
        assert_eq!(
            sig,
            "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"
        );
        assert!(bool_of(ed25519_verify(&public, &Value::Str("".into()), &sig).unwrap()));
        assert!(!bool_of(ed25519_verify(&public, &Value::Str("x".into()), &sig).unwrap()));
        // Deterministic keypair.
        let kp2 = ed25519_keypair(seed).unwrap();
        assert!(veq(&kp, &kp2));
        // Batch: all-valid true, one bad false, malformed errors.
        let s1 = str_of(ed25519_sign(&secret, &Value::Str("a".into())).unwrap());
        let s2 = str_of(ed25519_sign(&secret, &Value::Str("b".into())).unwrap());
        let good = vec![
            Value::List(vec![Value::Str(public.clone()), Value::Str("a".into()), Value::Str(s1.clone())]),
            Value::List(vec![Value::Str(public.clone()), Value::Str("b".into()), Value::Str(s2.clone())]),
        ];
        assert!(bool_of(ed25519_verify_batch(&good).unwrap()));
        let bad = vec![
            Value::List(vec![Value::Str(public.clone()), Value::Str("a".into()), Value::Str(s1)]),
            Value::List(vec![Value::Str(public.clone()), Value::Str("c".into()), Value::Str(s2)]),
        ];
        assert!(!bool_of(ed25519_verify_batch(&bad).unwrap()));
        assert!(ed25519_verify_batch(&[Value::Int(1)]).is_err());
        assert!(ed25519_keypair("zz").is_err());
        assert!(ed25519_verify("zz", &Value::Str("m".into()), &"00".repeat(64)).is_err());
    }

    // ---- payments_apply ----

    #[test]
    fn test_payments_apply() {
        let balances = map_val(&[
            ("alice", Value::Fixed(1_000_000_000)), // 10.00
            ("bob", Value::Fixed(500_000_000)),   // 5.00
        ]);
        let tx = |from: &str, to: &str, amt: i64| {
            map_val(&[
                ("from", Value::Str(from.into())),
                ("to", Value::Str(to.into())),
                ("amount", Value::Fixed(amt)),
            ])
        };
        // Two sequential transfers: alice -> bob 3.00, bob -> alice 1.00.
        let transfers = vec![tx("alice", "bob", 300_000_000), tx("bob", "alice", 100_000_000)];
        let out = payments_apply(&transfers, &balances).unwrap();
        {
            let fields = tridentix_rt_object::lock_fields(match &out {
                Value::Map(c) => c,
                _ => unreachable!(),
            });
            assert!(veq(&fields["alice"], &Value::Fixed(800_000_000)));
            assert!(veq(&fields["bob"], &Value::Fixed(700_000_000)));
        }
        // Original balances untouched (atomic copy semantics).
        {
            let orig = tridentix_rt_object::lock_fields(match &balances {
                Value::Map(c) => c,
                _ => unreachable!(),
            });
            assert!(veq(&orig["alice"], &Value::Fixed(1_000_000_000)));
        }

        // Insufficient funds -> error, and result is not produced.
        let overdraw = vec![tx("alice", "bob", 2_000_000_000)];
        assert!(payments_apply(&overdraw, &balances).is_err());
        // Later transfer sees earlier debit: alice has 10.00, spends 6+5.
        let drain = vec![tx("alice", "bob", 600_000_000), tx("alice", "bob", 500_000_000)];
        assert!(payments_apply(&drain, &balances).is_err());
        // Unknown accounts, missing fields, non-positive amount all error.
        assert!(payments_apply(&[tx("alice", "carol", 1)], &balances).is_err());
        assert!(payments_apply(&[tx("carol", "bob", 1)], &balances).is_err());
        assert!(payments_apply(&[map_val(&[("from", Value::Str("alice".into()))])], &balances).is_err());
        assert!(payments_apply(&[tx("alice", "bob", 0)], &balances).is_err());
        assert!(payments_apply(&[tx("alice", "bob", -1)], &balances).is_err());
        // Mixed representation rejected.
        let mixed_bal = map_val(&[
            ("alice", Value::Fixed(1_000_000_000)),
            ("bob", Value::BigInt(Arc::new(num_bigint::BigInt::from(5)))),
        ]);
        assert!(payments_apply(&[tx("alice", "bob", 1)], &mixed_bal).is_err());
        // Bigint batch works end-to-end.
        let big_balances = map_val(&[
            ("a", Value::BigInt(Arc::new(num_bigint::BigInt::from(1000)))),
            ("b", Value::BigInt(Arc::new(num_bigint::BigInt::from(0)))),
        ]);
        let big_tx = |amt: i64| {
            vec![map_val(&[
                ("from", Value::Str("a".into())),
                ("to", Value::Str("b".into())),
                ("amount", Value::BigInt(Arc::new(num_bigint::BigInt::from(amt)))),
            ])]
        };
        // exceeds balance -> error
        assert!(payments_apply(&big_tx(999_999_999_999), &big_balances).is_err());
        let out = payments_apply(&big_tx(400), &big_balances).unwrap();
        {
            let f = tridentix_rt_object::lock_fields(match &out {
                Value::Map(c) => c,
                _ => unreachable!(),
            });
            assert_eq!(bigint_str(f["a"].clone()), "600");
            assert_eq!(bigint_str(f["b"].clone()), "400");
        }
    }

    // ---- logs_index / state_equal ----

    #[test]
    fn test_logs_index_and_state_equal() {
        let e = |block: i64, tx: &str| {
            map_val(&[
                ("block", Value::Int(block)),
                ("tx", Value::Str(tx.into())),
            ])
        };
        let events = vec![e(1, "a"), e(2, "b"), e(1, "c")];
        let idx = logs_index(&events, "block").unwrap();
        {
            let fields = tridentix_rt_object::lock_fields(match &idx {
                Value::Map(c) => c,
                _ => unreachable!(),
            });
            assert!(veq(
                &fields["1"],
                &Value::List(vec![events[0].clone(), events[2].clone()])
            ));
            assert!(veq(&fields["2"], &Value::List(vec![events[1].clone()])));
        }
        // Missing key field errors.
        assert!(logs_index(&[Value::Int(1)], "block").is_err());
        // Non-string/int key errors.
        assert!(logs_index(&[map_val(&[("k", Value::Bool(true))])], "k").is_err());

        // state_equal: canonical equality, order-independent, strict on floats.
        let s1 = map_val(&[("a", Value::Int(1)), ("b", Value::Str("x".into()))]);
        let s2 = map_val(&[("b", Value::Str("x".into())), ("a", Value::Int(1))]);
        assert!(bool_of(state_equal(&s1, &s2).unwrap()));
        let s3 = map_val(&[("a", Value::Int(2)), ("b", Value::Str("x".into()))]);
        assert!(!bool_of(state_equal(&s1, &s3).unwrap()));
        assert!(state_equal(&Value::Float(1.0), &Value::Float(1.0)).is_err());
        assert!(state_equal(&s1, &Value::Float(1.0)).is_err());
    }
}
