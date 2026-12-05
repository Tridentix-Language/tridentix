//! AI / heavy-compute primitives: tensors, vector math, and text/token
//! pipelines. Pure Rust, no external runtime. Every op bounds-checks shapes
//! and rejects non-finite values so bad input errors instead of producing
//! NaN/Inf or exhausting memory.

use crate::interpreter::{RuntimeError, Value};

pub type RResult<T> = Result<T, RuntimeError>;

fn type_err(msg: impl Into<String>) -> RuntimeError {
    RuntimeError::TypeError(msg.into())
}

/// Hard cap on tensor element count (matches tensor.zeros guard).
pub const MAX_TENSOR_ELEMENTS: usize = 16_000_000;

// ---------------------------------------------------------------------------
// Tensor helpers
// ---------------------------------------------------------------------------

fn tensor_parts(v: &Value) -> RResult<(&[f64], &[usize])> {
    match v {
        Value::Tensor { data, shape } => Ok((data, shape)),
        other => Err(type_err(format!("expected tensor, got {}", other))),
    }
}

fn num(v: &Value) -> RResult<f64> {
    match v {
        Value::Int(n) => Ok(*n as f64),
        Value::Float(f) => Ok(*f),
        other => Err(type_err(format!("expected number, got {}", other))),
    }
}

/// Checked element count for a shape; rejects negatives via caller parse.
fn elem_count(shape: &[usize]) -> RResult<usize> {
    let n = shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| type_err("tensor shape overflows usize"))?;
    if n > MAX_TENSOR_ELEMENTS {
        return Err(type_err(format!(
            "tensor needs {} elements (> {} limit)",
            n, MAX_TENSOR_ELEMENTS
        )));
    }
    Ok(n)
}

/// Parse a shape list like [2, 3] into Vec<usize>.
fn parse_shape(v: &Value) -> RResult<Vec<usize>> {
    match v {
        Value::List(items) => {
            let mut dims = Vec::with_capacity(items.len());
            for item in items {
                match item {
                    Value::Int(n) if *n >= 0 => dims.push(*n as usize),
                    other => {
                        return Err(type_err(format!(
                            "tensor shape entries must be non-negative ints, got {}",
                            other
                        )))
                    }
                }
            }
            Ok(dims)
        }
        other => Err(type_err(format!(
            "expected shape list like [2, 3], got {}",
            other
        ))),
    }
}

fn tensor_val(data: Vec<f64>, shape: Vec<usize>) -> Value {
    Value::Tensor { data, shape }
}

/// tensor(x): scalar -> 1-elem 1-D; flat list -> 1-D; rectangular nested
/// list -> n-D with inferred shape. Ragged/mixed nesting is an error.
pub fn tensor_from(v: &Value) -> RResult<Value> {
    match v {
        Value::Tensor { .. } => Ok(v.clone()),
        Value::List(items) => tensor_from_list(items),
        Value::Int(n) => Ok(tensor_val(vec![*n as f64], vec![1])),
        Value::Float(f) => {
            if !f.is_finite() {
                return Err(type_err("tensor(): non-finite value"));
            }
            Ok(tensor_val(vec![*f], vec![1]))
        }
        other => Err(type_err(format!(
            "tensor() expects numbers or nested lists, got {}",
            other
        ))),
    }
}

fn tensor_from_list(items: &[Value]) -> RResult<Value> {
    if items.is_empty() {
        return Ok(tensor_val(vec![], vec![0]));
    }
    let all_num = items.iter().all(|v| matches!(v, Value::Int(_) | Value::Float(_)));
    if all_num {
        let mut data = Vec::with_capacity(items.len());
        for v in items {
            let x = num(v)?;
            if !x.is_finite() {
                return Err(type_err("tensor(): non-finite value"));
            }
            data.push(x);
        }
        return Ok(tensor_val(data, vec![items.len()]));
    }
    // Nested: every element must be a list of identical shape.
    let mut data = Vec::new();
    let mut sub_shape: Option<Vec<usize>> = None;
    for v in items {
        let sub = match v {
            Value::List(inner) => tensor_from_list(inner)?,
            other => {
                return Err(type_err(format!(
                    "tensor(): ragged nesting — element {} is {}, expected a list",
                    data.len(), other
                )))
            }
        };
        let Value::Tensor { data: sd, shape: ss } = sub else { unreachable!() };
        match &sub_shape {
            None => sub_shape = Some(ss),
            Some(prev) if *prev != ss => {
                return Err(type_err(format!(
                    "tensor(): ragged shape — sub-tensor {:?} vs {:?}",
                    ss, prev
                )))
            }
            _ => {}
        }
        data.extend(sd);
    }
    let mut shape = vec![items.len()];
    shape.extend(sub_shape.unwrap_or_default());
    Ok(tensor_val(data, shape))
}

/// Reject NaN/Inf inputs — they would silently poison every downstream op.
fn ensure_finite(data: &[f64], what: &str) -> RResult<()> {
    for (i, &x) in data.iter().enumerate() {
        if !x.is_finite() {
            return Err(type_err(format!(
                "{}: non-finite value ({}) at flat index {}",
                what, x, i
            )));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Creation / inspection / reshaping
// ---------------------------------------------------------------------------

/// tensor.ones(shape), tensor.full(shape, fill), tensor.rand(shape, rng),
/// tensor.randint(shape, rng, min, max)
pub fn tensor_create(name: &str, args: &[Value]) -> RResult<Value> {
    let shape = parse_shape(args.first().ok_or_else(|| {
        RuntimeError::ArityMismatch { name: name.into(), expected: 1, got: 0 }
    })?)?;
    let total = elem_count(&shape)?;
    match name {
        "tensor.ones" => Ok(tensor_val(vec![1.0; total], shape)),
        "tensor.full" => {
            let fill = num(args.get(1).ok_or_else(|| RuntimeError::ArityMismatch {
                name: name.into(), expected: 2, got: args.len(),
            })?)?;
            if !fill.is_finite() {
                return Err(type_err("tensor.full: fill value must be finite"));
            }
            Ok(tensor_val(vec![fill; total], shape))
        }
        "tensor.rand" | "tensor.randint" => {
            let rng = match args.get(1) {
                Some(Value::Rand(state)) => state,
                Some(other) => {
                    return Err(type_err(format!(
                        "{}() expects a rand generator, got {}",
                        name, other
                    )))
                }
                None => {
                    return Err(RuntimeError::ArityMismatch {
                        name: name.into(), expected: 2, got: 1,
                    })
                }
            };
            if name == "tensor.rand" {
                let data = (0..total)
                    .map(|_| crate::interpreter::rand_next(rng) as f64 / (1u64 << 53) as f64)
                    .collect();
                return Ok(tensor_val(data, shape));
            }
            // tensor.randint(shape, rng, min, max) — ints stored as f64.
            let (min, max) = match (args.get(2), args.get(3)) {
                (Some(Value::Int(a)), Some(Value::Int(b))) => (*a, *b),
                _ => {
                    return Err(type_err(
                        "tensor.randint() expects (shape, rand, int min, int max)",
                    ))
                }
            };
            if min > max {
                return Err(type_err(format!(
                    "tensor.randint(): min ({}) > max ({})",
                    min, max
                )));
            }
            let span = (max as i128 - min as i128 + 1) as u128;
            let data: Vec<f64> = (0..total)
                .map(|_| {
                    let offset = (((crate::interpreter::rand_next(rng) as u128) * span) >> 64) as i128;
                    (min as i128 + offset) as f64
                })
                .collect();
            Ok(tensor_val(data, shape))
        }
        _ => unreachable!("tensor_create called with {}", name),
    }
}

/// tensor.shape(t) -> list of ints; tensor.numel? (len() covers flat size).
pub fn tensor_shape(v: &Value) -> RResult<Value> {
    let (_, shape) = tensor_parts(v)?;
    Ok(Value::List(shape.iter().map(|&d| Value::Int(d as i64)).collect()))
}

/// tensor.reshape(t, shape) — element count must match exactly.
pub fn tensor_reshape(t: &Value, shape_v: &Value) -> RResult<Value> {
    let (data, _) = tensor_parts(t)?;
    let shape = parse_shape(shape_v)?;
    if elem_count(&shape)? != data.len() {
        return Err(type_err(format!(
            "tensor.reshape: {} elements cannot reshape to {:?}",
            data.len(),
            shape
        )));
    }
    Ok(tensor_val(data.to_vec(), shape))
}

/// tensor.flatten(t) -> 1-D tensor with same data.
pub fn tensor_flatten(t: &Value) -> RResult<Value> {
    let (data, _) = tensor_parts(t)?;
    Ok(tensor_val(data.to_vec(), vec![data.len()]))
}

/// tensor.transpose(t): swap the last two axes (matrix transpose for 2-D,
/// batch-of-matrices for higher dims). 1-D returns a copy.
pub fn tensor_transpose(t: &Value) -> RResult<Value> {
    let (data, shape) = tensor_parts(t)?;
    match shape.len() {
        0 | 1 => Ok(tensor_val(data.to_vec(), shape.to_vec())),
        n => {
            let mut new_shape = shape.to_vec();
            new_shape.swap(n - 2, n - 1);
            let strides = strides_of(shape);
            let new_strides = strides_of(&new_shape);
            let total = data.len();
            let mut out = vec![0.0; total];
            for flat in 0..total {
                let mut multi = flat_to_multi(flat, shape, &strides);
                multi.swap(n - 2, n - 1);
                out[multi_to_flat(&multi, &new_strides)] = data[flat];
            }
            Ok(tensor_val(out, new_shape))
        }
    }
}

// ---------------------------------------------------------------------------
// Slicing
// ---------------------------------------------------------------------------

/// tensor.slice(t, start, end) — flat contiguous slice -> 1-D tensor.
pub fn tensor_slice(t: &Value, start_v: &Value, end_v: &Value) -> RResult<Value> {
    let (data, _) = tensor_parts(t)?;
    let start = match start_v {
        Value::Int(n) if *n >= 0 => *n as usize,
        other => return Err(type_err(format!("tensor.slice: start must be non-negative int, got {}", other))),
    };
    let end = match end_v {
        Value::Int(n) if *n >= 0 => *n as usize,
        other => return Err(type_err(format!("tensor.slice: end must be non-negative int, got {}", other))),
    };
    if start > end || end > data.len() {
        return Err(type_err(format!(
            "tensor.slice: range [{}, {}) out of bounds (length {})",
            start, end, data.len()
        )));
    }
    Ok(tensor_val(data[start..end].to_vec(), vec![end - start]))
}

/// tensor.slice_axis(t, axis, start, count) — slice one axis, shape preserved.
pub fn tensor_slice_axis(t: &Value, axis_v: &Value, start_v: &Value, count_v: &Value) -> RResult<Value> {
    let (data, shape) = tensor_parts(t)?;
    let axis = match axis_v {
        Value::Int(n) if *n >= 0 => *n as usize,
        other => return Err(type_err(format!("tensor.slice_axis: axis must be non-negative int, got {}", other))),
    };
    if axis >= shape.len() {
        return Err(type_err(format!(
            "tensor.slice_axis: axis {} out of bounds ({} dims)",
            axis, shape.len()
        )));
    }
    let start = match start_v {
        Value::Int(n) if *n >= 0 => *n as usize,
        other => return Err(type_err(format!("tensor.slice_axis: start must be non-negative int, got {}", other))),
    };
    let count = match count_v {
        Value::Int(n) if *n >= 0 => *n as usize,
        other => return Err(type_err(format!("tensor.slice_axis: count must be non-negative int, got {}", other))),
    };
    if count > shape[axis] || start > shape[axis] - count {
        return Err(type_err(format!(
            "tensor.slice_axis: [{} + {}) exceeds dim {} size {}",
            start, count, axis, shape[axis]
        )));
    }
    let inner: usize = shape[axis + 1..].iter().product();
    let mut out = Vec::with_capacity(data.len() / shape[axis].max(1) * count.max(1));
    let mut new_shape = shape.to_vec();
    new_shape[axis] = count;
    // Copy row-blocks: for each outer index, copy `count` contiguous runs.
    let outer: usize = shape[..axis].iter().product();
    for o in 0..outer {
        let base = o * shape[axis] * inner;
        for c in 0..count {
            let src = base + (start + c) * inner;
            out.extend_from_slice(&data[src..src + inner]);
        }
    }
    Ok(tensor_val(out, new_shape))
}

// ---------------------------------------------------------------------------
// Elementwise ops (tensor OP tensor same shape, or tensor OP scalar)
// ---------------------------------------------------------------------------

/// tensor.add/sub/mul/div — called with exactly 2 args.
pub fn tensor_binop(name: &str, args: &[Value]) -> RResult<Value> {
    let a = args.first().ok_or_else(|| RuntimeError::ArityMismatch {
        name: name.into(), expected: 2, got: 0,
    })?;
    let b = args.get(1).ok_or_else(|| RuntimeError::ArityMismatch {
        name: name.into(), expected: 2, got: 1,
    })?;
    let (ad, ashape) = tensor_parts(a)?;
    ensure_finite(ad, "tensor input")?;
    let op = |x: f64, y: f64| -> f64 {
        match name {
            "tensor.add" => x + y,
            "tensor.sub" => x - y,
            "tensor.mul" => x * y,
            _ => x / y,
        }
    };
    match b {
        Value::Tensor { data: bd, shape: bshape } => {
            if ashape != bshape {
                return Err(type_err(format!(
                    "{}: shape mismatch {:?} vs {:?}",
                    name, ashape, bshape
                )));
            }
            ensure_finite(bd, "tensor input")?;
            if name == "tensor.div" && bd.iter().any(|&d| d == 0.0) {
                return Err(type_err("tensor.div: division by zero in divisor tensor"));
            }
            let out: Vec<f64> = ad.iter().zip(bd.iter()).map(|(&x, &y)| op(x, y)).collect();
            ensure_finite(&out, name)?;
            Ok(tensor_val(out, ashape.to_vec()))
        }
        other => {
            let s = num(other)?;
            if !s.is_finite() {
                return Err(type_err(format!("{}: scalar must be finite", name)));
            }
            if name == "tensor.div" && s == 0.0 {
                return Err(type_err("tensor.div: division by zero scalar"));
            }
            let out: Vec<f64> = ad.iter().map(|&x| op(x, s)).collect();
            ensure_finite(&out, name)?;
            Ok(tensor_val(out, ashape.to_vec()))
        }
    }
}

/// tensor.neg(t) — elementwise negation.
pub fn tensor_neg(t: &Value) -> RResult<Value> {
    let (data, shape) = tensor_parts(t)?;
    Ok(tensor_val(data.iter().map(|&x| -x).collect(), shape.to_vec()))
}

// ---------------------------------------------------------------------------
// Reductions
// ---------------------------------------------------------------------------

/// tensor.mean / tensor.max / tensor.min -> scalar float.
pub fn tensor_reduce(name: &str, t: &Value) -> RResult<Value> {
    let (data, _) = tensor_parts(t)?;
    if data.is_empty() {
        return Err(type_err(format!("{}: empty tensor", name)));
    }
    ensure_finite(data, name)?;
    let result = match name {
        "tensor.mean" => data.iter().sum::<f64>() / data.len() as f64,
        "tensor.max" => data.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b)),
        "tensor.min" => data.iter().fold(f64::INFINITY, |a, &b| a.min(b)),
        _ => unreachable!(),
    };
    if !result.is_finite() {
        return Err(type_err(format!("{}: result overflow", name)));
    }
    Ok(Value::Float(result))
}

/// tensor.softmax(t) — numerically stable (max-subtracted), flattened over
/// all elements, same shape back.
pub fn tensor_softmax(t: &Value) -> RResult<Value> {
    let (data, shape) = tensor_parts(t)?;
    if data.is_empty() {
        return Err(type_err("tensor.softmax: empty tensor"));
    }
    ensure_finite(data, "tensor.softmax")?;
    let max = data.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));
    let exps: Vec<f64> = data.iter().map(|&x| (x - max).exp()).collect();
    let sum: f64 = exps.iter().sum();
    if !(sum > 0.0) || !sum.is_finite() {
        return Err(type_err("tensor.softmax: degenerate input"));
    }
    let out: Vec<f64> = exps.iter().map(|&e| e / sum).collect();
    Ok(tensor_val(out, shape.to_vec()))
}

// ---------------------------------------------------------------------------
// Dot / matmul
// ---------------------------------------------------------------------------

fn strides_of(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1usize; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    strides
}

/// Decode flat index -> row-major multi-index.
fn flat_to_multi(flat: usize, shape: &[usize], strides: &[usize]) -> Vec<usize> {
    let mut multi = vec![0usize; shape.len()];
    let mut rem = flat;
    for i in 0..shape.len() {
        multi[i] = rem / strides[i];
        rem %= strides[i];
    }
    multi
}

fn multi_to_flat(multi: &[usize], strides: &[usize]) -> usize {
    multi.iter().zip(strides).map(|(&m, &s)| m * s).sum()
}

/// tensor.dot(a, b) — flattened dot product, equal lengths required.
pub fn tensor_dot(a: &Value, b: &Value) -> RResult<Value> {
    let (ad, _) = tensor_parts(a)?;
    let (bd, _) = tensor_parts(b)?;
    if ad.len() != bd.len() {
        return Err(type_err(format!(
            "tensor.dot: length mismatch {} vs {}",
            ad.len(),
            bd.len()
        )));
    }
    ensure_finite(ad, "tensor.dot")?;
    ensure_finite(bd, "tensor.dot")?;
    let mut acc = 0.0f64;
    for (&x, &y) in ad.iter().zip(bd.iter()) {
        acc += x * y;
    }
    if !acc.is_finite() {
        return Err(type_err("tensor.dot: result overflow"));
    }
    Ok(Value::Float(acc))
}

/// tensor.matmul(a, b) — 1-D/2-D cases:
///   [k]·[k]   -> scalar float (dot)
///   [m,k]·[k,n] -> [m,n]
///   [k]·[k,n] -> [n]
///   [m,k]·[k] -> [m]
pub fn tensor_matmul(a: &Value, b: &Value) -> RResult<Value> {
    let (ad, ashape) = tensor_parts(a)?;
    let (bd, bshape) = tensor_parts(b)?;
    ensure_finite(ad, "tensor.matmul")?;
    ensure_finite(bd, "tensor.matmul")?;

    // 1-D @ 1-D -> scalar
    if ashape.len() == 1 && bshape.len() == 1 {
        if ashape[0] != bshape[0] {
            return Err(type_err(format!(
                "tensor.matmul: inner dims {} vs {} mismatch",
                ashape[0], bshape[0]
            )));
        }
        let mut acc = 0.0;
        for (&x, &y) in ad.iter().zip(bd.iter()) {
            acc += x * y;
        }
        if !acc.is_finite() {
            return Err(type_err("tensor.matmul: result overflow"));
        }
        return Ok(Value::Float(acc));
    }

    // Promote vectors: a_vec [k] -> [1,k]; b_vec [k] -> [k,1]
    let (a_mat, ash) = if ashape.len() == 1 {
        (ad.to_vec(), vec![1usize, ashape[0]])
    } else {
        (ad.to_vec(), ashape.to_vec())
    };
    let (b_mat, bsh) = if bshape.len() == 1 {
        // column vector [k] -> [k,1]
        (bd.to_vec(), vec![bshape[0], 1usize])
    } else {
        (bd.to_vec(), bshape.to_vec())
    };
    if ash.len() != 2 || bsh.len() != 2 {
        return Err(type_err(format!(
            "tensor.matmul: only 1-D/2-D tensors supported, got shapes {:?} and {:?}",
            ashape, bshape
        )));
    }
    let (m, k) = (ash[0], ash[1]);
    let (k2, n) = (bsh[0], bsh[1]);
    if k != k2 {
        return Err(type_err(format!(
            "tensor.matmul: inner dims {} vs {} mismatch",
            k, k2
        )));
    }
    if m.checked_mul(n).map_or(true, |t| t > MAX_TENSOR_ELEMENTS) {
        return Err(type_err(format!(
            "tensor.matmul: output {}x{} exceeds element limit",
            m, n
        )));
    }
    let mut out = vec![0.0f64; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f64;
            for p in 0..k {
                acc += a_mat[i * k + p] * b_mat[p * n + j];
            }
            out[i * n + j] = acc;
        }
    }
    if out.iter().any(|x| !x.is_finite()) {
        return Err(type_err("tensor.matmul: result contains non-finite values"));
    }
    // Squeeze promoted dims back to vectors where the original was 1-D.
    let out_shape = match (ashape.len(), bshape.len()) {
        (1, 2) => vec![n],
        (2, 1) => vec![m],
        _ => vec![m, n],
    };
    Ok(tensor_val(out, out_shape))
}

// ---------------------------------------------------------------------------
// Conversions
// ---------------------------------------------------------------------------

/// tensor.to_list(t) -> flat list of floats.
pub fn tensor_to_list(t: &Value) -> RResult<Value> {
    let (data, _) = tensor_parts(t)?;
    Ok(Value::List(data.iter().map(|&x| Value::Float(x)).collect()))
}

/// tensor.to_ints(t) -> flat list of ints. Every element must be finite,
/// integral, and inside i64 range — no silent truncation.
pub fn tensor_to_ints(t: &Value) -> RResult<Value> {
    let (data, _) = tensor_parts(t)?;
    let mut out = Vec::with_capacity(data.len());
    for (i, &x) in data.iter().enumerate() {
        if !x.is_finite() || x.fract() != 0.0 || x < -9.223372036854776e18 || x >= 9.223372036854776e18 {
            return Err(type_err(format!(
                "tensor.to_ints: element {} ({}) is not an exact int64",
                i, x
            )));
        }
        out.push(Value::Int(x as i64));
    }
    Ok(Value::List(out))
}

// ---------------------------------------------------------------------------
// Text / token / chunk pipeline
// ---------------------------------------------------------------------------

/// str_tokens(s) — deterministic whitespace tokenization.
pub fn str_tokens(s: &str) -> Value {
    Value::List(s.split_whitespace().map(|t| Value::Str(t.to_string())).collect())
}

/// str_bytes(s) — UTF-8 bytes as int list.
pub fn str_bytes(s: &str) -> Value {
    Value::List(s.bytes().map(|b| Value::Int(b as i64)).collect())
}

/// bytes_str(list) — inverse of str_bytes; strict UTF-8 validation.
pub fn bytes_str(v: &Value) -> RResult<Value> {
    let bytes = crate::crypto::value_bytes(v)?;
    String::from_utf8(bytes)
        .map(Value::Str)
        .map_err(|e| type_err(format!("bytes_str(): invalid UTF-8: {}", e)))
}

/// str_chunks(s, size, overlap) — sliding char windows. size > 0,
/// 0 <= overlap < size. Last partial window is included.
pub fn str_chunks(s: &str, size: usize, overlap: usize) -> RResult<Value> {
    if size == 0 {
        return Err(type_err("str_chunks(): size must be > 0"));
    }
    if overlap >= size {
        return Err(type_err(format!(
            "str_chunks(): overlap ({}) must be < size ({})",
            overlap, size
        )));
    }
    let chars: Vec<char> = s.chars().collect();
    if chars.is_empty() {
        return Ok(Value::List(vec![]));
    }
    let step = size - overlap;
    let mut out = Vec::new();
    let mut start = 0usize;
    while start < chars.len() {
        let end = (start + size).min(chars.len());
        out.push(Value::Str(chars[start..end].iter().collect()));
        if end == chars.len() {
            break;
        }
        start += step;
    }
    Ok(Value::List(out))
}

/// list_chunk(list, size) — non-overlapping batches.
pub fn list_chunk(items: &[Value], size: usize) -> RResult<Value> {
    if size == 0 {
        return Err(type_err("list_chunk(): size must be > 0"));
    }
    Ok(Value::List(
        items.chunks(size).map(|c| Value::List(c.to_vec())).collect(),
    ))
}

/// list_window(list, size, step) — sliding windows of elements.
pub fn list_window(items: &[Value], size: usize, step: usize) -> RResult<Value> {
    if size == 0 {
        return Err(type_err("list_window(): size must be > 0"));
    }
    if step == 0 {
        return Err(type_err("list_window(): step must be > 0"));
    }
    if items.len() < size {
        return Ok(Value::List(vec![]));
    }
    Ok(Value::List(
        (0..=items.len() - size)
            .step_by(step)
            .map(|i| Value::List(items[i..i + size].to_vec()))
            .collect(),
    ))
}

// ---------------------------------------------------------------------------
// Vector ops (lists of numbers — embedding-friendly)
// ---------------------------------------------------------------------------

fn vec_of_floats(v: &Value, what: &str) -> RResult<Vec<f64>> {
    match v {
        Value::List(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                out.push(num(item).map_err(|_| {
                    type_err(format!("{}: vector entries must be numbers", what))
                })?);
            }
            Ok(out)
        }
        Value::Tensor { data, .. } => Ok(data.clone()),
        other => Err(type_err(format!("{}: expected list or tensor, got {}", what, other))),
    }
}

fn vec_binary(name: &str, a: &Value, b: &Value) -> RResult<Vec<f64>> {
    let (x, y) = (vec_of_floats(a, name)?, vec_of_floats(b, name)?);
    if x.len() != y.len() {
        return Err(type_err(format!(
            "{}: vector length mismatch {} vs {}",
            name, x.len(), y.len()
        )));
    }
    Ok(x.iter().zip(y.iter()).map(|(&p, &q)| p * q).collect())
}

/// vec_dot(a, b) -> float.
pub fn vec_dot(a: &Value, b: &Value) -> RResult<Value> {
    let prods = vec_binary("vec_dot", a, b)?;
    let acc: f64 = prods.iter().sum();
    if !acc.is_finite() {
        return Err(type_err("vec_dot: result overflow"));
    }
    Ok(Value::Float(acc))
}

/// vec_l2_norm(v) -> float. Errors on empty vector or non-finite result.
pub fn vec_l2_norm(v: &Value) -> RResult<Value> {
    let x = vec_of_floats(v, "vec_l2_norm")?;
    if x.is_empty() {
        return Err(type_err("vec_l2_norm: empty vector"));
    }
    let sum: f64 = x.iter().map(|&e| e * e).sum();
    let norm = sum.sqrt();
    if !norm.is_finite() {
        return Err(type_err("vec_l2_norm: result overflow"));
    }
    Ok(Value::Float(norm))
}

/// cosine_similarity(a, b) -> float in [-1, 1]. Zero-norm vectors are an
/// error — the similarity is undefined, not zero.
pub fn cosine_similarity(a: &Value, b: &Value) -> RResult<Value> {
    let prods = vec_binary("cosine_similarity", a, b)?;
    let dot: f64 = prods.iter().sum();
    let na = vec_of_floats(a, "cosine_similarity")?;
    let nb = vec_of_floats(b, "cosine_similarity")?;
    let sa: f64 = na.iter().map(|&e| e * e).sum::<f64>().sqrt();
    let sb: f64 = nb.iter().map(|&e| e * e).sum::<f64>().sqrt();
    if sa == 0.0 || sb == 0.0 {
        return Err(type_err("cosine_similarity: zero-norm vector"));
    }
    let sim = dot / (sa * sb);
    if !sim.is_finite() {
        return Err(type_err("cosine_similarity: result overflow"));
    }
    Ok(Value::Float(sim))
}

/// vec_normalize(v) -> unit vector as float list.
pub fn vec_normalize(v: &Value) -> RResult<Value> {
    let x = vec_of_floats(v, "vec_normalize")?;
    if x.is_empty() {
        return Err(type_err("vec_normalize: empty vector"));
    }
    let sum: f64 = x.iter().map(|&e| e * e).sum();
    let norm = sum.sqrt();
    if norm == 0.0 || !norm.is_finite() {
        return Err(type_err("vec_normalize: zero or non-finite norm"));
    }
    let out: Vec<f64> = x.iter().map(|&e| e / norm).collect();
    if out.iter().any(|e| !e.is_finite()) {
        return Err(type_err("vec_normalize: result overflow"));
    }
    Ok(Value::List(out.into_iter().map(Value::Float).collect()))
}

// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------

pub fn is_ai_builtin(name: &str) -> bool {
    matches!(
        name,
        "tensor.ones" | "tensor.full" | "tensor.rand" | "tensor.randint"
            | "tensor.shape" | "tensor.reshape" | "tensor.flatten" | "tensor.transpose"
            | "tensor.slice" | "tensor.slice_axis"
            | "tensor.add" | "tensor.sub" | "tensor.mul" | "tensor.div" | "tensor.neg"
            | "tensor.mean" | "tensor.max" | "tensor.min" | "tensor.softmax"
            | "tensor.dot" | "tensor.matmul"
            | "tensor.to_list" | "tensor.to_ints"
            | "str_tokens" | "str_bytes" | "bytes_str"
            | "str_chunks" | "list_chunk" | "list_window"
            | "vec_dot" | "vec_l2_norm" | "cosine_similarity" | "vec_normalize"
    )
}

/// Entry point from eval_call. `args` are already evaluated.
pub fn call(name: &str, args: &[Value]) -> RResult<Value> {
    let arg = |i: usize| -> RResult<&Value> {
        args.get(i).ok_or_else(|| RuntimeError::ArityMismatch {
            name: name.into(),
            expected: i + 1,
            got: args.len(),
        })
    };
    match name {
        "tensor.ones" | "tensor.full" | "tensor.rand" | "tensor.randint" => tensor_create(name, args),
        "tensor.shape" => tensor_shape(arg(0)?),
        "tensor.reshape" => tensor_reshape(arg(0)?, arg(1)?),
        "tensor.flatten" => tensor_flatten(arg(0)?),
        "tensor.transpose" => tensor_transpose(arg(0)?),
        "tensor.slice" => tensor_slice(arg(0)?, arg(1)?, arg(2)?),
        "tensor.slice_axis" => tensor_slice_axis(arg(0)?, arg(1)?, arg(2)?, arg(3)?),
        "tensor.add" | "tensor.sub" | "tensor.mul" | "tensor.div" => tensor_binop(name, args),
        "tensor.neg" => tensor_neg(arg(0)?),
        "tensor.mean" | "tensor.max" | "tensor.min" => tensor_reduce(name, arg(0)?),
        "tensor.softmax" => tensor_softmax(arg(0)?),
        "tensor.dot" => tensor_dot(arg(0)?, arg(1)?),
        "tensor.matmul" => tensor_matmul(arg(0)?, arg(1)?),
        "tensor.to_list" => tensor_to_list(arg(0)?),
        "tensor.to_ints" => tensor_to_ints(arg(0)?),
        "str_tokens" => match arg(0)? {
            Value::Str(s) => Ok(str_tokens(s)),
            other => Err(type_err(format!("str_tokens() expects a string, got {}", other))),
        },
        "str_bytes" => match arg(0)? {
            Value::Str(s) => Ok(str_bytes(s)),
            other => Err(type_err(format!("str_bytes() expects a string, got {}", other))),
        },
        "bytes_str" => bytes_str(arg(0)?),
        "str_chunks" => {
            let s = match arg(0)? {
                Value::Str(s) => s.clone(),
                other => return Err(type_err(format!("str_chunks() expects a string, got {}", other))),
            };
            let size = usize_arg(arg(1)?, "str_chunks size")?;
            let overlap = usize_arg(arg(2)?, "str_chunks overlap")?;
            str_chunks(&s, size, overlap)
        }
        "list_chunk" => match arg(0)? {
            Value::List(items) => list_chunk(items, usize_arg(arg(1)?, "list_chunk size")?),
            other => Err(type_err(format!("list_chunk() expects a list, got {}", other))),
        },
        "list_window" => match arg(0)? {
            Value::List(items) => list_window(
                items,
                usize_arg(arg(1)?, "list_window size")?,
                usize_arg(arg(2)?, "list_window step")?,
            ),
            other => Err(type_err(format!("list_window() expects a list, got {}", other))),
        },
        "vec_dot" => vec_dot(arg(0)?, arg(1)?),
        "vec_l2_norm" => vec_l2_norm(arg(0)?),
        "cosine_similarity" => cosine_similarity(arg(0)?, arg(1)?),
        "vec_normalize" => vec_normalize(arg(0)?),
        _ => unreachable!("ai::call dispatched unknown builtin {}", name),
    }
}

fn usize_arg(v: &Value, what: &str) -> RResult<usize> {
    match v {
        Value::Int(n) if *n >= 0 => Ok(*n as usize),
        other => Err(type_err(format!("{} must be a non-negative int, got {}", what, other))),
    }
}
