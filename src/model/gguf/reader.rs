//! GGUF v3 container checks, independent of architecture and tensor names.
use super::Error;
use std::{
    collections::BTreeMap,
    io::{Read, Take},
};

// Includes both tokenizer tables, the descriptor list and all length prefixes.
// Bound allocations separately from the available bytes in an untrusted file.
const HEADER_LIMIT: u64 = 32 << 20;
const MAX_ITEMS: u64 = 160_000;
const MAX_STRINGS: usize = 500_000;

#[derive(Debug, PartialEq)]
pub(super) enum Value {
    U32(u32),
    Float(f32),
    Bool(bool),
    Text(String),
    Strings(Vec<String>),
    Ints(Vec<i32>),
    Other,
}

pub(super) type Metadata = BTreeMap<String, Value>;

#[derive(Clone, Copy, Debug)]
pub(in crate::model) enum Kind {
    F16,
    F32,
}

#[derive(Debug)]
pub(in crate::model) struct Tensor {
    pub shape: Vec<usize>,
    pub kind: Kind,
    pub offset: u64,
    pub elements: usize,
}

pub(super) struct Header {
    pub metadata: Metadata,
    pub tensors: BTreeMap<String, Tensor>,
}

const INVALID: Error = Error::Config("GGUF header exceeds limits or is malformed");

struct Reader<R: Read> {
    data: Take<R>,
    strings: usize,
}

impl<R: Read> Reader<R> {
    fn bytes<const N: usize>(&mut self) -> Result<[u8; N], Error> {
        let mut bytes = [0; N];
        self.data.read_exact(&mut bytes)?;
        Ok(bytes)
    }

    fn u32(&mut self) -> Result<u32, Error> {
        Ok(u32::from_le_bytes(self.bytes()?))
    }

    fn u64(&mut self) -> Result<u64, Error> {
        Ok(u64::from_le_bytes(self.bytes()?))
    }

    fn string(&mut self, max: u64) -> Result<String, Error> {
        let n = self.u64()?;
        if n > max || n > self.data.limit() || self.strings == MAX_STRINGS {
            return Err(INVALID);
        }
        self.strings += 1;
        let mut bytes = vec![0; n as usize];
        self.data.read_exact(&mut bytes)?;
        String::from_utf8(bytes).map_err(|_| INVALID)
    }

    fn identifier(&mut self, max: u64) -> Result<String, Error> {
        let name = self.string(max)?;
        if name.is_empty()
            || !name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
        {
            return Err(Error::Config("invalid GGUF key or tensor name"));
        }
        Ok(name)
    }

    fn value(&mut self, ty: u32) -> Result<Value, Error> {
        match ty {
            4 => Ok(Value::U32(self.u32()?)),
            6 => Ok(Value::Float(f32::from_le_bytes(self.bytes()?))),
            7 => match self.bytes::<1>()? {
                [0] => Ok(Value::Bool(false)),
                [1] => Ok(Value::Bool(true)),
                _ => Err(INVALID),
            },
            8 => Ok(Value::Text(self.string(1 << 20)?)),
            9 => {
                let tag = self.u32()?;
                let n = self.u64()?;
                if n > MAX_ITEMS || n > self.data.limit() {
                    return Err(INVALID);
                }
                match tag {
                    8 if n <= self.data.limit() / 8 => (0..n)
                        .map(|_| self.string(4096))
                        .collect::<Result<_, _>>()
                        .map(Value::Strings),
                    5 if n <= self.data.limit() / 4 => (0..n)
                        .map(|_| Ok(i32::from_le_bytes(self.bytes()?)))
                        .collect::<Result<_, Error>>()
                        .map(Value::Ints),
                    // Stage 1 has no nested arrays or numeric tables other than token types.
                    _ => Err(Error::Config("unsupported GGUF metadata array")),
                }
            }
            // Other scalar tags can occur in descriptive, non-model metadata.
            0 | 1 | 2 | 3 | 5 | 10 | 11 | 12 => {
                let mut buf = [0; 8];
                let n = match ty {
                    0 | 1 => 1,
                    2 | 3 => 2,
                    5 => 4,
                    _ => 8,
                };
                self.data.read_exact(&mut buf[..n])?;
                Ok(Value::Other)
            }
            _ => Err(Error::Config("unknown GGUF metadata type")),
        }
    }
}

pub(super) fn read(input: impl Read, length: u64) -> Result<Header, Error> {
    let limit = HEADER_LIMIT.min(length);
    let mut r = Reader {
        data: input.take(limit),
        strings: 0,
    };
    if r.bytes::<4>()? != *b"GGUF" || r.u32()? != 3 {
        return Err(Error::Config("expected little-endian GGUF v3"));
    }
    let count = r.u64()?;
    let keys = r.u64()?;
    if !(1..=512).contains(&count) || keys > 512 {
        return Err(INVALID);
    }
    // Counts are bounded above. Even a one-byte name needs a u64 length,
    // a tag and a value. A tensor also needs rank, one dimension and offset.
    if count * 33 + keys * 14 > r.data.limit() {
        return Err(Error::Config("GGUF counts exceed remaining header bytes"));
    }
    let mut metadata = Metadata::new();
    for _ in 0..keys {
        let key = r.identifier(256)?;
        if metadata.contains_key(&key) {
            return Err(Error::Weights(format!("duplicate GGUF key {key}")));
        }
        if key.starts_with("split.") {
            return Err(Error::Config("split GGUF unsupported, use a single file"));
        }
        let ty = r.u32()?;
        let value = r
            .value(ty)
            .map_err(|e| Error::Weights(format!("GGUF metadata {key}: {e}")))?;
        metadata.insert(key, value);
    }
    let alignment = match metadata.get("general.alignment") {
        None => 32,
        Some(Value::U32(a)) if (8..=65536).contains(a) && a.is_multiple_of(8) => u64::from(*a),
        _ => return Err(Error::Config("invalid GGUF alignment")),
    };
    let mut tensors = BTreeMap::new();
    for _ in 0..count {
        let name = r.identifier(64)?;
        let rank = r.u32()?;
        if !(1..=2).contains(&rank) || tensors.contains_key(&name) {
            return Err(Error::Weights(format!(
                "invalid or duplicate GGUF tensor {name:?}"
            )));
        }
        let mut shape = Vec::new();
        let mut elements = 1usize;
        let bad_shape = || Error::Weights(format!("invalid GGUF dimensions for {name}"));
        for _ in 0..rank {
            let dim = usize::try_from(r.u64()?).map_err(|_| bad_shape())?;
            if dim == 0 {
                return Err(bad_shape());
            }
            elements = elements.checked_mul(dim).ok_or_else(bad_shape)?;
            shape.push(dim);
        }
        // ne[0] is contiguous. Only reverse dimension metadata, never the rows.
        shape.reverse();
        let kind = match r.u32()? {
            0 => Kind::F32,
            1 => Kind::F16,
            ty => {
                return Err(Error::Weights(format!(
                    "unsupported GGML type {ty} for {name}"
                )));
            }
        };
        let offset = r.u64()?;
        if !offset.is_multiple_of(alignment) {
            return Err(Error::Weights(format!(
                "GGUF {name} offset {offset} requires alignment {alignment}"
            )));
        }
        tensors.insert(
            name,
            Tensor {
                shape,
                kind,
                offset,
                elements,
            },
        );
    }
    let base = (limit - r.data.limit()).div_ceil(alignment) * alignment;
    let mut spans = Vec::with_capacity(tensors.len());
    for (name, t) in &mut tensors {
        let relative = t.offset;
        let bounds = || {
            Error::Weights(format!(
                "GGUF {name} at {base}+{relative} exceeds file size {length}"
            ))
        };
        t.offset = base.checked_add(relative).ok_or_else(bounds)?;
        let size = match t.kind {
            Kind::F16 => 2,
            Kind::F32 => 4,
        };
        let bytes = (t.elements as u64).checked_mul(size).ok_or_else(bounds)?;
        let end = t.offset.checked_add(bytes).ok_or_else(bounds)?;
        if end > length {
            return Err(bounds());
        }
        spans.push((t.offset, end, name));
    }
    spans.sort_unstable();
    for pair in spans.windows(2) {
        let (_, end, prev) = pair[0];
        let (start, _, name) = pair[1];
        if start < end {
            return Err(Error::Weights(format!(
                "GGUF tensors {prev} and {name} overlap at byte {start}"
            )));
        }
    }
    Ok(Header { metadata, tensors })
}
