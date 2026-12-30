use ed25519_dalek::{Signature, Signer, SigningKey, Verifier, VerifyingKey};
use serde::{Deserialize, Deserializer, Serialize, Serializer, de::Error as _};
use std::fmt;

/// of a bundle
pub const VERSION: u8 = 2;
/// Of a session, in its open block. Before 3 a notary was sent the session's blocks themselves; since then it is
/// told only their hashes. Both can be checked, only the newer is made.
pub const SESSION_VERSION: u8 = 3;
pub const OLDEST_SESSION: u8 = 2;
/// The recorder did not say; the examiner decides from the footage.
pub const MODE_UNDECLARED: u8 = 0;
pub const MODE_DIRECT: u8 = 1;
pub const MODE_REFLECTED: u8 = 2;
/// A projector lights the scene; two fixed cameras beside it film it.
pub const MODE_PROJECTED: u8 = 3;
pub const EMIT_SCREEN: u8 = 1;
pub const EMIT_QR: u8 = 2;
pub const EMIT_TORCH: u8 = 4;
pub const EMIT_FIELD: u8 = 8;
pub const EMIT_ACTIONS: u8 = 16;
/// The upper symbol is redrawn every slot; the lower keeps its text for as long as its colour.
pub const EMIT_STEADY: u8 = 32;

pub const MIN_SLOT_MS: u32 = 16;
pub const MIN_SEGMENT_MS: u32 = 16;

macro_rules! hex_newtype {
    ($name:ident, $len:expr) => {
        #[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
        pub struct $name(pub [u8; $len]);

        impl $name {
            pub fn from_hex(s: &str) -> Option<Self> {
                let v = hex::decode(s).ok()?;
                Some(Self(v.try_into().ok()?))
            }
            pub fn to_hex(&self) -> String {
                hex::encode(self.0)
            }
        }
        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(&self.to_hex())
            }
        }
        impl fmt::Debug for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(&self.to_hex())
            }
        }
        impl Serialize for $name {
            fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
                s.serialize_str(&self.to_hex())
            }
        }
        impl<'de> Deserialize<'de> for $name {
            fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
                let s = String::deserialize(d)?;
                Self::from_hex(&s).ok_or_else(|| D::Error::custom("bad hex length"))
            }
        }
    };
}

hex_newtype!(Hash32, 32);
hex_newtype!(Sig, 64);

impl Hash32 {
    pub const ZERO: Hash32 = Hash32([0u8; 32]);
    pub fn short(&self) -> String {
        hex::encode(&self.0[..4])
    }
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct HexBytes(pub Vec<u8>);

impl Serialize for HexBytes {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&hex::encode(&self.0))
    }
}
impl<'de> Deserialize<'de> for HexBytes {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let s = String::deserialize(d)?;
        hex::decode(&s).map(HexBytes).map_err(D::Error::custom)
    }
}

pub struct Keypair(SigningKey);

impl Keypair {
    pub fn generate() -> Self {
        Self::from_seed(rand::random())
    }
    pub fn from_seed(seed: [u8; 32]) -> Self {
        Keypair(SigningKey::from_bytes(&seed))
    }
    pub fn seed(&self) -> [u8; 32] {
        self.0.to_bytes()
    }
    pub fn public(&self) -> Hash32 {
        Hash32(self.0.verifying_key().to_bytes())
    }
    pub fn sign_id(&self, id: &Hash32) -> Sig {
        Sig(self.0.sign(&id.0).to_bytes())
    }
}

pub fn verify_sig(pk: &Hash32, id: &Hash32, sig: &Sig) -> bool {
    let Ok(key) = VerifyingKey::from_bytes(&pk.0) else {
        return false;
    };
    key.verify(&id.0, &Signature::from_bytes(&sig.0)).is_ok()
}

pub fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}
