use crate::block::Signed;
use crate::evidence::Evidence;
use crate::types::*;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Manifest {
    pub version: u8,
    /// last block of the session chain
    pub head: Hash32,
    pub blocks: Vec<Signed>,
    /// raw block id (hex) to file name under `parts/`
    pub files: BTreeMap<String, String>,
    /// what the notaries would be asked for; None until it has been fetched
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evidence: Option<Evidence>,
}

impl Manifest {
    pub fn load(dir: &Path) -> std::io::Result<Self> {
        let data = std::fs::read(dir.join("manifest.json"))?;
        serde_json::from_slice(&data).map_err(std::io::Error::other)
    }

    pub fn save(&self, dir: &Path) -> std::io::Result<()> {
        std::fs::create_dir_all(dir.join("parts"))?;
        let data = serde_json::to_vec(self).map_err(std::io::Error::other)?;
        // never half a manifest, even when one is replaced
        let part = dir.join("manifest.json.part");
        std::fs::write(&part, data)?;
        std::fs::rename(part, dir.join("manifest.json"))
    }
}
