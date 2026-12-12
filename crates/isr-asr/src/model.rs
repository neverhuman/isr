//! JSR / Isosyll INT8 model bundle resolution (supports both release layout and local dev layouts).

use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct AsrModelDir {
    pub root: PathBuf,
    pub live_lm: Option<PathBuf>,
    pub final_lm: Option<PathBuf>,
    pub live_content_fit: Option<PathBuf>,
    pub manifest: Option<PathBuf>,
}

impl AsrModelDir {
    pub fn resolve(root: &Path) -> Result<Self, String> {
        if !root.join("arch.json").is_file() {
            return Err(format!(
                "JSR model bundle missing arch.json at {} (run `./ops/install-models.sh`)",
                root.display()
            ));
        }

        let live_candidates = [
            root.join("lm/live.ulm"),
            root.join("../c4_p0_0_10_40.v2.ulm"),
            root.join("c4_p0_0_10_40.v2.ulm"),
        ];
        let final_candidates = [
            root.join("lm/final.ulm"),
            root.join("../M5.ulm"),
            root.join("M5.ulm"),
            root.join("lm/live.ulm"),
        ];

        let live_lm = live_candidates.into_iter().find(|p| p.is_file());
        let final_lm = final_candidates.into_iter().find(|p| p.is_file());
        let live_content_fit = Some(root.join("lm/live-content-fit.json")).filter(|p| p.is_file());
        let manifest = Some(root.join("MANIFEST")).filter(|p| p.is_file());

        Ok(Self {
            root: root.to_path_buf(),
            live_lm,
            final_lm,
            live_content_fit,
            manifest,
        })
    }

    pub fn has_v62_live_fit(&self) -> bool {
        self.live_content_fit.is_some()
    }

    pub fn summary(&self) -> String {
        format!(
            "{} (live_lm={}, final_lm={}, v6.2_live_fit={})",
            self.root.display(),
            self.live_lm.is_some(),
            self.final_lm.is_some(),
            self.live_content_fit.is_some()
        )
    }
}
