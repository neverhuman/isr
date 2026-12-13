//! Fixed-reply audio clip cache (U1.5).
//!
//! Caches deterministic pre-rendered audio clips for known instant responses,
//! keyed by `(voice_id, speed_bps, text_sha256, bundle_sha256)` and invalidated
//! whenever persona, mission, or voice bundle hashes change.

use std::collections::HashMap;

use isr_core::sha256_hex;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ClipKey {
    pub voice_id: String,
    pub speed_bps: u16,
    pub text_sha256: String,
    pub bundle_sha256: String,
}

impl ClipKey {
    pub fn new(voice_id: &str, speed: f32, text: &str, bundle_sha256: &str) -> Self {
        let speed_bps = (speed.clamp(0.5, 3.0) * 100.0).round() as u16;
        Self {
            voice_id: voice_id.to_owned(),
            speed_bps,
            text_sha256: sha256_hex(text.as_bytes()),
            bundle_sha256: bundle_sha256.to_owned(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct CachedClip {
    pub sample_rate: u32,
    pub pcm_i16: Vec<i16>,
    pub profile_sha256: String,
}

#[derive(Debug, Default, Clone)]
pub struct FixedClipCache {
    clips: HashMap<ClipKey, CachedClip>,
    active_profile_sha256: String,
}

impl FixedClipCache {
    pub fn new(profile_sha256: impl Into<String>) -> Self {
        Self {
            clips: HashMap::new(),
            active_profile_sha256: profile_sha256.into(),
        }
    }

    /// Invalidate cached static clips when persona/mission/catalog changes.
    pub fn sync_profile(&mut self, profile_sha256: &str) -> usize {
        if self.active_profile_sha256 == profile_sha256 {
            return 0;
        }
        let dropped = self.clips.len();
        self.clips.clear();
        self.active_profile_sha256 = profile_sha256.to_owned();
        dropped
    }

    pub fn put(&mut self, key: ClipKey, sample_rate: u32, pcm_i16: Vec<i16>) {
        self.clips.insert(
            key,
            CachedClip {
                sample_rate,
                pcm_i16,
                profile_sha256: self.active_profile_sha256.clone(),
            },
        );
    }

    pub fn get(&self, key: &ClipKey) -> Option<&CachedClip> {
        self.clips
            .get(key)
            .filter(|c| c.profile_sha256 == self.active_profile_sha256)
    }

    pub fn len(&self) -> usize {
        self.clips.len()
    }

    pub fn is_empty(&self) -> bool {
        self.clips.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clip_cache_keys_by_voice_speed_text_bundle_and_invalidates_on_profile_change() {
        let mut cache = FixedClipCache::new("prof_v1");
        let k1 = ClipKey::new("jarvis", 1.5, "Timer set.", "xsr_v6");
        let k2 = ClipKey::new("jarvis", 1.25, "Timer set.", "xsr_v6");
        cache.put(k1.clone(), 48_000, vec![10, -10, 20]);
        assert!(cache.get(&k1).is_some());
        assert!(cache.get(&k2).is_none());

        assert_eq!(cache.sync_profile("prof_v1"), 0);
        assert_eq!(cache.sync_profile("prof_v2"), 1);
        assert!(cache.get(&k1).is_none());
    }
}
