//! Bounded playback evidence. Device callbacks publish compact spans into a
//! preallocated queue. Only non-realtime readers lock the ledger or copy labels.
#[cfg(any(target_os = "macos", test))]
use crossbeam_channel::Sender;
use crossbeam_channel::{bounded, Receiver};
use std::collections::VecDeque;
use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering},
    Mutex,
};

const HISTORY: usize = 64;
static NEXT_DEVICE: AtomicU64 = AtomicU64::new(1);

#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub enum RenderSource {
    #[default]
    Model,
    Direct,
    Timer,
    External,
    Chime,
    Audition,
    Cached,
    Teacher,
    Error,
}

#[derive(Clone, Debug, Default)]
pub struct RenderSnapshot {
    pub render_id: u64,
    pub generation: u64,
    pub source: RenderSource,
    pub parent_turn: Option<String>,
    pub device_epoch: u64,
    pub submitted_samples: u64,
    pub pipe_samples: u64,
    pub simulated_samples: u64,
    /// Native output frames, including silence. Only device callbacks advance this clock.
    pub device_frames: u64,
    pub sample_rate: u32,
    pub rendered_frames: u64,
    pub first_frame: Option<u64>,
    pub last_frame_exclusive: Option<u64>,
    pub gain: f32,
    pub reference_lost: bool,
    pub cancelled: bool,
}

#[derive(Clone, Copy)]
pub(crate) struct RenderKey {
    pub generation: u64,
    pub id: u64,
}

#[derive(Clone, Copy)]
struct Span {
    key: RenderKey,
    start: u64,
    count: u64,
    gain: f32,
    rate: u32,
}

pub(crate) struct RenderLedger {
    device_epoch: u64,
    next: AtomicU64,
    active: AtomicU64,
    clock: AtomicU64,
    lost: AtomicBool,
    #[cfg(any(target_os = "macos", test))]
    tx: Sender<Span>,
    rx: Receiver<Span>,
    records: Mutex<VecDeque<RenderSnapshot>>,
}

impl Default for RenderLedger {
    fn default() -> Self {
        let (tx, rx) = bounded(512);
        #[cfg(all(not(target_os = "macos"), not(test)))]
        drop(tx);
        Self {
            device_epoch: NEXT_DEVICE.fetch_add(1, Ordering::Relaxed),
            next: AtomicU64::new(1),
            active: AtomicU64::new(0),
            clock: AtomicU64::new(0),
            lost: AtomicBool::new(false),
            #[cfg(any(target_os = "macos", test))]
            tx,
            rx,
            records: Mutex::new(VecDeque::with_capacity(HISTORY)),
        }
    }
}

impl RenderLedger {
    fn drain(&self, records: &mut VecDeque<RenderSnapshot>) {
        while let Ok(span) = self.rx.try_recv() {
            if let Some(row) = records
                .iter_mut()
                .rev()
                .find(|r| r.render_id == span.key.id && r.generation == span.key.generation)
            {
                row.first_frame.get_or_insert(span.start);
                row.last_frame_exclusive = Some(span.start + span.count);
                row.rendered_frames += span.count;
                row.gain = span.gain;
                row.sample_rate = span.rate;
            }
        }
        let clock = self.clock.load(Ordering::Acquire);
        let lost = self.lost.load(Ordering::Acquire);
        if let Some(gen) = records.back().map(|r| r.generation) {
            for r in records.iter_mut().rev().take_while(|r| r.generation == gen) {
                r.device_frames = clock;
                r.reference_lost |= lost;
            }
        }
    }

    pub fn register(
        &self,
        generation: u64,
        source: RenderSource,
        parent: Option<&str>,
    ) -> RenderKey {
        let key = self.create(generation, source, parent);
        self.active.store(key.id, Ordering::Release);
        key
    }
    pub fn chime(&self, generation: u64) -> RenderKey {
        self.create(generation, RenderSource::Chime, None)
    }
    fn create(&self, generation: u64, source: RenderSource, parent: Option<&str>) -> RenderKey {
        let id = self.next.fetch_add(1, Ordering::Relaxed);
        let mut records = self.records.lock().unwrap_or_else(|e| e.into_inner());
        self.drain(&mut records);
        if records.len() == HISTORY {
            records.pop_front();
        }
        records.push_back(RenderSnapshot {
            render_id: id,
            generation,
            source,
            parent_turn: parent.map(str::to_owned),
            device_epoch: self.device_epoch,
            ..Default::default()
        });
        RenderKey { generation, id }
    }
    pub fn active(&self, generation: u64) -> RenderKey {
        RenderKey {
            generation,
            id: self.active.load(Ordering::Acquire),
        }
    }
    pub fn cancel(&self, generation: u64) {
        let mut records = self.records.lock().unwrap_or_else(|e| e.into_inner());
        self.drain(&mut records);
        for entry in records
            .iter_mut()
            .rev()
            .take_while(|r| r.generation == generation)
        {
            entry.cancelled = true;
        }
    }
    pub fn submitted(&self, key: RenderKey, n: usize) {
        self.update(key, |r| r.submitted_samples += n as u64);
    }
    pub fn fallback(&self, key: RenderKey, n: usize, simulated: bool, gain: f32) {
        self.update(key, |r| {
            if simulated {
                r.simulated_samples += n as u64;
            } else {
                r.pipe_samples += n as u64;
            }
            r.gain = gain;
        });
    }
    fn update(&self, key: RenderKey, apply: impl FnOnce(&mut RenderSnapshot)) {
        let mut records = self.records.lock().unwrap_or_else(|e| e.into_inner());
        self.drain(&mut records);
        if let Some(r) = records
            .iter_mut()
            .rev()
            .find(|r| r.render_id == key.id && r.generation == key.generation)
        {
            apply(r)
        }
    }
    pub fn latest(&self) -> RenderSnapshot {
        let mut records = self.records.lock().unwrap_or_else(|e| e.into_inner());
        self.drain(&mut records);
        records.back().cloned().unwrap_or_else(|| RenderSnapshot {
            device_epoch: self.device_epoch,
            device_frames: self.clock.load(Ordering::Acquire),
            reference_lost: self.lost.load(Ordering::Acquire),
            ..Default::default()
        })
    }
    pub fn history(&self) -> Vec<RenderSnapshot> {
        let mut records = self.records.lock().unwrap_or_else(|e| e.into_inner());
        self.drain(&mut records);
        records.iter().cloned().collect()
    }
    #[cfg(any(target_os = "macos", test))]
    pub fn advance(&self, frames: usize) -> u64 {
        self.clock.fetch_add(frames as u64, Ordering::AcqRel)
    }
    pub fn reference_drop(&self) {
        self.lost.store(true, Ordering::Release);
    }
    #[cfg(any(target_os = "macos", test))]
    pub fn rendered(&self, key: RenderKey, start: u64, count: u64, gain: f32, rate: u32) {
        if count > 0
            && self
                .tx
                .try_send(Span {
                    key,
                    start,
                    count,
                    gain,
                    rate,
                })
                .is_err()
        {
            self.reference_drop();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn callback_padding_and_silence_are_not_speech() {
        let ledger = RenderLedger::default();
        let key = ledger.register(2, RenderSource::Direct, None);
        ledger.submitted(key, 240);
        assert_eq!(ledger.latest().first_frame, None);
        ledger.advance(480);
        let first = ledger.advance(480);
        ledger.rendered(key, first, 240, 0.25, 48000);
        let snapshot = ledger.latest();
        assert_eq!(snapshot.device_frames, 960);
        assert_eq!(snapshot.first_frame, Some(480));
        assert_eq!(snapshot.last_frame_exclusive, Some(720));
        assert_eq!(snapshot.rendered_frames, 240);
        assert_eq!(snapshot.gain, 0.25);
        ledger.cancel(2);
        let next = ledger.register(3, RenderSource::Timer, None);
        ledger.rendered(key, 960, 16, 1., 48000);
        assert_eq!(ledger.latest().render_id, next.id);
        assert_eq!(ledger.latest().rendered_frames, 0);
        assert!(ledger.history()[0].cancelled);
    }

    #[test]
    fn overloaded_callback_marks_uncertainty_and_new_route_gets_a_fresh_epoch() {
        let ledger = RenderLedger::default();
        let key = ledger.register(1, RenderSource::External, None);
        for _ in 0..513 {
            ledger.rendered(key, ledger.advance(1), 1, 1., 48000);
        }
        let last = ledger.latest();
        assert!(last.reference_lost);
        let new_route = RenderLedger::default().latest();
        assert_ne!(last.device_epoch, new_route.device_epoch);
        assert_eq!(new_route.device_frames, 0);
    }
}
