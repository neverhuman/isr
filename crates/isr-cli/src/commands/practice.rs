//! Practice consumes mic frames without making an ASR or conversation turn.
use super::{
    acoustic,
    store::{Library, Store, Update, LIMIT},
    Entry, REPLY,
};
use std::{collections::VecDeque, time::Instant};
use tokio::sync::oneshot;

#[derive(Default)]
pub struct Recorder {
    leading: VecDeque<i16>,
    pcm: Vec<i16>,
    loud: usize,
    quiet: usize,
    pub takes: Vec<Vec<i16>>,
    pub level: f32,
    pub recording: bool,
    pub message: String,
    wait_quiet: bool,
}
impl Recorder {
    pub fn clear_take(&mut self) {
        self.leading.clear();
        self.pcm.clear();
        self.quiet = 0;
        self.loud = 0;
        self.recording = false;
    }
    pub fn push(&mut self, pcm: &[i16], goal: usize) {
        if self.takes.len() >= goal || pcm.is_empty() {
            return;
        }
        self.level = (pcm.iter().map(|&x| f32::from(x).powi(2)).sum::<f32>() / pcm.len() as f32)
            .sqrt()
            / 32768.;
        let audible = self.level > if self.recording { 0.004 } else { 0.009 };
        if self.wait_quiet {
            self.quiet = if audible { 0 } else { self.quiet + pcm.len() };
            if self.quiet >= 9600 {
                self.wait_quiet = false;
                self.clear_take();
            }
            return;
        }
        if !self.recording {
            self.leading.extend(pcm.iter().copied());
            while self.leading.len() > 3200 {
                self.leading.pop_front();
            }
            self.loud = if audible { self.loud + pcm.len() } else { 0 };
            if self.loud >= 960 {
                self.pcm.extend(self.leading.drain(..));
                self.recording = true;
                self.message.clear();
            }
            return;
        }
        self.pcm.extend_from_slice(pcm);
        if audible {
            self.quiet = 0;
            self.loud += pcm.len();
        } else {
            self.quiet += pcm.len();
        }
        if self.quiet >= 10400 {
            self.pcm
                .truncate(self.pcm.len().saturating_sub(self.quiet - 1600));
            if self.loud >= 2880
                && acoustic::usable(&acoustic::features(&self.pcm))
                && !self.takes.contains(&self.pcm)
            {
                self.takes.push(std::mem::take(&mut self.pcm));
                self.message = "Captured. Pause, then repeat the phrase.".into();
            } else {
                self.message = "Too short, silent or identical. Try again.".into();
            }
            self.clear_take();
        } else if self.pcm.len() > LIMIT {
            self.message = "Too long. Pause and try a shorter phrase.".into();
            self.wait_quiet = true;
            self.clear_take();
        }
    }
}
#[derive(Default)]
pub enum Mode {
    #[default]
    Browse,
    Edit {
        draft: Entry,
        reply_field: bool,
    },
    Practice(Recorder),
    Remove,
    Confirm {
        at: Instant,
        reason: String,
    },
}
struct Refresh {
    reply: oneshot::Receiver<Result<Library, String>>,
    focus: String,
    receipt: String,
    started: Instant,
}

pub struct Lab {
    pub lib: Library,
    pub mode: Mode,
    pub cursor: usize,
    pub goal: usize,
    pub note: String,
    pub training: String,
    pub ready: bool,
    pub preview: String,
    pub confirmation_visible: bool,
    pub practice_visible: bool,
    pub outcome: String,
    pub location: String,
    work: Option<Refresh>,
    store: Option<Store>,
}
impl Default for Lab {
    fn default() -> Self {
        Self {
            lib: Library::builtin(),
            mode: Mode::Browse,
            cursor: 0,
            goal: 6,
            note: String::new(),
            training: String::new(),
            ready: false,
            preview: String::new(),
            confirmation_visible: false,
            practice_visible: false,
            outcome: String::new(),
            location: String::new(),
            work: None,
            store: None,
        }
    }
}
impl Lab {
    pub fn current(&self) -> &Entry {
        &self.lib.manifest.entries[self.cursor]
    }
    pub fn entries(&self) -> &[Entry] {
        &self.lib.manifest.entries
    }
    pub fn busy(&self) -> bool {
        self.work.is_some()
    }
    pub fn needs_audio(&self) -> bool {
        self.busy() || self.lib.sample_count != 0
    }
    pub fn modal(&self) -> bool {
        !matches!(self.mode, Mode::Browse)
    }
    pub fn open_store(&mut self) {
        match Store::configured() {
            Ok(s) => self.attach_store(s),
            Err(e) => self.note = e,
        }
    }
    pub(super) fn attach_store(&mut self, store: Store) {
        self.location = store.root().display().to_string();
        self.store = Some(store);
        self.update(Update::Load);
    }
    pub fn update(&mut self, update: Update) {
        if self.busy() {
            return;
        }
        let Some(store) = self.store.clone() else {
            self.note = "Practice storage unavailable for this session.".into();
            return;
        };
        let (focus, receipt) = match &update {
            Update::Edit(e) => (e.id.clone(), "Phrase saved".into()),
            Update::Record { label, takes } => {
                (label.clone(), format!("Saved {} takes", takes.len()))
            }
            Update::Remove(id) => (id.clone(), "Removed".into()),
            Update::Load | Update::Init => (self.current().id.clone(), "Loaded".into()),
        };
        let (tx, reply) = oneshot::channel();
        self.work = Some(Refresh {
            reply,
            focus,
            receipt,
            started: Instant::now(),
        });
        self.training = match &update {
            Update::Load | Update::Init => "Checking recordings and training…".into(),
            Update::Record { takes, .. } => format!("Saving {} takes and retraining…", takes.len()),
            _ => "Updating commands and retraining…".into(),
        };
        self.note.clear();
        self.outcome.clear();
        self.preview.clear();
        let expected = self.lib.manifest.clone();
        tokio::task::spawn_blocking(move || {
            let _ = tx.send(store.apply(&expected, update));
        });
    }
    pub fn tick(&mut self) {
        if let Mode::Confirm { at, .. } = &self.mode {
            if at.elapsed().as_secs() >= 30 {
                self.mode = Mode::Browse;
                self.note = "Confirmation expired.".into();
            }
        }
        let Some(mut refresh) = self.work.take() else {
            return;
        };
        let result = match refresh.reply.try_recv() {
            Ok(r) => r,
            Err(oneshot::error::TryRecvError::Empty) => {
                self.work = Some(refresh);
                return;
            }
            Err(_) => Err("Command worker stopped".into()),
        };
        self.preview.clear();
        match result {
            Ok(lib) => {
                // Publish the exact-phrase index and trained classifier together.
                self.training = format!(
                    "{}  ·  Model r{}  ·  {:.1} ms training  ·  {:.0} ms total",
                    refresh.receipt,
                    lib.manifest.revision,
                    lib.training_time.as_secs_f64() * 1000.,
                    refresh.started.elapsed().as_secs_f64() * 1000.,
                );
                self.lib = lib;
                self.cursor = self
                    .entries()
                    .iter()
                    .position(|e| e.id == refresh.focus)
                    .unwrap_or(0);
                self.ready = true;
                self.note = if self.current().clips.len() >= 5
                    && !self.lib.classifier.contains(&self.current().id)
                {
                    "Takes saved. The pattern is inconsistent. Practice again before audio matching.".into()
                } else {
                    "Ready. Press t to practice or i to test a typed question.".into()
                };
            }
            Err(e) => {
                // Never leave a removed voice binding active after a failed reload.
                self.lib = Library::builtin();
                self.ready = false;
                self.cursor = 0;
                self.training.clear();
                self.note = format!("{e} Press r to reload.");
            }
        }
    }
    pub fn edit(&mut self, existing: bool) {
        let mut draft = self.current().clone();
        if !existing || !draft.personal() {
            draft.id = format!("user.{}", uuid::Uuid::new_v4());
        }
        draft.clips.clear();
        if !existing {
            draft.label.clear();
            draft.reply.clear();
        }
        self.mode = Mode::Edit {
            draft,
            reply_field: false,
        };
        self.note.clear();
    }
    pub fn cycle(draft: &mut Entry, delta: isize) {
        let ids: Vec<_> = super::specs().map(|s| s.id).chain([REPLY]).collect();
        let i = ids.iter().position(|s| *s == draft.action).unwrap_or(0);
        draft.action = ids[(i as isize + delta).rem_euclid(ids.len() as isize) as usize].into();
        draft.reply.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stream_while_loading_and_drop_stale_labels_after_a_failed_reload() {
        let (tx, rx) = oneshot::channel();
        let mut lab = Lab {
            work: Some(Refresh {
                reply: rx,
                focus: String::new(),
                receipt: "Loaded".into(),
                started: Instant::now(),
            }),
            ..Default::default()
        };
        assert!(lab.needs_audio());
        lab.ready = true;
        lab.cursor = 42;
        assert!(tx.send(Err("Disconnected".into())).is_ok());
        lab.tick();
        assert!(!lab.needs_audio());
        assert!(!lab.ready);
        assert_eq!(lab.current().id, super::super::AUDIT);
    }
}
