//! Owner-only drafting. Private text never becomes a command, policy or a model instruction.
//! Only a reviewed set of style rules is compiled. The pointer binds both documents.
use super::*;
use std::{fs, io::Write, path::PathBuf, time::Instant};

#[derive(Clone, Copy, PartialEq, Serialize, Deserialize)]
enum Doc {
    Personality,
    Mission,
}
impl Doc {
    fn file(self) -> &'static str {
        match self {
            Self::Personality => "personality.md",
            Self::Mission => "mission.md",
        }
    }
}
#[derive(Default, Serialize, Deserialize, Clone)]
struct Pair {
    personality: String,
    mission: String,
    previous: Option<String>,
    changed: Option<Doc>,
    operation: String,
}
impl Pair {
    fn text(&self, doc: Doc) -> &str {
        match doc {
            Doc::Personality => &self.personality,
            Doc::Mission => &self.mission,
        }
    }
    fn set(&mut self, doc: Doc, s: String) {
        match doc {
            Doc::Personality => self.personality = s,
            Doc::Mission => self.mission = s,
        }
    }
    fn digest(&self) -> Result<String, String> {
        Ok(isr_core::sha256_hex(
            &serde_json::to_vec(self).map_err(|e| e.to_string())?,
        ))
    }
    fn compiled(&self) -> Vec<String> {
        let style = self.personality.to_lowercase();
        let goals = self.mission.to_lowercase();
        let mut rules = Vec::new();
        for (test, rule) in [
            (
                style.contains("blocker first") || style.contains("lead with the blocker"),
                "Lead with the most consequential blocker.",
            ),
            (
                style.contains("no jokes") || style.contains("don't joke"),
                "Omit humor during incidents.",
            ),
            (
                style.contains("two sentences"),
                "Use two sentences unless essential qualifiers require more.",
            ),
            (
                goals.contains("verified delivery") || goals.contains("tested work"),
                "Prioritize verified delivery.",
            ),
            (
                goals.contains("decisions only i can make"),
                "Highlight decisions requiring the owner.",
            ),
        ] {
            if test {
                rules.push(rule.into());
            }
        }
        rules
    }
}

#[derive(Serialize, Deserialize)]
struct PersistedDraft {
    doc: Doc,
    base: String,
    notes: Vec<String>,
    mirrors: [Option<String>; 2],
}

struct Draft {
    doc: Doc,
    base: String,
    notes: Vec<String>,
    reviewed: Option<Instant>,
    mirrors: [Option<String>; 2],
}
pub(super) struct Editor {
    nonce: String,
    root: PathBuf,
    pair: Pair,
    draft: Option<Draft>,
}
fn read_optional(p: &Path) -> Result<Option<String>, String> {
    match fs::read_to_string(p) {
        Ok(s) => Ok(Some(s)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e.to_string()),
    }
}
fn atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let tmp = path.with_extension(Uuid::new_v4().to_string());
    let mut opts = fs::OpenOptions::new();
    opts.create_new(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut f = opts.open(&tmp)?;
    f.write_all(bytes)?;
    f.sync_all()?;
    fs::rename(tmp, path)?;
    #[cfg(unix)]
    if let Some(p) = path.parent() {
        fs::File::open(p)?.sync_all()?;
    }
    Ok(())
}
impl Editor {
    pub(super) fn rules(&self) -> Vec<String> {
        self.pair.compiled()
    }
    pub(super) fn load(data: &Path) -> Result<Self, String> {
        let root = data.join("profiles/owner");
        let mut this = Self {
            root,
            pair: Pair::default(),
            draft: None,
            nonce: Uuid::new_v4().to_string(),
        };
        if let Some(hash) = this.current()? {
            this.pair = this.revision(&hash)?;
        }
        if let Some(raw) = read_optional(&this.root.join("draft.json"))? {
            if let Ok(saved) = serde_json::from_str::<PersistedDraft>(&raw) {
                if saved.base == this.pair.digest()? {
                    this.draft = Some(Draft {
                        doc: saved.doc,
                        base: saved.base,
                        notes: saved.notes,
                        reviewed: None,
                        mirrors: saved.mirrors,
                    });
                }
            }
        }
        Ok(this)
    }
    fn save_draft_file(&self) {
        let path = self.root.join("draft.json");
        match &self.draft {
            Some(d) => {
                let _ = fs::create_dir_all(&self.root);
                let persisted = PersistedDraft {
                    doc: d.doc,
                    base: d.base.clone(),
                    notes: d.notes.clone(),
                    mirrors: d.mirrors.clone(),
                };
                if let Ok(bytes) = serde_json::to_vec(&persisted) {
                    let _ = atomic(&path, &bytes);
                }
            }
            None => {
                let _ = fs::remove_file(path);
            }
        }
    }
    fn current(&self) -> Result<Option<String>, String> {
        read_optional(&self.root.join("current.json"))?
            .map(|s| serde_json::from_str(&s).map_err(|e| e.to_string()))
            .transpose()
    }
    fn revision(&self, hash: &str) -> Result<Pair, String> {
        if hash.len() != 64 || !hash.bytes().all(|c| c.is_ascii_hexdigit()) {
            return Err("invalid profile pointer".into());
        }
        let d = self.root.join("revisions").join(hash);
        let pair: Pair =
            serde_json::from_slice(&fs::read(d.join("pair.json")).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;
        if pair.digest()? != hash {
            return Err("profile hash mismatch".into());
        }
        for doc in [Doc::Personality, Doc::Mission] {
            if read_optional(&d.join(doc.file()))?.as_deref() != Some(pair.text(doc)) {
                return Err("incomplete profile".into());
            }
        }
        Ok(pair)
    }
    fn mirrors(&self) -> Result<[Option<String>; 2], String> {
        Ok([
            read_optional(&self.root.join("personality.md"))?,
            read_optional(&self.root.join("mission.md"))?,
        ])
    }
    fn stage(&self, pair: &Pair) -> Result<String, String> {
        let hash = pair.digest()?;
        let root = self.root.join("revisions");
        fs::create_dir_all(&root).map_err(|e| e.to_string())?;
        let path = root.join(&hash);
        if path.exists() {
            self.revision(&hash)?;
            return Ok(hash);
        }
        let tmp = root.join(Uuid::new_v4().to_string());
        fs::create_dir(&tmp).map_err(|e| e.to_string())?;
        for doc in [Doc::Personality, Doc::Mission] {
            atomic(&tmp.join(doc.file()), pair.text(doc).as_bytes()).map_err(|e| e.to_string())?;
        }
        atomic(
            &tmp.join("pair.json"),
            &serde_json::to_vec(pair).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        fs::rename(tmp, path).map_err(|e| e.to_string())?;
        #[cfg(unix)]
        fs::File::open(root)
            .and_then(|f| f.sync_all())
            .map_err(|e| e.to_string())?;
        Ok(hash)
    }
    fn commit(
        &mut self,
        doc: Doc,
        text: String,
        base: &str,
        mirrors: [Option<String>; 2],
    ) -> Result<String, String> {
        let old = self.stage(&self.pair)?;
        let mut pair = self.pair.clone();
        pair.set(doc, text);
        pair.changed = Some(doc);
        pair.previous = Some(old.clone());
        pair.operation = Uuid::new_v4().to_string();
        let hash = self.stage(&pair)?;
        if self.current()?.unwrap_or(Pair::default().digest()?) != base
            || base != old
            || self.mirrors()? != mirrors
        {
            return Err("Profile changed. Draft retained for review.".into());
        }
        atomic(
            &self.root.join("current.json"),
            &serde_json::to_vec(&hash).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        self.pair = pair;
        self.draft = None;
        self.save_draft_file();
        for (d, original) in [Doc::Personality, Doc::Mission].into_iter().zip(mirrors) {
            let path = self.root.join(d.file());
            if read_optional(&path) != Ok(original)
                || atomic(&path, self.pair.text(d).as_bytes()).is_err()
            {
                return Ok("Saved. Text copy needs sync.".into());
            }
        }
        Ok(format!("{} saved.", doc.file().trim_end_matches(".md")))
    }
    pub(super) fn pause(&mut self) {
        self.nonce = Uuid::new_v4().to_string();
        if let Some(d) = self.draft.as_mut() {
            d.reviewed = None;
        }
        self.save_draft_file();
    }

    fn handle(&mut self, text: &str, final_key: bool) -> Result<Option<String>, String> {
        self.nonce = Uuid::new_v4().to_string();

        let q = text.trim().trim_end_matches(['.', '!', '?']).to_lowercase();
        let doc = match q.as_str() {
            "edit personality" | "update personality" | "edit style" => Some(Doc::Personality),
            "edit mission" | "update purpose" | "edit purpose" | "update mission" => {
                Some(Doc::Mission)
            }
            _ => None,
        };
        if matches!(
            q.as_str(),
            "stop" | "quiet" | "hold on" | "private mode" | "mute" | "hands off"
        ) {
            return Ok(None);
        }
        if self.draft.is_none() {
            if let Some(doc) = doc {
                let mirrors = self.mirrors()?;
                self.check_external(&mirrors)?;
                self.draft = Some(Draft {
                    doc,
                    base: self.pair.digest()?,
                    notes: Vec::new(),
                    reviewed: None,
                    mirrors,
                });
                self.save_draft_file();
                return Ok(Some(format!(
                    "Editing {}. What should change?",
                    doc.file().trim_end_matches(".md")
                )));
            }
            if q == "restore previous" || q == "undo profile" || q == "undo that" {
                if !final_key {
                    return Ok(Some("Use the local keyboard to restore a profile.".into()));
                }
                let mirrors = self.mirrors()?;
                self.check_external(&mirrors)?;
                let doc = self.pair.changed.ok_or("No previous edit.")?;
                let old = self.revision(
                    self.pair
                        .previous
                        .as_deref()
                        .ok_or("No previous version.")?,
                )?;
                return self
                    .commit(
                        doc,
                        old.text(doc).to_string(),
                        &self.pair.digest()?,
                        mirrors,
                    )
                    .map(Some);
            }
            return Ok(matches!(
                q.as_str(),
                "save" | "save changes" | "discard" | "differences" | "try it"
            )
            .then(|| "No active draft.".into()));
        }
        let draft = self.draft.as_mut().ok_or("missing draft")?;
        let doc = draft.doc;
        let review = draft.reviewed.is_some();
        let mut preview = self.pair.clone();
        let next = format!("{}{}", self.pair.text(doc), draft.notes.concat());
        preview.set(doc, next.clone());
        let effects: Vec<_> = preview
            .compiled()
            .into_iter()
            .filter(|r| !self.pair.compiled().contains(r))
            .collect();
        let answer = match q.as_str() {
            "cancel" => "Draft retained. Type discard or keep editing.".into(),
            "discard" if final_key => {
                self.draft = None;
                self.save_draft_file();
                "Draft discarded.".into()
            }
            "save" | "save changes" if review && final_key => {
                if draft.reviewed.is_none_or(|t| t.elapsed().as_secs() >= 120) {
                    return Err("Preview expired. Review changes again.".into());
                }
                let base = draft.base.clone();
                let mirrors = draft.mirrors.clone();
                return self.commit(doc, next, &base, mirrors).map(Some);
            }
            "save" | "save changes" if review => {
                "Use the local keyboard to save the reviewed draft.".into()
            }
            "save" | "save changes" | "review changes" | "finish editing" | "differences"
            | "read changes" => {
                if draft.notes.is_empty() {
                    return Ok(Some("No changes yet.".into()));
                }
                draft.reviewed = Some(Instant::now());
                format!(
                    "{} Type save to commit.",
                    if effects.is_empty() {
                        "Note only. No behavioral change.".into()
                    } else {
                        effects.join(" ")
                    }
                )
            }
            "try it" if review => {
                if preview.compiled().iter().any(|r| r.contains("blocker")) {
                    "Preview. Review holds delivery. CI passed.".into()
                } else {
                    "Preview. CI passed. Review holds delivery.".into()
                }
            }
            "keep editing" => {
                draft.reviewed = None;
                "Listening for changes.".into()
            }
            "undo sentence" | "undo edit" => {
                draft.notes.pop();
                draft.reviewed = None;
                self.save_draft_file();
                "Last draft edit removed.".into()
            }
            _ if review => "Review is open. Say keep editing or use the local keyboard.".into(),
            _ if !final_key => "Confirm dictation on the local keyboard.".into(),
            _ => {
                if next.len() + text.len() + 1 > 16384 || text.contains(char::is_control) {
                    return Err("Invalid or oversized edit.".into());
                }
                isr_core::check_charter(text)?;
                draft.notes.push(format!("{text}\n"));
                self.save_draft_file();
                "Draft updated. Say review changes.".into()
            }
        };
        Ok(Some(answer))
    }
    fn check_external(&self, mirrors: &[Option<String>; 2]) -> Result<(), String> {
        for (doc, mirror) in [Doc::Personality, Doc::Mission].into_iter().zip(mirrors) {
            if mirror.as_ref().is_some_and(|s| s != self.pair.text(doc)) {
                return Err("External edit detected. Resolve before saving.".into());
            }
        }
        Ok(())
    }
}
impl RuntimeHandle {
    pub fn owner_edit(&self, text: &str, typed: bool) -> Result<Option<String>, String> {
        let mut editor = self.editor.lock().map_err(|_| "editor lock")?;
        if self.is_private_mode()? || self.is_safety_read_only()? {
            return Ok(Some("Editor paused.".into()));
        }
        let response = editor.handle(text, typed)?;
        if response.is_some() {
            let (doc_id, phase, draft_rev, idea_count, op_count, new_hash) = {
                let mut g = self.state.lock().map_err(|_| "runtime lock")?;
                g.profile_rules = editor.pair.compiled();
                let new_hash = editor.pair.digest()?;
                if let Some(d) = &editor.draft {
                    let kind = match d.doc {
                        Doc::Personality => isr_core::DocKind::Personality,
                        Doc::Mission => isr_core::DocKind::Mission,
                    };
                    let patch = isr_core::compile_doc_patch(
                        kind,
                        &d.base,
                        editor.pair.text(d.doc),
                        &d.notes,
                    );
                    (
                        d.doc.file().to_owned(),
                        if d.reviewed.is_some() {
                            "reviewing".to_owned()
                        } else {
                            "dictating".to_owned()
                        },
                        editor.nonce.clone(),
                        patch.ideas.len(),
                        patch.ops.len(),
                        new_hash,
                    )
                } else {
                    (
                        editor
                            .pair
                            .changed
                            .map(|d| d.file().to_owned())
                            .unwrap_or_else(|| "profile".into()),
                        "idle".to_owned(),
                        editor.nonce.clone(),
                        0,
                        0,
                        new_hash,
                    )
                }
            };
            drop(editor);
            let (sid, cid, gen) = self.current_ids()?;
            let _ = self.tape.append(
                sid,
                cid,
                None,
                gen,
                new_trace_id(),
                "isr-editor",
                TapePayload::DocSessionEvent {
                    kind_tag: "owner_edit".into(),
                    doc_id,
                    session_id: new_hash,
                    phase,
                    draft_rev,
                    idea_count,
                    op_count,
                },
            );
        }
        Ok(response)
    }

    /// Return the current compiled `isr.doc_patch/v1` for any active owner draft.
    pub fn editor_patch(&self) -> Option<isr_core::DocPatch> {
        let editor = self.editor.lock().ok()?;
        if self.is_private_mode() != Ok(false) || self.is_safety_read_only() != Ok(false) {
            return None;
        }
        let d = editor.draft.as_ref()?;
        let kind = match d.doc {
            Doc::Personality => isr_core::DocKind::Personality,
            Doc::Mission => isr_core::DocKind::Mission,
        };
        Some(isr_core::compile_doc_patch(
            kind,
            &editor.nonce,
            editor.pair.text(d.doc),
            &d.notes,
        ))
    }

    /// Return the canonical `isr.surface/v1` panel for the active owner draft.
    pub fn editor_surface_panel(&self) -> Option<isr_core::SurfacePanel> {
        let editor = self.editor.lock().ok()?;
        if self.is_private_mode() != Ok(false) || self.is_safety_read_only() != Ok(false) {
            return None;
        }
        let d = editor.draft.as_ref()?;
        let kind = match d.doc {
            Doc::Personality => isr_core::DocKind::Personality,
            Doc::Mission => isr_core::DocKind::Mission,
        };
        let patch =
            isr_core::compile_doc_patch(kind, &editor.nonce, editor.pair.text(d.doc), &d.notes);
        let before = "CI passed. Review holds delivery.";
        let after = if patch.ops.iter().any(
            |op| matches!(op, isr_core::DocPatchOp::AddRule { rule } if rule.contains("blocker")),
        ) {
            "Review holds delivery. CI passed."
        } else {
            before
        };
        Some(isr_core::SurfacePanel::doc_edit(
            format!("doc_edit_{}", kind.label()),
            &patch,
            d.reviewed.is_some(),
            d.reviewed.is_some().then_some(before),
            d.reviewed.is_some().then_some(after),
        ))
    }
    pub fn profile_revision(&self) -> Result<String, String> {
        self.editor
            .lock()
            .map_err(|_| "editor lock".to_owned())?
            .pair
            .digest()
    }
}

#[derive(Clone, Debug)]
pub struct EditorView {
    pub nonce: String,
    pub document: String,
    pub revision: String,
    pub current: String,
    pub additions: String,
    pub review: bool,
}
impl RuntimeHandle {
    pub fn editor_view(&self) -> Option<EditorView> {
        let editor = self.editor.lock().ok()?;
        if self.is_private_mode() != Ok(false) || self.is_safety_read_only() != Ok(false) {
            return None;
        }
        let draft = editor.draft.as_ref()?;
        Some(EditorView {
            nonce: editor.nonce.clone(),
            document: draft.doc.file().into(),
            revision: draft.base[..10].into(),
            current: editor.pair.text(draft.doc).into(),
            additions: draft.notes.concat(),
            review: draft.reviewed.is_some(),
        })
    }
    pub fn is_editor_input(&self, text: &str) -> bool {
        self.editor
            .lock()
            .map(|e| e.draft.is_some())
            .unwrap_or(true)
            || matches!(
                text.trim()
                    .trim_end_matches(['.', '!', '?'])
                    .to_lowercase()
                    .as_str(),
                "edit personality"
                    | "update personality"
                    | "edit style"
                    | "edit mission"
                    | "update purpose"
                    | "edit purpose"
                    | "update mission"
                    | "save"
                    | "save changes"
                    | "discard"
                    | "differences"
                    | "try it"
                    | "restore previous"
                    | "undo profile"
            )
    }
    pub fn suspend_editor(&self) {
        if let Ok(mut editor) = self.editor.lock() {
            editor.pause();
        }
    }
    // Voice can supply a clause after live and committed text agree. It cannot save or discard.
    pub fn confirmed_dictation(&self, nonce: &str, text: &str) -> Result<Option<String>, String> {
        let mut editor = self.editor.lock().map_err(|_| "editor lock")?;
        if self.is_private_mode()? || self.is_safety_read_only()? {
            return Err("Editor paused.".into());
        }
        if editor.nonce != nonce || editor.draft.is_none() {
            return Err("No active editor.".into());
        }
        let command = text.trim().trim_end_matches(['.', '!', '?']).to_lowercase();
        if matches!(
            command.as_str(),
            "save" | "save changes" | "discard" | "restore previous" | "undo profile"
        ) {
            return editor.handle(text, false);
        }
        editor.handle(text, true)
    }
}

impl RuntimeHandle {
    /// Only available to an independently authenticated owner surface. Every event
    /// consumes the previous revision token, including discard and reopen.
    pub fn editor_request(
        &self,
        revision: Option<&str>,
        text: Option<&str>,
    ) -> Result<Value, String> {
        let mut editor = self.editor.lock().map_err(|_| "editor lock")?;
        if self.is_private_mode()? || self.is_safety_read_only()? {
            return Err("Editor paused.".into());
        }
        let reply = if let Some(input) = text {
            if revision != Some(editor.nonce.as_str()) {
                return Err("Editor conflict. Refresh the draft.".into());
            }
            if input.trim().is_empty() || input.len() > 16384 {
                return Err("Invalid edit.".into());
            }
            let msg = editor
                .handle(input, true)?
                .ok_or("Unsupported editor request.")?;
            self.state.lock().map_err(|_| "runtime lock")?.profile_rules = editor.rules();
            Some(msg)
        } else {
            None
        };
        let draft = editor.draft.as_ref();
        Ok(json!({
            "revision":editor.nonce,
            "document":draft.map(|d|d.doc.file()),
            "current":draft.map(|d|editor.pair.text(d.doc)).unwrap_or_default(),
            "additions":draft.map(|d|d.notes.concat()).unwrap_or_default(),
            "review":draft.is_some_and(|d|d.reviewed.is_some()),
            "reply":reply
        }))
    }
}

impl Editor {
    pub(super) fn binding(
        &self,
        persona: &PersonaConfig,
        instant_table_sha256: Option<String>,
    ) -> Result<TapePayload, String> {
        let bytes =
            serde_json::to_vec(&(persona, &self.pair.personality)).map_err(|e| e.to_string())?;
        Ok(TapePayload::ProfileBound {
            persona_sha256: isr_core::sha256_hex(&bytes),
            mission_sha256: isr_core::sha256_hex(self.pair.mission.as_bytes()),
            instant_table_sha256,
        })
    }
}
impl RuntimeHandle {
    pub fn profile_binding(&self) -> Result<TapePayload, String> {
        let editor = self.editor.lock().map_err(|_| "editor lock")?;
        let state = self.state.lock().map_err(|_| "runtime lock")?;
        editor.binding(&state.persona, Some(state.cards.digest_sha256()))
    }
}
