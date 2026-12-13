//! External calls require a pinned tool. A mutation additionally requires a live
//! versioned offer, a real utterance and a single-use decision from the local owner UI.
use super::*;
use isr_core::{sha256_hex, SideEffectClass};

pub struct Dispatch {
    tool: String,
    args: Value,
    operation: String,
    card_sha256: String,
    turn: String,
}
/// A recovery handle exposes only the read. The original effect cannot be sent again.
pub struct PendingReceipt {
    original: Dispatch,
    read: Dispatch,
}

impl PendingReceipt {
    pub fn lookup(&self) -> &Dispatch {
        &self.read
    }

    pub fn can_lookup(&self, rt: &RuntimeHandle) -> Result<bool, String> {
        if rt.tape.is_tombstoned(&self.original.turn)?
            || rt.tape.gateway_resolved(self.original.operation())?
        {
            return Ok(false);
        }
        let state = rt.state.lock().map_err(|_| "runtime poisoned")?;
        Ok(!state.private_mode
            && self.original.still_pinned(&state.tools)
            && self.read.still_pinned(&state.tools)
            && state
                .tools
                .get(self.read.tool())
                .is_some_and(|s| s.card.side_effect == SideEffectClass::Read))
    }

    pub fn record_lookup(
        self,
        rt: &RuntimeHandle,
        receipt: Result<Value, String>,
        ms: f64,
    ) -> Result<bool, String> {
        if !self.can_lookup(rt)? {
            return Ok(false);
        }
        let result = receipt.and_then(|v| self.original.validate_receipt(&v).map(|()| v));
        rt.record_plugin_result(self.read, &result, ms)?;
        if result.is_err() {
            return Ok(false);
        }
        rt.record_plugin_result(self.original, &result, ms)?;
        Ok(true)
    }
    pub fn finish(self, rt: &RuntimeHandle, receipt: &Value, ms: f64) -> Result<(), String> {
        if self.record_lookup(rt, Ok(receipt.clone()), ms)? {
            Ok(())
        } else {
            Err("operation remains unresolved".into())
        }
    }
}

impl Dispatch {
    fn still_pinned(&self, tools: &isr_tools::ToolRegistry) -> bool {
        tools.is_pin_valid(&self.tool)
            && tools
                .get(&self.tool)
                .is_some_and(|spec| spec.definition_sha256() == self.card_sha256)
    }

    pub fn tool(&self) -> &str {
        &self.tool
    }
    pub fn arguments(&self) -> &Value {
        &self.args
    }
    pub fn recovery_request(&self, rt: &RuntimeHandle) -> Result<Dispatch, String> {
        {
            let state = rt.state.lock().map_err(|_| "runtime poisoned")?;
            if !self.still_pinned(&state.tools) || state.private_mode {
                return Err("operation authority changed".into());
            }
        }
        if rt.tape.is_tombstoned(&self.turn)? || rt.tape.gateway_resolved(&self.operation)? {
            return Err("operation erased or already resolved".into());
        }
        let source = self.tool.split_once('.').ok_or("missing namespace")?.0;
        if self.operation.len() != 64 || !matches!(source, "admiralty" | "jeryu") {
            return Err("no recoverable effect".into());
        }
        if source == "admiralty" && self.args["command_id"] == self.operation {
            return rt.request_plugin(
                "admiralty.command_lookup",
                json!({"command_id":self.operation}),
                &self.turn,
            );
        }
        if source != "jeryu" || self.args["operation_id"] != self.operation {
            return Err("no mutation".into());
        }
        rt.request_plugin(
            &format!("{source}.operation_get"),
            json!({"operation_id":self.operation}),
            &self.turn,
        )
    }
    pub fn validate_receipt(&self, receipt: &Value) -> Result<(), String> {
        if self.tool.starts_with("admiralty.") {
            if receipt["command_id"] == self.operation
                && receipt["schema_version"] == 1
                && receipt["request_digest"]
                    .as_str()
                    .and_then(|s| s.strip_prefix("sha256:"))
                    .is_some_and(|s| {
                        s.len() == 64 && s.bytes().all(|b| matches!(b,b'0'..=b'9'|b'a'..=b'f'))
                    })
                && receipt["event_seq"]
                    .as_str()
                    .is_some_and(|s| isr_core::feed::sequence(s).is_ok())
                && self.matches_admiralty_detail(receipt)
            {
                return Ok(());
            }
            return Err("unknown Admiralty command outcome".into());
        }
        if receipt["operation_id"] != self.operation
            || receipt["subject_digest"] != self.args["subject_digest"]
            || !matches!(
                receipt["status"].as_str(),
                Some("succeeded" | "failed" | "rejected")
            )
        {
            return Err("operation outcome unknown: receipt absent, pending or mismatched".into());
        }
        Ok(())
    }

    // The owner hashes the internal command. Bind the returned evidence to
    // our approved arguments, including on lookup where observed_state is null.
    fn matches_admiralty_detail(&self, receipt: &Value) -> bool {
        let detail = &receipt["detail"];
        let order = &detail["order_id"];
        if !order.as_str().is_some_and(|id| !id.trim().is_empty())
            || (!receipt["observed_state"].is_null()
                && receipt["observed_state"] != detail["state"])
            || receipt.get("order_id").is_some_and(|id| id != order)
            || receipt
                .get("status")
                .is_some_and(|status| status != "succeeded")
        {
            return false;
        }
        match self.tool.as_str() {
            "admiralty.order_approve" => {
                let next = self.args["expected_revision"]
                    .as_str()
                    .and_then(|s| isr_core::feed::sequence(s).ok())
                    .and_then(|n| n.checked_add(1));
                order == &self.args["order_id"]
                    && detail["state"] == "running"
                    && detail["plan_revision"].as_u64().is_some_and(|n| n > 0)
                    && detail["plan_revision"] == self.args["plan_revision"]
                    && next.is_some_and(|n| {
                        detail["revision"]
                            .as_str()
                            .and_then(|s| isr_core::feed::sequence(s).ok())
                            == Some(n)
                    })
            }
            "admiralty.order_create_from_text" => {
                let spec = &detail["spec"];
                detail["state"] == "draft"
                    && &spec["order_id"] == order
                    && spec["approval"]["mode"] == "review"
                    && receipt
                        .get("approval")
                        .is_none_or(|a| a["mode"] == "review")
                    && self.args["title"]
                        .as_str()
                        .is_some_and(|s| spec["title"] == s.trim())
                    && spec["request_text"] == self.args["request_text"]
                    && spec["targets"].as_array().is_some_and(|targets| {
                        targets.len() == 1 && targets[0]["project_id"] == self.args["project_id"]
                    })
            }
            _ => false,
        }
    }

    pub fn operation(&self) -> &str {
        &self.operation
    }
}

impl RuntimeState {
    pub(super) fn expire_plugin_approvals(&mut self) {
        let earliest = Utc::now() - Duration::seconds(60);
        self.pending_approvals
            .retain(|id, a| !id.starts_with("plugin_") || a.created_at >= earliest);
    }

    pub(super) fn reserve_approval(&mut self) -> Result<(), String> {
        self.expire_plugin_approvals();
        if self.pending_approvals.len() >= 32 {
            return Err("Approval queue full. Resolve a pending action first.".into());
        }
        Ok(())
    }
}

impl RuntimeHandle {
    /// Restart never resends mutations. Recheck the original catalog pin and
    /// apply current policy to a separate read on the same server.
    pub fn pending_receipts(&self) -> Result<Vec<PendingReceipt>, String> {
        let mut requests = Vec::new();
        for event in self.tape.unresolved_plugin_calls()? {
            let TapePayload::ToolCall {
                operation_id,
                tool_name,
                args,
                card_sha256,
                ..
            } = event.payload
            else {
                continue;
            };
            let Some(turn) = event.turn_id else { continue };
            if self.tape.is_tombstoned(&turn)? {
                continue;
            }
            {
                let state = self.state.lock().map_err(|_| "runtime poisoned")?;
                let Some(spec) = state.tools.get(&tool_name) else {
                    continue;
                };
                if state.private_mode
                    || !state.tools.is_pin_valid(&tool_name)
                    || spec.definition_sha256() != card_sha256
                    || spec.card.side_effect == SideEffectClass::Read
                    || !state.dispatched.contains(&operation_id)
                {
                    continue;
                }
            }
            let original = Dispatch {
                card_sha256,
                tool: tool_name,
                args,
                operation: operation_id,
                turn,
            };
            if let Ok(read) = original.recovery_request(self) {
                requests.push(PendingReceipt { original, read });
            }
        }
        Ok(requests)
    }

    pub fn request_plugin(&self, name: &str, args: Value, turn: &str) -> Result<Dispatch, String> {
        self.check_plugin(name, args, turn, None)
    }
    pub fn confirm_plugin_from_tui(&self, id: &str) -> Result<Dispatch, String> {
        let request = {
            let mut state = self.state.lock().map_err(|_| "runtime poisoned")?;
            state
                .pending_approvals
                .remove(id)
                .ok_or("approval absent or consumed")?
        };
        if !id.starts_with("plugin_") || Utc::now() - request.created_at > Duration::seconds(60) {
            return Err("invalid or expired approval".into());
        }
        let digest = request.args["subject_digest"]
            .as_str()
            .ok_or("missing approval digest")?
            .to_owned();
        self.check_plugin(
            &request.tool_name,
            request.args,
            request.turn_id.as_deref().ok_or("missing turn")?,
            Some(&digest),
        )
    }
    fn check_plugin(
        &self,
        name: &str,
        mut args: Value,
        turn: &str,
        approved: Option<&str>,
    ) -> Result<Dispatch, String> {
        let mut g = self.state.lock().map_err(|_| "runtime poisoned")?;
        let spec = g.tools.get(name).cloned().ok_or("unknown plugin")?;
        let source = spec.server.strip_prefix("mcp:").ok_or("not a plugin")?;
        if !g.tools.is_pin_valid(name) || g.private_mode {
            return Err("untrusted plugin or private session".into());
        }
        if name.split_once('.').map(|p| p.0) != Some(source) {
            return Err("plugin namespace mismatch".into());
        }
        let write = spec.card.side_effect != SideEffectClass::Read;
        let heard = self
            .tape
            .query_events(&TapeQuery {
                turn_id: Some(turn.into()),
                lane: Some(isr_core::TapeLane::Heard),
                ..Default::default()
            })?
            .into_iter()
            .rev()
            .find(|e| {
                matches!(
                    e.payload,
                    TapePayload::InputTyped { .. } | TapePayload::AsrEndpoint { .. }
                )
            })
            .and_then(|e| match e.payload {
                TapePayload::InputTyped { text } => Some((e.seq, "isr-typed", text)),
                TapePayload::AsrEndpoint { raw_live_text, .. } => {
                    Some((e.seq, "isr-voice", raw_live_text))
                }
                _ => None,
            })
            .filter(|(_, _, text)| !matches!(text.trim(), "" | "[private]" | "[redacted]"));
        let citation = heard.as_ref().map(|(seq, _, _)| *seq);
        if write {
            if g.safety_read_only
                || !matches!(
                    name,
                    "admiralty.order_create_from_text"
                        | "admiralty.order_approve"
                        | "jeryu.review"
                        | "jeryu.pr_review"
                )
            {
                return Err("write locked or action outside owner policy".into());
            }
            let digest = if name == "admiralty.order_create_from_text" {
                let (_, _, text) = heard.as_ref().ok_or("missing request")?;
                let draft = g.hub.draft(text)?;
                if approved.is_some()
                    && (args["project_id"] != draft["project_id"]
                        || args["request_text"] != draft["request_text"])
                {
                    return Err("draft changed".into());
                }
                args = draft;
                sha256_hex(args.to_string().as_bytes())
            } else {
                g.hub.offer(&g.world, source, name, &args)?
            };
            if approved.is_some_and(|d| d != digest) {
                return Err("offered subject changed".into());
            }
            args["subject_digest"] = json!(digest);
        }
        let decision = evaluate_policy(&PolicyInput {
            spec: &spec,
            args: &args,
            tainted: true,
            cited_utterance_seq: citation,
            owner_channel_approved: approved.is_some(),
            asr_confidence: None,
            safety_read_only: g.safety_read_only,
        });
        match decision {
            PolicyDecision::Deny { reason } => return Err(reason),
            PolicyDecision::ConfirmReadback { .. }
            | PolicyDecision::RequireSecondChannel { .. } => {
                let id = format!("plugin_{}", Uuid::new_v4().simple());
                let reason =
                    format!("Confirm {name} for this exact revision in the owner console.");
                g.reserve_approval()?;
                g.pending_approvals.insert(
                    id.clone(),
                    PendingApproval {
                        id,
                        tool_name: name.into(),
                        speakable: spec.card.speakable.clone(),
                        args,
                        reason: reason.clone(),
                        requires_second_channel: true,
                        created_at: Utc::now(),
                        turn_id: Some(turn.into()),
                    },
                );
                return Err(reason);
            }
            _ => {}
        }
        let operation = if write {
            let id = sha256_hex(format!("{name}:{args}").as_bytes());
            if g.dispatched.contains(&id) {
                return Err(format!(
                    "operation {id} already dispatched; check its receipt"
                ));
            }
            if source == "admiralty" {
                let (seq, channel, text) = heard.ok_or("no input")?;
                let subject = args
                    .as_object_mut()
                    .and_then(|map| map.remove("subject_digest"))
                    .ok_or("no approved digest")?;
                args["command_id"] = json!(id);
                args["origin"] = json!({"channel":channel,"reference":format!("tape:{seq}"),"sha256":sha256_hex(text.as_bytes()),"subject_digest":subject});
            } else {
                args["operation_id"] = json!(id);
                args["origin"] = json!({"source":"isr","turn_id":turn});
            }
            id
        } else {
            Uuid::new_v4().to_string()
        };
        self.tape.append(
            g.session_id.clone(),
            g.conversation_id.clone(),
            Some(turn.into()),
            g.generation_id,
            new_trace_id(),
            "isr-gateway",
            TapePayload::ToolCall {
                call_id: operation.clone(),
                operation_id: operation.clone(),
                tool_name: name.into(),
                args: args.clone(),
                codec: "mcp".into(),
                card_sha256: spec.definition_sha256(),
                tainted: true,
                cited_utterance_seq: citation,
            },
        )?;
        if write {
            g.dispatched.insert(operation.clone());
        }
        Ok(Dispatch {
            tool: name.into(),
            card_sha256: spec.definition_sha256(),
            args,
            operation,
            turn: turn.into(),
        })
    }
    pub fn record_plugin_result(
        &self,
        dispatch: Dispatch,
        result: &Result<Value, String>,
        ms: f64,
    ) -> Result<(), String> {
        if dispatch.operation.len() == 64 {
            if let Ok(receipt) = result {
                dispatch.validate_receipt(receipt)?;
            }
        }
        let text = match result {
            Ok(v) => v.to_string(),
            Err(e) => e.clone(),
        };
        let blob = self.tape.put_blob(text.as_bytes())?;
        let (sid, cid, generation) = self.current_ids()?;
        let operation = dispatch.operation;
        self.tape.append(
            sid,
            cid,
            Some(dispatch.turn),
            generation,
            new_trace_id(),
            "isr-gateway",
            TapePayload::ToolResult {
                call_id: operation.clone(),
                operation_id: operation,
                ok: result
                    .as_ref()
                    .is_ok_and(|v| operation_success(v, &dispatch.args)),
                outcome_unknown: result.is_err(),
                result_blob_sha256: blob,
                preview: text.chars().take(240).collect(),
                latency_ms: ms,
                state_writes: vec![],
            },
        )?;
        Ok(())
    }
}

fn operation_success(v: &Value, args: &Value) -> bool {
    args.get("operation_id").is_none() || v["status"] == "succeeded"
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn approval_lookup_requires_exact_approved_order_plan_and_next_revision() {
        let dispatch = Dispatch {
            card_sha256: String::new(),
            tool: "admiralty.order_approve".into(),
            args: json!({"order_id":"o1","expected_revision":"7","plan_revision":3}),
            operation: "a".repeat(64),
            turn: "turn".into(),
        };
        let receipt = json!({"schema_version":1,"command_id":dispatch.operation(),"request_digest":format!("sha256:{}", "b".repeat(64)),
            "event_seq":"34","duplicate":false,"observed_state":null,
            "detail":{"order_id":"o1","revision":"8","state":"running","plan_revision":3}});
        dispatch.validate_receipt(&receipt).expect("owner lookup");
        for (pointer, bad) in [
            ("/detail/state", json!("failed")),
            ("/detail/order_id", json!("o2")),
            ("/detail/revision", json!("7")),
            ("/detail/plan_revision", json!(4)),
            ("/observed_state", json!("draft")),
            ("/request_digest", json!("arbitrary")),
            ("/command_id", json!("other")),
        ] {
            let mut changed = receipt.clone();
            *changed.pointer_mut(pointer).expect("field") = bad;
            assert!(dispatch.validate_receipt(&changed).is_err(), "{pointer}");
        }
    }
}
