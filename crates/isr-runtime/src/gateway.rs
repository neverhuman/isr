//! External calls require a pinned tool. A mutation additionally requires a live
//! versioned offer, a real utterance and a single-use decision from the local owner UI.
use super::*;
use isr_core::{sha256_hex, SideEffectClass};

pub struct Dispatch {
    tool: String,
    args: Value,
    operation: String,
    turn: String,
}
impl Dispatch {
    pub fn tool(&self) -> &str {
        &self.tool
    }
    pub fn arguments(&self) -> &Value {
        &self.args
    }
    pub fn recovery_request(&self, rt: &RuntimeHandle) -> Result<Dispatch, String> {
        let source = self.tool.split_once('.').ok_or("missing namespace")?.0;
        if source == "admiralty" && self.args["command_id"] == self.operation {
            return rt.request_plugin(
                "admiralty.command_lookup",
                json!({"command_id":self.operation}),
                &self.turn,
            );
        }
        if self.args.get("operation_id").is_none() || self.operation.len() != 64 {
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
            let draft = self.tool == "admiralty.order_create_from_text";
            if receipt["command_id"] == self.operation
                && receipt["request_digest"]
                    .as_str()
                    .is_some_and(|s| !s.is_empty())
                && receipt["event_seq"]
                    .as_str()
                    .is_some_and(|s| isr_core::feed::sequence(s).is_ok())
                && receipt["observed_state"].is_string()
                && (!draft
                    || (receipt["observed_state"] == "draft"
                        && receipt["approval"]["mode"] == "review"
                        && receipt["order_id"].is_string()))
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

    pub fn operation(&self) -> &str {
        &self.operation
    }
}

impl RuntimeHandle {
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
