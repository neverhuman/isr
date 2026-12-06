//! Bidirectional live WebSocket pipe (`--ws-bridge ADDR`) for the ISR TUI.
//!
//! Allows piping prompts, toggles (`SAFE <-> ABLIT`), and interrupts into the live
//! TUI over WebSocket while streaming real-time LLM deltas and turn events out.

use futures_util::{SinkExt, StreamExt};
use serde_json::{json, Value};
use tokio::net::TcpListener;
use tokio::sync::{broadcast, mpsc};
use tokio_tungstenite::tungstenite::Message as WsMessage;

#[derive(Debug, Clone)]
pub enum WsCommand {
    Prompt(String),
    ToggleAbliterated,
    SetAbliterated(bool),
    Interrupt,
    NewSession,
    SetSpeed(f32),
}

pub struct WsBridge {
    bind_addr: String,
    event_tx: broadcast::Sender<String>,
    cmd_rx: mpsc::Receiver<WsCommand>,
}

impl WsBridge {
    /// Bind a local TCP listener and spawn the background WebSocket accept loop.
    pub fn spawn(bind_addr: &str) -> Result<Self, String> {
        let std_listener = std::net::TcpListener::bind(bind_addr)
            .map_err(|e| format!("failed to bind --ws-bridge '{bind_addr}': {e}"))?;
        std_listener
            .set_nonblocking(true)
            .map_err(|e| format!("set_nonblocking on --ws-bridge '{bind_addr}': {e}"))?;
        let actual_addr = std_listener
            .local_addr()
            .map(|a| a.to_string())
            .unwrap_or_else(|_| bind_addr.to_owned());

        let (event_tx, _) = broadcast::channel::<String>(256);
        let (cmd_tx, cmd_rx) = mpsc::channel::<WsCommand>(64);

        let event_tx_bg = event_tx.clone();
        tokio::spawn(async move {
            let Ok(listener) = TcpListener::from_std(std_listener) else {
                return;
            };
            while let Ok((stream, _peer)) = listener.accept().await {
                let ev_rx = event_tx_bg.subscribe();
                let cmd_tx_conn = cmd_tx.clone();
                tokio::spawn(handle_client(stream, ev_rx, cmd_tx_conn));
            }
        });

        Ok(Self {
            bind_addr: actual_addr,
            event_tx,
            cmd_rx,
        })
    }

    pub fn bind_addr(&self) -> &str {
        &self.bind_addr
    }

    pub fn emit(&self, payload: Value) {
        let _ = self.event_tx.send(payload.to_string());
    }

    pub fn try_recv_command(&mut self) -> Option<WsCommand> {
        self.cmd_rx.try_recv().ok()
    }
}

async fn handle_client(
    stream: tokio::net::TcpStream,
    mut ev_rx: broadcast::Receiver<String>,
    cmd_tx: mpsc::Sender<WsCommand>,
) {
    let Ok(ws) = tokio_tungstenite::accept_async(stream).await else {
        return;
    };
    let (mut sink, mut source) = ws.split();

    let hello = json!({
        "type": "hello",
        "protocol": "isr.ws-pipe/v1",
        "commands": ["prompt", "toggle_abliterated", "set_abliterated", "interrupt", "new_session", "set_speed"],
    })
    .to_string();
    let _ = sink.send(WsMessage::Text(hello.into())).await;

    let mut send_task = tokio::spawn(async move {
        loop {
            match ev_rx.recv().await {
                Ok(line) => {
                    if sink.send(WsMessage::Text(line.into())).await.is_err() {
                        break;
                    }
                }
                Err(broadcast::error::RecvError::Lagged(_)) => continue,
                Err(broadcast::error::RecvError::Closed) => break,
            }
        }
    });

    let mut recv_task = tokio::spawn(async move {
        while let Some(Ok(msg)) = source.next().await {
            match msg {
                WsMessage::Text(txt) => {
                    if let Some(cmd) = parse_ws_command(txt.as_str()) {
                        let _ = cmd_tx.send(cmd).await;
                    }
                }
                WsMessage::Close(_) => break,
                _ => {}
            }
        }
    });

    tokio::select! {
        _ = &mut send_task => recv_task.abort(),
        _ = &mut recv_task => send_task.abort(),
    }
}

fn parse_ws_command(raw: &str) -> Option<WsCommand> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
        if let Some(kind) = val.get("type").and_then(Value::as_str) {
            return match kind {
                "prompt" | "chat" | "say" => val
                    .get("text")
                    .or_else(|| val.get("content"))
                    .and_then(Value::as_str)
                    .map(|s| WsCommand::Prompt(s.to_owned())),
                "toggle_abliterated" | "toggle_ablit" => Some(WsCommand::ToggleAbliterated),
                "set_abliterated" | "set_ablit" => val
                    .get("enabled")
                    .or_else(|| val.get("abliterated"))
                    .and_then(Value::as_bool)
                    .map(WsCommand::SetAbliterated),
                "interrupt" | "stop" | "cancel" => Some(WsCommand::Interrupt),
                "new_session" | "reset" => Some(WsCommand::NewSession),
                "set_speed" => val
                    .get("speed")
                    .and_then(Value::as_f64)
                    .map(|v| WsCommand::SetSpeed(v as f32)),
                _ => None,
            };
        }
        if let Some(text) = val.get("prompt").and_then(Value::as_str) {
            return Some(WsCommand::Prompt(text.to_owned()));
        }
        return None;
    }
    // Plain-text pipe support: sending plain text submits it as a prompt directly!
    Some(WsCommand::Prompt(trimmed.to_owned()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_json_and_plain_text_ws_commands() {
        assert!(matches!(
            parse_ws_command(r#"{"type":"prompt","text":"hello"}"#),
            Some(WsCommand::Prompt(ref s)) if s == "hello"
        ));
        assert!(matches!(
            parse_ws_command(r#"{"type":"toggle_abliterated"}"#),
            Some(WsCommand::ToggleAbliterated)
        ));
        assert!(matches!(
            parse_ws_command(r#"{"type":"set_abliterated","enabled":true}"#),
            Some(WsCommand::SetAbliterated(true))
        ));
        assert!(matches!(
            parse_ws_command("tell me the weather"),
            Some(WsCommand::Prompt(ref s)) if s == "tell me the weather"
        ));
    }
}
