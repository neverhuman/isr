//! Tier-0 `< 100 us` deterministic Reflex Engine (`isr-tools::reflex`):
//! Resolves ~45 instant floor, theme/UI, undo/redo, privacy/safety, voice, timer/focus,
//! arithmetic, and hub-introspection utterances directly to structured `ReflexAction`s
//! without spending an LLM round-trip.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReflexAction {
    pub tool_name: String,
    pub args: Value,
    pub confidence: f32,
    pub matched_rule: &'static str,
}

/// Match a user utterance deterministically in microseconds. Returns `None` for open-ended
/// conversation or complex multi-step requests that belong to the fast/deliberate LLM.
pub fn match_reflex(utterance: &str) -> Option<ReflexAction> {
    let trimmed = utterance.trim();
    if trimmed.is_empty() {
        return None;
    }
    let clean = normalize_utterance(trimmed);
    if clean.is_empty() {
        return None;
    }

    // 1. Floor / conversation reflexes (instantaneous)
    if matches!(
        clean.as_str(),
        "stop"
            | "shut up"
            | "quiet"
            | "be quiet"
            | "silence"
            | "cancel"
            | "abort"
            | "never mind"
            | "nevermind"
            | "hold on"
            | "pause"
            | "wait"
            | "jarvis stop"
    ) {
        return Some(hit(
            "convo.stop",
            json!({"reason": clean}),
            0.99,
            "floor.stop",
        ));
    }
    if matches!(
        clean.as_str(),
        "continue" | "go on" | "keep going" | "resume" | "finish that"
    ) {
        return Some(hit("convo.continue", json!({}), 0.96, "floor.continue"));
    }
    if matches!(
        clean.as_str(),
        "repeat" | "repeat that" | "say that again" | "what did you say" | "come again" | "pardon"
    ) {
        return Some(hit("convo.repeat", json!({}), 0.97, "floor.repeat"));
    }
    if matches!(
        clean.as_str(),
        "new conversation" | "start over" | "fresh thread" | "reset conversation"
    ) {
        return Some(hit("convo.new", json!({}), 0.95, "floor.new"));
    }
    if matches!(
        clean.as_str(),
        "recap"
            | "catch me up"
            | "brief me"
            | "morning brief"
            | "give me a briefing"
            | "status brief"
    ) {
        return Some(hit("brief.catch_up", json!({}), 0.95, "brief.catch_up"));
    }

    // 2. Universal Undo / Redo / History
    if matches!(
        clean.as_str(),
        "undo"
            | "undo that"
            | "undo last"
            | "revert that"
            | "take that back"
            | "put it back"
            | "go back"
    ) {
        return Some(hit("act.undo", json!({}), 0.99, "act.undo"));
    }
    if matches!(clean.as_str(), "redo" | "redo that" | "do that again") {
        return Some(hit("act.redo", json!({}), 0.98, "act.redo"));
    }
    if matches!(
        clean.as_str(),
        "what did you just do" | "show recent actions" | "undo history" | "action history"
    ) {
        return Some(hit("act.history", json!({"limit": 8}), 0.95, "act.history"));
    }

    // 3. Smart Theme & Live Product Customization (OKLCH constraint-solved)
    if let Some(act) = match_theme_reflex(&clean) {
        return Some(act);
    }

    // 4. Privacy & Safety Lock
    if matches!(
        clean.as_str(),
        "private mode"
            | "private mode on"
            | "go private"
            | "turn on private mode"
            | "enable private mode"
            | "incognito"
            | "off the record"
    ) {
        return Some(hit(
            "privacy.private_mode",
            json!({"enabled": true}),
            0.99,
            "privacy.on",
        ));
    }
    if matches!(
        clean.as_str(),
        "private mode off"
            | "leave private mode"
            | "exit private mode"
            | "turn off private mode"
            | "disable private mode"
            | "back on the record"
    ) {
        return Some(hit(
            "privacy.private_mode",
            json!({"enabled": false}),
            0.99,
            "privacy.off",
        ));
    }
    if matches!(
        clean.as_str(),
        "redact last turn"
            | "forget last turn"
            | "erase last turn"
            | "delete that from the tape"
            | "scrub last turn"
    ) {
        return Some(hit(
            "privacy.redact_last",
            json!({}),
            0.98,
            "privacy.redact",
        ));
    }
    if matches!(
        clean.as_str(),
        "hands off"
            | "read only mode"
            | "read only mode on"
            | "lock writes"
            | "enable read only"
            | "safety lock on"
    ) {
        return Some(hit(
            "safety.read_only",
            json!({"enabled": true}),
            0.99,
            "safety.lock",
        ));
    }
    if matches!(
        clean.as_str(),
        "hands on"
            | "read only mode off"
            | "unlock writes"
            | "disable read only"
            | "safety lock off"
    ) {
        return Some(hit(
            "safety.read_only",
            json!({"enabled": false}),
            0.99,
            "safety.unlock",
        ));
    }
    if matches!(clean.as_str(), "mute" | "mute mic" | "mute microphone") {
        return Some(hit(
            "settings.set",
            json!({"key": "audio.muted", "value": true}),
            0.97,
            "audio.mute",
        ));
    }
    if matches!(
        clean.as_str(),
        "unmute" | "unmute mic" | "unmute microphone"
    ) {
        return Some(hit(
            "settings.set",
            json!({"key": "audio.muted", "value": false}),
            0.97,
            "audio.unmute",
        ));
    }
    if matches!(
        clean.as_str(),
        "disable barge in" | "turn off barge in" | "barge in off"
    ) {
        return Some(hit(
            "settings.set",
            json!({"key": "audio.barge_in", "value": false}),
            0.97,
            "audio.barge_in_off",
        ));
    }
    if matches!(
        clean.as_str(),
        "enable barge in" | "turn on barge in" | "barge in on"
    ) {
        return Some(hit(
            "settings.set",
            json!({"key": "audio.barge_in", "value": true}),
            0.97,
            "audio.barge_in_on",
        ));
    }

    // 5. Voice Speed & Speaker
    if matches!(
        clean.as_str(),
        "speak faster" | "talk faster" | "faster" | "speed up"
    ) {
        return Some(hit(
            "voice.set_speed",
            json!({"speed": "faster"}),
            0.97,
            "voice.faster",
        ));
    }
    if matches!(
        clean.as_str(),
        "speak slower" | "talk slower" | "slower" | "slow down"
    ) {
        return Some(hit(
            "voice.set_speed",
            json!({"speed": "slower"}),
            0.97,
            "voice.slower",
        ));
    }
    if matches!(
        clean.as_str(),
        "normal speed" | "reset speed" | "default speed"
    ) {
        return Some(hit(
            "voice.set_speed",
            json!({"speed": "reset"}),
            0.96,
            "voice.reset_speed",
        ));
    }
    if let Some(rest) = clean
        .strip_prefix("voice ")
        .or_else(|| clean.strip_prefix("speaker "))
    {
        let token = rest.trim();
        if token == "next" || token.parse::<usize>().is_ok() {
            return Some(hit(
                "voice.set_voice",
                json!({"voice": token}),
                0.96,
                "voice.set",
            ));
        }
    }
    if matches!(
        clean.as_str(),
        "next voice" | "change voice" | "switch voice"
    ) {
        return Some(hit(
            "voice.set_voice",
            json!({"voice": "next"}),
            0.94,
            "voice.next",
        ));
    }

    // 6. Time, Timers, Focus & Arithmetic
    if matches!(
        clean.as_str(),
        "what time is it"
            | "whats the time"
            | "what is the time"
            | "current time"
            | "time"
            | "what day is it"
            | "whats the date"
            | "what is the date"
    ) {
        return Some(hit("time.now", json!({}), 0.99, "time.now"));
    }
    if let Some(act) = match_timer_or_focus(&clean) {
        return Some(act);
    }
    if let Some(expr) = extract_calc_expr(trimmed, &clean) {
        return Some(hit("know.calc", json!({"expr": expr}), 0.95, "know.calc"));
    }

    // 7. Hub Introspection & Self-Awareness
    if matches!(
        clean.as_str(),
        "why are you slow"
            | "why are you running slow"
            | "why was that slow"
            | "diagnostics"
            | "health"
            | "system health"
            | "status"
            | "hub health"
    ) {
        return Some(hit("hub.health", json!({}), 0.96, "hub.health"));
    }
    if matches!(
        clean.as_str(),
        "why did you do that" | "explain last turn" | "explain that"
    ) {
        return Some(hit("hub.explain_last", json!({}), 0.95, "hub.explain_last"));
    }
    if matches!(
        clean.as_str(),
        "what changed" | "whats new" | "what is new" | "state diff"
    ) {
        return Some(hit("state.diff", json!({}), 0.95, "state.diff"));
    }
    if matches!(
        clean.as_str(),
        "what can you do" | "help" | "capabilities" | "list tools"
    ) {
        return Some(hit("hub.capabilities", json!({}), 0.95, "hub.capabilities"));
    }
    if matches!(
        clean.as_str(),
        "list settings" | "show settings" | "what settings changed"
    ) {
        return Some(hit("settings.diff", json!({}), 0.95, "settings.diff"));
    }
    if matches!(
        clean.as_str(),
        "show approvals" | "pending approvals" | "what needs approval"
    ) {
        return Some(hit("hub.approvals", json!({}), 0.96, "hub.approvals"));
    }

    None
}

fn match_theme_reflex(clean: &str) -> Option<ReflexAction> {
    // Explicit polarity switches
    if matches!(
        clean,
        "light mode"
            | "switch to light mode"
            | "turn on light mode"
            | "go light"
            | "day mode"
            | "use light theme"
            | "make it light"
    ) {
        return Some(hit(
            "ui.mode",
            json!({"mode": "light"}),
            0.99,
            "ui.mode.light",
        ));
    }
    if matches!(
        clean,
        "dark mode"
            | "switch to dark mode"
            | "turn on dark mode"
            | "go dark"
            | "night mode"
            | "use dark theme"
            | "make it dark"
    ) {
        return Some(hit(
            "ui.mode",
            json!({"mode": "dark"}),
            0.99,
            "ui.mode.dark",
        ));
    }
    if matches!(
        clean,
        "auto mode"
            | "auto theme"
            | "follow system theme"
            | "match system appearance"
            | "switch to auto mode"
    ) {
        return Some(hit(
            "ui.mode",
            json!({"mode": "auto"}),
            0.98,
            "ui.mode.auto",
        ));
    }

    // Named presets (8 curated Light & Dark presets)
    for preset in [
        "obsidian",
        "paper",
        "ember",
        "solar",
        "phosphor",
        "nord",
        "slate-light",
        "slate light",
        "oled",
    ] {
        let canonical = if preset == "slate light" {
            "slate-light"
        } else {
            preset
        };
        if clean == preset
            || clean == format!("{preset} theme")
            || clean == format!("{preset} mode")
            || clean == format!("switch to {preset}")
            || clean == format!("use {preset}")
            || clean == format!("use {preset} theme")
            || clean == format!("apply {preset}")
        {
            return Some(hit(
                "ui.theme.preset",
                json!({"preset": canonical}),
                0.98,
                "ui.theme.preset",
            ));
        }
    }

    // Semantic adjustments (OKLCH constraint solver patches)
    if clean.contains("cant read")
        && (clean.contains("grey")
            || clean.contains("gray")
            || clean.contains("dim")
            || clean.contains("text"))
        || matches!(
            clean,
            "fix grey text" | "fix gray text" | "fix dim text" | "dim text is too faint"
        )
    {
        return Some(hit(
            "ui.theme.adjust",
            json!({"dim_boost": true, "contrast_delta": 0.15}),
            0.98,
            "ui.theme.fix_dim",
        ));
    }
    if matches!(
        clean,
        "warmer" | "make it warmer" | "warm it up" | "warmer theme" | "warmer colors"
    ) {
        return Some(hit(
            "ui.theme.adjust",
            json!({"warmth_delta": 0.25}),
            0.97,
            "ui.theme.warmer",
        ));
    }
    if matches!(
        clean,
        "cooler" | "make it cooler" | "cool it down" | "cooler theme" | "cooler colors"
    ) {
        return Some(hit(
            "ui.theme.adjust",
            json!({"warmth_delta": -0.25}),
            0.97,
            "ui.theme.cooler",
        ));
    }
    if matches!(
        clean,
        "darker" | "make it darker" | "darker background" | "dim the screen"
    ) {
        return Some(hit(
            "ui.theme.adjust",
            json!({"bg_l_delta": -0.05}),
            0.97,
            "ui.theme.darker",
        ));
    }
    if matches!(
        clean,
        "brighter" | "make it brighter" | "lighter background"
    ) {
        return Some(hit(
            "ui.theme.adjust",
            json!({"bg_l_delta": 0.05}),
            0.97,
            "ui.theme.brighter",
        ));
    }
    if matches!(
        clean,
        "more contrast"
            | "higher contrast"
            | "high contrast"
            | "increase contrast"
            | "boost contrast"
    ) {
        return Some(hit(
            "ui.theme.adjust",
            json!({"contrast_delta": 0.2}),
            0.97,
            "ui.theme.contrast_up",
        ));
    }
    if matches!(
        clean,
        "less contrast" | "lower contrast" | "softer" | "make it softer" | "easier on the eyes"
    ) {
        return Some(hit(
            "ui.theme.adjust",
            json!({"contrast_delta": -0.15, "chroma_delta": -0.15}),
            0.96,
            "ui.theme.softer",
        ));
    }
    if matches!(
        clean,
        "calm down the colors" | "less saturated" | "mute colors" | "muted colors"
    ) {
        return Some(hit(
            "ui.theme.adjust",
            json!({"chroma_delta": -0.3}),
            0.97,
            "ui.theme.desaturate",
        ));
    }
    if matches!(
        clean,
        "more vibrant" | "more colorful" | "boost colors" | "vivid colors"
    ) {
        return Some(hit(
            "ui.theme.adjust",
            json!({"chroma_delta": 0.25}),
            0.97,
            "ui.theme.saturate",
        ));
    }
    if matches!(
        clean,
        "colorblind mode" | "deuteranopia" | "deuteranopia mode"
    ) {
        return Some(hit(
            "ui.theme.adjust",
            json!({"cvd": "deuteranopia"}),
            0.98,
            "ui.theme.cvd_deut",
        ));
    }
    if matches!(clean, "protanopia" | "protanopia mode") {
        return Some(hit(
            "ui.theme.adjust",
            json!({"cvd": "protanopia"}),
            0.98,
            "ui.theme.cvd_prot",
        ));
    }
    if matches!(clean, "tritanopia" | "tritanopia mode") {
        return Some(hit(
            "ui.theme.adjust",
            json!({"cvd": "tritanopia"}),
            0.98,
            "ui.theme.cvd_trit",
        ));
    }
    if matches!(
        clean,
        "keep theme" | "keep that" | "save theme" | "looks great"
    ) {
        return Some(hit("ui.theme.keep", json!({}), 0.94, "ui.theme.keep"));
    }
    if matches!(clean, "revert theme" | "cancel theme") {
        return Some(hit("ui.theme.revert", json!({}), 0.96, "ui.theme.revert"));
    }
    if matches!(clean, "reset theme" | "default theme") {
        return Some(hit("ui.theme.reset", json!({}), 0.97, "ui.theme.reset"));
    }
    if matches!(
        clean,
        "explain theme" | "what theme is this" | "current theme"
    ) {
        return Some(hit("ui.theme.explain", json!({}), 0.97, "ui.theme.explain"));
    }

    // Layout / density
    if matches!(clean, "zen mode" | "minimal mode" | "compact layout") {
        return Some(hit(
            "ui.layout",
            json!({"layout": "zen"}),
            0.97,
            "ui.layout.zen",
        ));
    }
    if matches!(clean, "studio mode" | "inspector mode" | "expanded layout") {
        return Some(hit(
            "ui.layout",
            json!({"layout": "studio"}),
            0.97,
            "ui.layout.studio",
        ));
    }
    if matches!(clean, "normal mode" | "normal layout" | "default layout") {
        return Some(hit(
            "ui.layout",
            json!({"layout": "normal"}),
            0.96,
            "ui.layout.normal",
        ));
    }

    None
}

fn match_timer_or_focus(clean: &str) -> Option<ReflexAction> {
    if matches!(
        clean,
        "list timers" | "show timers" | "active timers" | "how much time left"
    ) {
        return Some(hit("timer.list", json!({}), 0.97, "timer.list"));
    }
    if matches!(clean, "cancel timer" | "stop timer" | "clear timers") {
        return Some(hit(
            "timer.cancel",
            json!({"all": true}),
            0.96,
            "timer.cancel",
        ));
    }
    if matches!(
        clean,
        "end focus" | "stop focus" | "exit focus mode" | "focus off"
    ) {
        return Some(hit("focus.end", json!({}), 0.97, "focus.end"));
    }

    // "set a timer for 5 minutes [called pasta]" / "timer 30 seconds"
    if clean.starts_with("set a timer")
        || clean.starts_with("set timer")
        || clean.starts_with("timer ")
    {
        if let Some(secs) = parse_duration_seconds(clean) {
            let label = extract_after_keyword(clean, "called")
                .or_else(|| extract_after_keyword(clean, "named"))
                .unwrap_or_else(|| "timer".to_owned());
            return Some(hit(
                "timer.set",
                json!({"seconds": secs, "label": label}),
                0.97,
                "timer.set",
            ));
        }
    }

    // "focus for 25 minutes" / "start focus 45 minutes" / "deep work for 1 hour"
    if clean.starts_with("focus")
        || clean.starts_with("start focus")
        || clean.starts_with("deep work")
    {
        let secs = parse_duration_seconds(clean).unwrap_or(25 * 60);
        return Some(hit(
            "focus.start",
            json!({"seconds": secs}),
            0.95,
            "focus.start",
        ));
    }
    None
}

fn parse_duration_seconds(s: &str) -> Option<u64> {
    let tokens: Vec<&str> = s.split_whitespace().collect();
    let mut total = 0u64;
    let mut found = false;
    let mut i = 0;
    while i < tokens.len() {
        let maybe_num = tokens[i]
            .parse::<u64>()
            .ok()
            .or_else(|| word_to_num(tokens[i]));
        if let Some(n) = maybe_num {
            if let Some(unit) = tokens.get(i + 1) {
                let mult = match *unit {
                    "s" | "sec" | "secs" | "second" | "seconds" => Some(1),
                    "m" | "min" | "mins" | "minute" | "minutes" => Some(60),
                    "h" | "hr" | "hrs" | "hour" | "hours" => Some(3600),
                    _ => None,
                };
                if let Some(m) = mult {
                    total = total.saturating_add(n.saturating_mul(m));
                    found = true;
                    i += 2;
                    continue;
                }
            }
        }
        i += 1;
    }
    if found && total > 0 {
        Some(total)
    } else {
        None
    }
}

fn word_to_num(w: &str) -> Option<u64> {
    match w {
        "a" | "an" | "one" => Some(1),
        "two" => Some(2),
        "three" => Some(3),
        "four" => Some(4),
        "five" => Some(5),
        "ten" => Some(10),
        "fifteen" => Some(15),
        "twenty" => Some(20),
        "twentyfive" => Some(25),
        "thirty" => Some(30),
        "fortyfive" => Some(45),
        "sixty" => Some(60),
        _ => None,
    }
}

fn extract_after_keyword(s: &str, kw: &str) -> Option<String> {
    let needle = format!(" {kw} ");
    let (_, rest) = s.split_once(&needle)?;
    let trimmed = rest.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_owned())
    }
}

fn extract_calc_expr(raw: &str, clean: &str) -> Option<String> {
    let candidate = if let Some(rest) = raw
        .trim()
        .strip_prefix("calculate ")
        .or_else(|| raw.trim().strip_prefix("calc "))
        .or_else(|| raw.trim().strip_prefix("compute "))
    {
        rest.trim()
    } else if clean.starts_with("what is ") || clean.starts_with("whats ") {
        let rest = raw
            .trim()
            .split_once(' ')
            .map(|(_, r)| r)
            .unwrap_or("")
            .trim()
            .trim_start_matches("is ")
            .trim_end_matches('?')
            .trim();
        rest
    } else {
        return None;
    };

    let normalized = candidate
        .replace(" times ", " * ")
        .replace(" multiplied by ", " * ")
        .replace(" divided by ", " / ")
        .replace(" over ", " / ")
        .replace(" plus ", " + ")
        .replace(" minus ", " - ")
        .replace(" x ", " * ");

    let has_op = normalized.contains('+')
        || normalized.contains('-')
        || normalized.contains('*')
        || normalized.contains('/');
    let valid_chars = normalized
        .chars()
        .all(|c| c.is_ascii_digit() || matches!(c, '+' | '-' | '*' | '/' | '.' | '(' | ')' | ' '));
    let has_digit = normalized.chars().any(|c| c.is_ascii_digit());
    if has_op && valid_chars && has_digit {
        Some(normalized)
    } else {
        None
    }
}

fn normalize_utterance(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_space = true;
    for ch in s.chars() {
        if ch.is_ascii_alphanumeric() || ch == '-' {
            out.push(ch.to_ascii_lowercase());
            prev_space = false;
        } else if ch == '\'' {
            continue;
        } else if !prev_space {
            out.push(' ');
            prev_space = true;
        }
    }
    out.trim().to_owned()
}

fn hit(tool_name: &str, args: Value, confidence: f32, matched_rule: &'static str) -> ReflexAction {
    ReflexAction {
        tool_name: tool_name.to_owned(),
        args,
        confidence,
        matched_rule,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reflex_matches_theme_undo_privacy_timers_and_calc() {
        let a1 = match_reflex("Switch to light mode!").expect("light");
        assert_eq!(a1.tool_name, "ui.mode");
        assert_eq!(a1.args["mode"], "light");

        let a2 = match_reflex("I can't read the grey text").expect("fix dim");
        assert_eq!(a2.tool_name, "ui.theme.adjust");
        assert_eq!(a2.args["dim_boost"], true);

        let a3 = match_reflex("Make it warmer").expect("warmer");
        assert_eq!(a3.tool_name, "ui.theme.adjust");

        let a4 = match_reflex("Undo that").expect("undo");
        assert_eq!(a4.tool_name, "act.undo");

        let a5 = match_reflex("Go private").expect("private");
        assert_eq!(a5.tool_name, "privacy.private_mode");
        assert_eq!(a5.args["enabled"], true);

        let a6 = match_reflex("Hands off").expect("read only");
        assert_eq!(a6.tool_name, "safety.read_only");
        assert_eq!(a6.args["enabled"], true);

        let a7 = match_reflex("Set a timer for 5 minutes called tea").expect("timer");
        assert_eq!(a7.tool_name, "timer.set");
        assert_eq!(a7.args["seconds"], 300);
        assert_eq!(a7.args["label"], "tea");

        let a8 = match_reflex("What is 17 * 24?").expect("calc");
        assert_eq!(a8.tool_name, "know.calc");
        assert_eq!(a8.args["expr"], "17 * 24");

        // Open-ended question does NOT falsely trigger Tier-0 reflex
        assert!(match_reflex("Summarize the tradeoffs between Raft and Paxos").is_none());
    }
}
