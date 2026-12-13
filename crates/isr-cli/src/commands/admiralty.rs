//! Opt-in Admiralty observer queries. Every request runs the same fixed read.
//! No ISR text, audio, command ID or user-provided shell argument travels to the host.
use super::Spec;
use chrono::Utc;
use serde::Deserialize;
use std::sync::Mutex;
use std::time::{Duration, Instant};

mod transport;

macro_rules! questions {
    ($($id:literal => [$name:literal $(, $alias:literal)* $(,)?];)*) => {
        pub(super) const SPECS: &[Spec] = &[
            $(Spec { id: $id, label: $name, phrases: &[$($alias),*] },)*
        ];
    };
}

questions! {
    "admiralty.status" => [
        "Admiralty status", "fleet status", "how is admiralty", "how is the fleet",
        "what is the fleet status", "give me a fleet update", "admiralty report",
        "show admiralty status", "what's the status of admiralty", "is admiralty online",
        "what is the status of admiralty", "admiralty health", "check admiralty",
    ];
    "admiralty.work" => [
        "Admiralty live work", "live work", "show live work", "what work is in progress",
        "what work is live", "what is running on the fleet", "how many tasks are in progress",
        "what is admiralty working on", "what's admiralty working on", "admiralty active tasks",
        "how much work is in progress", "what is the fleet working on", "fleet workload",
    ];
    "admiralty.screens" => [
        "How many screens are running", "number of screens", "admiralty screens", "fleet screens",
        "screen count", "how many screens are live", "how many screens are up",
        "how many active screens", "how many screens", "how many screens are there",
        "how many screens are open", "how many screens are active", "count screen sessions",
        "how many screens on the fleet", "how many screens does admiralty see",
    ];
    "admiralty.hosts" => [
        "How many fleet hosts are online", "admiralty hosts", "fleet host status",
        "how many hosts are online", "how many machines are reachable", "fleet host count",
        "how many hosts are reachable", "how many servers are online",
    ];
    "admiralty.projects" => [
        "How many projects does Admiralty track", "admiralty projects", "fleet project count",
        "how many projects are in admiralty", "how many projects are in the fleet",
        "how many projects are tracked", "how many projects are we tracking",
    ];
    "admiralty.blocked" => [
        "How many tasks are blocked", "blocked tasks", "admiralty blocked tasks",
        "what's blocked on the fleet", "how much work is blocked", "how many blocked tasks",
    ];
    "admiralty.backlog" => [
        "How many tasks are open", "fleet backlog", "admiralty backlog",
        "how much work is open", "how many open tasks", "how many tasks in the backlog",
    ];
    "admiralty.done" => [
        "How many tasks are done", "admiralty completed tasks", "how many completed tasks",
        "how many tasks are complete", "how many tasks have been completed",
    ];
    "admiralty.warnings" => [
        "How many fleet warnings", "admiralty warnings", "how many warnings on the fleet",
        "fleet warnings", "how many fleet warnings are there", "check fleet warnings",
    ];
}

const INVALID: &str = "Admiralty returned an invalid observation.";
const STALE: &str = "The Admiralty observation is stale or its clock is out of sync.";
const MAX_AGE: i64 = 180;
const REUSE: Duration = Duration::from_secs(8);

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Counter {
    reports: u64,
    sum: u64,
    oldest: Option<i64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Fleet {
    observed: Option<i64>,
    hosts: u64,
    reachable: u64,
    inventories: u64,
    screens: u64,
    local_screens: Option<u64>,
    warnings: Option<u64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Snapshot {
    observed: i64,
    projects: u64,
    work: Counter,
    blocked: Counter,
    backlog: Counter,
    done: Counter,
    fleet: Option<Fleet>,
}

fn age(now: i64, observed: i64) -> Result<i64, String> {
    now.checked_sub(observed)
        .filter(|n| (0..=MAX_AGE).contains(n))
        .ok_or_else(|| STALE.into())
}

impl Snapshot {
    fn report(&self, id: &str, now: i64) -> Result<String, String> {
        let seconds = age(now, self.observed)?;
        if self.projects > 2000 {
            return Err(INVALID.into());
        }
        let tasks = |counter: &Counter, state: &str| {
            if counter.reports > self.projects || counter.sum > 1_000_000_000 * counter.reports {
                return Err(INVALID.to_owned());
            }
            if counter.reports == 0 {
                return Err(format!("No fresh project counts for tasks {state}."));
            }
            age(now, counter.oldest.ok_or(INVALID)?)?;
            Ok(format!(
                "{} tasks {state}, reported by {} of {} projects.",
                counter.sum, counter.reports, self.projects
            ))
        };
        match id {
            "admiralty.work" => return tasks(&self.work, "in progress"),
            "admiralty.blocked" => return tasks(&self.blocked, "blocked"),
            "admiralty.backlog" => return tasks(&self.backlog, "open"),
            "admiralty.done" => return tasks(&self.done, "done"),
            "admiralty.projects" => {
                return Ok(format!("Admiralty tracks {} projects.", self.projects))
            }
            _ => {}
        }
        let f = self
            .fleet
            .as_ref()
            .ok_or("Fleet observations are unavailable.")?;
        age(now, f.observed.ok_or(STALE)?)?;
        if f.hosts > 2000
            || f.reachable > f.hosts
            || f.inventories > f.reachable
            || f.screens > 1_000_000
            || f.local_screens.is_some_and(|n| n > f.screens)
            || f.warnings.is_some_and(|n| n > 1_000_000)
            || (f.inventories == 0 && f.screens != 0)
        {
            return Err(INVALID.into());
        }
        match id {
            "admiralty.status" => Ok(format!(
                "Admiralty updated {seconds} seconds ago. {} projects, {} of {} hosts reachable.",
                self.projects, f.reachable, f.hosts
            )),
            "admiralty.hosts" => Ok(format!(
                "{} of {} fleet hosts reachable.",
                f.reachable, f.hosts
            )),
            "admiralty.screens" if f.inventories == 0 => {
                Err("No hosts reported a screen inventory.".into())
            }
            "admiralty.screens" => {
                let local = f
                    .local_screens
                    .map(|count| format!(", {count} on the Admiralty server"))
                    .unwrap_or_default();
                Ok(format!(
                    "{} live screen sessions{local}. {} of {} hosts reported inventories.",
                    f.screens, f.inventories, f.hosts
                ))
            }
            "admiralty.warnings" => Ok(format!(
                "{} resource warnings across the fleet.",
                f.warnings.ok_or("Fleet warnings are unavailable.")?
            )),
            _ => Err("Unknown Admiralty command.".into()),
        }
    }
}

struct Cache {
    config: transport::Config,
    fetched: Instant,
    snapshot: Snapshot,
}

pub(super) fn answer(id: &str) -> Result<String, String> {
    static CACHE: Mutex<Option<Cache>> = Mutex::new(None);
    if !SPECS.iter().any(|spec| spec.id == id) {
        return Err("Unknown Admiralty command.".into());
    }
    let config = transport::Config::read()?;
    // Don't hold a lock during SSH, or use stale data as fallback on failure.
    if let Ok(guard) = CACHE.lock() {
        if let Some(c) = guard
            .as_ref()
            .filter(|c| c.config == config && c.fetched.elapsed() < REUSE)
        {
            let answer = c.snapshot.report(id, Utc::now().timestamp());
            if !matches!(&answer, Err(e) if e == STALE) {
                return answer;
            }
        }
    }
    let snapshot = config.fetch()?;
    let answer = snapshot.report(id, Utc::now().timestamp());
    if let Ok(mut guard) = CACHE.lock() {
        *guard = Some(Cache {
            config,
            fetched: Instant::now(),
            snapshot,
        });
    }
    answer
}

#[cfg(test)]
mod tests;
