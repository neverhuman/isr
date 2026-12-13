//! Real OS process CPU%, live RSS MB, and ASR sleep-duty telemetry for the low-power HUD.

use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, Default)]
pub struct PowerSnapshot {
    pub cpu_pct: Option<f32>,
    pub rss_mb: Option<f32>,
    pub sleep_duty_pct: f32,
    pub current_fps: u32,
    pub wake_count: u64,
}

pub struct PowerMonitor {
    last_wall: Instant,
    last_cpu_us: Option<u64>,
    snapshot: PowerSnapshot,
}

impl Default for PowerMonitor {
    fn default() -> Self {
        Self::new()
    }
}

impl PowerMonitor {
    pub fn new() -> Self {
        let cpu_us = read_process_cpu_us();
        let rss_mb = read_process_rss_mb();
        Self {
            last_wall: Instant::now(),
            last_cpu_us: cpu_us,
            snapshot: PowerSnapshot {
                cpu_pct: None,
                rss_mb,
                sleep_duty_pct: 0.0,
                current_fps: 35,
                wake_count: 0,
            },
        }
    }

    /// Sample OS CPU/RSS counters at most every 500 ms so telemetry itself stays ultra-low-power.
    pub fn maybe_sample(
        &mut self,
        sleep_duty_pct: f32,
        current_fps: u32,
        wake_count: u64,
    ) -> PowerSnapshot {
        self.snapshot.sleep_duty_pct = sleep_duty_pct;
        self.snapshot.current_fps = current_fps;
        self.snapshot.wake_count = wake_count;

        let elapsed = self.last_wall.elapsed();
        if elapsed >= Duration::from_millis(500) {
            let now_cpu_us = read_process_cpu_us();
            self.snapshot.cpu_pct = now_cpu_us
                .zip(self.last_cpu_us)
                .and_then(|(now, previous)| now.checked_sub(previous))
                .map(|delta| {
                    let pct = (delta as f64 * 100.0 / elapsed.as_micros() as f64) as f32;
                    self.snapshot
                        .cpu_pct
                        .map_or(pct, |prev| prev * 0.55 + pct * 0.45)
                });
            self.snapshot.rss_mb = read_process_rss_mb();
            self.last_wall = Instant::now();
            self.last_cpu_us = now_cpu_us;
        }
        self.snapshot
    }
}

use nix::sys::{
    resource::{getrusage, UsageWho},
    time::TimeValLike,
};

fn read_process_cpu_us() -> Option<u64> {
    let usage = getrusage(UsageWho::RUSAGE_SELF).ok()?;
    usage
        .user_time()
        .num_microseconds()
        .checked_add(usage.system_time().num_microseconds())?
        .try_into()
        .ok()
}

pub fn peak_rss_mb() -> Option<f64> {
    let peak = getrusage(UsageWho::RUSAGE_SELF).ok()?.max_rss();
    let units = if cfg!(target_os = "macos") {
        1024. * 1024.
    } else {
        1024.
    };
    (peak > 0).then_some(peak as f64 / units)
}

// A process high-water mark is not a current resident size.
fn read_process_rss_mb() -> Option<f32> {
    #[cfg(target_os = "linux")]
    {
        let status = std::fs::read_to_string("/proc/self/status").ok()?;
        let rss = status
            .lines()
            .find_map(|line| line.strip_prefix("VmRSS:"))?;
        Some(rss.strip_suffix(" kB")?.trim().parse::<u64>().ok()? as f32 / 1024.)
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

impl PowerSnapshot {
    pub fn display_usage(&self) -> String {
        let cpu = self
            .cpu_pct
            .map_or_else(|| "unknown".into(), |v| format!("{v:.1}%"));
        let rss = self
            .rss_mb
            .map_or_else(|| "unknown".into(), |v| format!("{v:.0} MB"));
        format!("CPU {cpu} · RSS {rss}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn absent_metrics_are_unknown_and_peak_is_separate() {
        assert_eq!(
            PowerSnapshot::default().display_usage(),
            "CPU unknown · RSS unknown"
        );
        assert!(PowerMonitor::new().snapshot.cpu_pct.is_none());
        #[cfg(target_os = "linux")]
        assert!(read_process_rss_mb().is_some_and(|rss| rss > 0.));
    }
}
