//! Real OS process CPU%, live RSS MB, and ASR sleep-duty telemetry for the low-power HUD.

use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, Default)]
pub struct PowerSnapshot {
    pub cpu_pct: f32,
    pub rss_mb: f32,
    pub sleep_duty_pct: f32,
    pub current_fps: u32,
    pub wake_count: u64,
}

pub struct PowerMonitor {
    last_wall: Instant,
    last_cpu_us: u64,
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
                cpu_pct: 0.0,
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
            let delta_cpu_us = now_cpu_us.saturating_sub(self.last_cpu_us);
            let wall_us = elapsed.as_micros().max(1) as f64;
            let pct = (delta_cpu_us as f64 / wall_us * 100.0) as f32;
            self.snapshot.cpu_pct = if self.snapshot.cpu_pct == 0.0 {
                pct
            } else {
                self.snapshot.cpu_pct * 0.55 + pct * 0.45
            };
            self.snapshot.rss_mb = read_process_rss_mb();
            self.last_wall = Instant::now();
            self.last_cpu_us = now_cpu_us;
        }
        self.snapshot
    }
}

fn read_process_cpu_us() -> u64 {
    let mut ru = std::mem::MaybeUninit::<libc::rusage>::zeroed();
    // SAFETY: `getrusage(RUSAGE_SELF, ...)` writes into a valid, aligned `rusage` struct.
    let rc = unsafe { libc::getrusage(libc::RUSAGE_SELF, ru.as_mut_ptr()) };
    if rc != 0 {
        return 0;
    }
    // SAFETY: `rc == 0` guarantees initialization of `ru`.
    let ru = unsafe { ru.assume_init() };
    let user_us = (ru.ru_utime.tv_sec.max(0) as u64)
        .saturating_mul(1_000_000)
        .saturating_add(ru.ru_utime.tv_usec.max(0) as u64);
    let sys_us = (ru.ru_stime.tv_sec.max(0) as u64)
        .saturating_mul(1_000_000)
        .saturating_add(ru.ru_stime.tv_usec.max(0) as u64);
    user_us.saturating_add(sys_us)
}

fn read_process_rss_mb() -> f32 {
    #[cfg(target_os = "linux")]
    {
        if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
            for line in status.lines() {
                if let Some(rest) = line.strip_prefix("VmRSS:") {
                    if let Some(kb_str) = rest.split_whitespace().next() {
                        if let Ok(kb) = kb_str.parse::<f64>() {
                            return (kb / 1024.0) as f32;
                        }
                    }
                }
            }
        }
    }

    let mut ru = std::mem::MaybeUninit::<libc::rusage>::zeroed();
    // SAFETY: `getrusage(RUSAGE_SELF, ...)` writes into a valid `rusage` struct.
    let rc = unsafe { libc::getrusage(libc::RUSAGE_SELF, ru.as_mut_ptr()) };
    if rc != 0 {
        return 0.0;
    }
    // SAFETY: `rc == 0` guarantees initialization.
    let ru = unsafe { ru.assume_init() };
    let maxrss = ru.ru_maxrss.max(0) as f64;
    #[cfg(target_os = "macos")]
    {
        // macOS reports ru_maxrss in bytes.
        (maxrss / (1024.0 * 1024.0)) as f32
    }
    #[cfg(not(target_os = "macos"))]
    {
        // Linux reports ru_maxrss in KiB.
        (maxrss / 1024.0) as f32
    }
}
