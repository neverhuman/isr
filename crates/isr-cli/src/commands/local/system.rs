use chrono::{Local, TimeZone};
use nix::sys::statvfs::fstatvfs;
use std::fs::File;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::Path;

pub(super) fn size(bytes: u64) -> String {
    if bytes < 1000 {
        return format!("{bytes} byte{}", if bytes == 1 { "" } else { "s" });
    }
    let mut n = bytes as f64;
    let mut unit = "bytes";
    for next in [
        "kilobytes",
        "megabytes",
        "gigabytes",
        "terabytes",
        "petabytes",
    ] {
        if n < 1000.0 {
            break;
        }
        n /= 1000.0;
        unit = next;
    }
    format!("{n:.1} {unit}")
}

pub(super) enum Volume {
    Home,
    Playground,
}

fn directory(path: &Path) -> Result<File, String> {
    if !path.is_absolute() {
        return Err("Missing folder location.".into());
    }
    File::options()
        .read(true)
        .custom_flags(nix::libc::O_DIRECTORY | nix::libc::O_NOFOLLOW)
        .open(path)
        .map_err(|_| "I couldn't open the storage volume.".into())
}

fn playground() -> Result<File, String> {
    let dir = directory(Path::new("/Volumes/playground"))
        .map_err(|_| "I can't access the playground drive.")?;
    let parent = directory(Path::new("/Volumes"))?;
    let device = |f: &File| {
        f.metadata()
            .map(|m| m.dev())
            .map_err(|_| "I couldn't check the mount.")
    };
    if device(&dir)? == device(&parent)? {
        return Err("Playground isn't mounted as a separate drive.".into());
    }
    Ok(dir)
}

pub(super) fn playground_status() -> Result<String, String> {
    playground()?;
    Ok("Playground is mounted.".into())
}

pub(super) fn storage(volume: Volume) -> Result<String, String> {
    let (name, dir) = match volume {
        Volume::Home => (
            "Your home volume",
            directory(&isr_core::config::home_dir())?,
        ),
        Volume::Playground => ("Playground", playground()?),
    };
    let info = fstatvfs(dir).map_err(|_| "I couldn't read disk space.")?;
    // Darwin and Linux expose different widths for fsblkcnt_t.
    fn bytes(count: impl Into<u64>, unit: impl Into<u64>) -> Option<u64> {
        count.into().checked_mul(unit.into())
    }
    let free = bytes(info.blocks_available(), info.fragment_size());
    let total = bytes(info.blocks(), info.fragment_size());
    match (free, total) {
        (Some(f), Some(t)) if t > 0 && f <= t => Ok(format!(
            "{name} has {} available out of {}.",
            size(f),
            size(t)
        )),
        _ => Err("Disk capacity unavailable.".into()),
    }
}

pub(super) fn cores() -> Result<String, String> {
    let n = std::thread::available_parallelism().map_err(|_| "CPU count unavailable.")?;
    Ok(format!("{} logical CPUs are available to me.", n.get()))
}

pub(super) fn version() -> Result<String, String> {
    #[cfg(target_os = "macos")]
    return Ok(format!(
        "You're running macOS {}.",
        mac::text(c"kern.osproductversion")?
    ));
    #[cfg(not(target_os = "macos"))]
    Ok(format!("You're running {}.", std::env::consts::OS))
}

pub(super) fn chip() -> Result<String, String> {
    #[cfg(target_os = "macos")]
    return Ok(format!(
        "The processor is {}.",
        mac::text(c"machdep.cpu.brand_string")?
    ));
    #[cfg(not(target_os = "macos"))]
    Err("The processor name is only available on macOS.".into())
}

pub(super) fn memory() -> Result<String, String> {
    #[cfg(target_os = "macos")]
    let bytes = mac::number(c"hw.memsize")?;
    #[cfg(target_os = "linux")]
    let bytes = nix::sys::sysinfo::sysinfo()
        .map_err(|_| "Memory size unavailable.")?
        .ram_total();
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    return Ok(format!(
        "The system reports {:.1} gibibytes of RAM.",
        bytes as f64 / 1073741824.0
    ));
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    Err("Memory size unavailable.".into())
}

pub(super) fn load() -> Result<String, String> {
    let mut value = 0.0;
    // SAFETY: the destination has space for one double and the count is one.
    let count = unsafe { nix::libc::getloadavg(&mut value, 1) };
    if count != 1 || !value.is_finite() || value < 0.0 {
        return Err("Load average unavailable.".into());
    }
    Ok(format!("The one minute load average is {value:.2}."))
}

fn elapsed() -> Result<i64, String> {
    #[cfg(target_os = "macos")]
    return Local::now()
        .timestamp()
        .checked_sub(mac::number(c"kern.boottime")? as i64)
        .filter(|v| *v >= 0)
        .ok_or_else(|| "Boot time unavailable.".into());
    #[cfg(target_os = "linux")]
    return nix::sys::sysinfo::sysinfo()
        .map(|s| s.uptime().as_secs() as i64)
        .map_err(|_| "Uptime unavailable.".into());
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    Err("Uptime unavailable.".into())
}

pub(super) fn uptime(when: bool) -> Result<String, String> {
    let seconds = elapsed()?;
    if when {
        let t = Local
            .timestamp_opt(Local::now().timestamp() - seconds, 0)
            .single()
            .ok_or("Boot time unavailable.")?;
        return Ok(t
            .format("The last boot was %B %-d, %Y at %-I:%M %p.")
            .to_string());
    }
    if seconds < 60 {
        return Ok("The system has been up for under a minute.".into());
    }
    let minutes = seconds / 60;
    let hours = minutes / 60;
    let mut parts = vec![];
    for (n, unit) in [
        (hours / 24, "day"),
        (hours % 24, "hour"),
        (minutes % 60, "minute"),
    ] {
        if n != 0 {
            parts.push(format!("{n} {unit}{}", if n == 1 { "" } else { "s" }));
        }
    }
    Ok(format!("Uptime is {}.", parts.join(", ")))
}

#[cfg(target_os = "macos")]
pub(super) fn displays() -> Result<String, String> {
    #[link(name = "CoreGraphics", kind = "framework")]
    extern "C" {
        fn CGGetActiveDisplayList(max: u32, displays: *mut u32, count: *mut u32) -> i32;
    }
    let mut count = 0;
    // SAFETY: a null display array requests only the active count.
    let rc = unsafe { CGGetActiveDisplayList(0, std::ptr::null_mut(), &mut count) };
    if rc != 0 {
        return Err("Display count unavailable.".into());
    }
    Ok(format!(
        "This Mac has {count} active display{}.",
        if count == 1 { "" } else { "s" }
    ))
}

#[cfg(not(target_os = "macos"))]
pub(super) fn displays() -> Result<String, String> {
    Err("Display count is available on macOS.".into())
}

pub(super) fn battery(source: bool) -> Result<String, String> {
    #[cfg(target_os = "macos")]
    return parse_battery(&mac::power_status()?, source);
    #[cfg(not(target_os = "macos"))]
    {
        let _ = source;
        Err("Power source and battery level are available on macOS.".into())
    }
}

#[cfg(any(target_os = "macos", test))]
fn parse_battery(text: &str, source: bool) -> Result<String, String> {
    let power = match text.lines().next().unwrap_or("").trim() {
        "Now drawing from 'AC Power'" => "AC power",
        "Now drawing from 'Battery Power'" => "battery power",
        "Now drawing from 'UPS Power'" => "a UPS",
        _ => return Err("Power source unavailable.".into()),
    };
    if source {
        return Ok(format!("Your Mac is on {power}."));
    }
    let pct = text
        .lines()
        .find(|line| line.trim_start().starts_with("-InternalBattery-"))
        .and_then(|line| line.split_once('%'))
        .and_then(|(head, _)| head.split_whitespace().last())
        .and_then(|v| v.parse::<u8>().ok())
        .filter(|v| *v <= 100)
        .ok_or("Internal battery level unavailable.")?;
    Ok(format!("Battery at {pct} percent, on {power}."))
}

#[cfg(target_os = "macos")]
mod mac {
    use std::ffi::CStr;
    use std::process::{Command, Stdio};
    use std::time::{Duration, Instant};

    fn read(key: &CStr) -> Result<Vec<u8>, String> {
        let mut bytes = vec![0u8; 256];
        let mut n = bytes.len();
        // SAFETY: key is nul terminated, the destination length is n, and
        // the null input parameter prevents writing to sysctl.
        let rc = unsafe {
            nix::libc::sysctlbyname(
                key.as_ptr(),
                bytes.as_mut_ptr().cast(),
                &mut n,
                std::ptr::null_mut(),
                0,
            )
        };
        if rc != 0 || n > bytes.len() {
            return Err("System information unavailable.".into());
        }
        bytes.truncate(n);
        Ok(bytes)
    }
    pub(super) fn number(key: &CStr) -> Result<u64, String> {
        // hw.memsize is u64. On 64-bit macOS the first field of
        // kern.boottime's timeval is time_t in seconds since 1970.
        let bytes = read(key)?;
        let word = bytes.first_chunk::<8>().ok_or("Invalid system counter.")?;
        Ok(u64::from_ne_bytes(*word))
    }
    pub(super) fn text(key: &CStr) -> Result<String, String> {
        let bytes = read(key)?;
        let text = CStr::from_bytes_until_nul(&bytes)
            .ok()
            .and_then(|s| s.to_str().ok())
            .filter(|s| !s.is_empty() && !s.chars().any(char::is_control))
            .ok_or("Invalid system information.")?;
        Ok(text.into())
    }

    pub(super) fn power_status() -> Result<String, String> {
        let start = Instant::now();
        let mut child = Command::new("/usr/bin/pmset")
            .args(["-g", "batt"])
            .env_clear()
            .env("LC_ALL", "C")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|_| "Could not query power status.")?;
        loop {
            match child.try_wait() {
                Ok(Some(_)) => break,
                Ok(None) if start.elapsed() < Duration::from_millis(500) => {
                    std::thread::sleep(Duration::from_millis(2))
                }
                _ => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err("Power status timed out.".into());
                }
            }
        }
        let out = child
            .wait_with_output()
            .map_err(|_| "Could not read power status.")?;
        if !out.status.success() {
            return Err("Power status unavailable.".into());
        }
        String::from_utf8(out.stdout).map_err(|_| "Invalid power status.".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn avoid_inventing_battery_level_or_speaking_other_output() {
        let desktop = "Now drawing from 'AC Power'";
        assert!(parse_battery(desktop, false).is_err());
        assert_eq!(
            parse_battery(desktop, true).unwrap(),
            "Your Mac is on AC power."
        );
        let laptop =
            "Now drawing from 'Battery Power'\n -InternalBattery-0 (id=hidden)\t61%; discharging";
        assert_eq!(
            parse_battery(laptop, false).unwrap(),
            "Battery at 61 percent, on battery power."
        );
        assert!(parse_battery(&laptop.replace("61%", "106%"), false).is_err());
        assert!(parse_battery("random text", true).is_err());
    }
    #[test]
    fn storage_units_are_decimal() {
        assert_eq!(size(1), "1 byte");
        assert_eq!(size(301_520_000_000), "301.5 gigabytes");
    }
}
