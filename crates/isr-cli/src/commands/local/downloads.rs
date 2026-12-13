//! One shallow directory scan with a hard entry limit, cooperative time
//! budget, no file contents, and at most three retained names.
use super::system::size;
use nix::dir::{Dir, Type};
use nix::errno::Errno;
use nix::fcntl::{AtFlags, OFlag};
use nix::sys::stat::{fstatat, Mode, SFlag};
use std::os::fd::AsRawFd;
use std::path::Path;
use std::time::{Duration, Instant};

const UNAVAILABLE: &str = "I couldn't read Downloads. Check folder access.";
const LIMIT: usize = 32_768;
const BUDGET: Duration = Duration::from_millis(500);

#[derive(Clone, Copy)]
pub(super) enum Query {
    Count,
    Folders,
    Size,
    Largest(usize),
    Recent(usize),
    Large,
    Audio,
    Video,
    Images,
    Pdf,
    Archives,
}

impl Query {
    fn category(self) -> (&'static str, &'static [&'static str]) {
        match self {
            Self::Audio => (
                "audio file",
                &[
                    "wav", "mp3", "aac", "m4a", "flac", "ogg", "opus", "aiff", "aif",
                ],
            ),
            Self::Video => (
                "video",
                &["mp4", "mov", "m4v", "mkv", "webm", "avi", "mpg", "mpeg"],
            ),
            Self::Images => (
                "image",
                &[
                    "png", "jpg", "jpeg", "heic", "gif", "tiff", "tif", "webp", "svg", "avif",
                ],
            ),
            Self::Pdf => ("PDF", &["pdf"]),
            Self::Archives => (
                "archive",
                &["zip", "tar", "gz", "rar", "7z", "bz2", "xz", "tgz", "zst"],
            ),
            Self::Folders => ("folder", &[]),
            _ => ("file", &[]),
        }
    }
}

pub(super) fn answer(query: Query) -> Result<String, String> {
    scan(&isr_core::config::home_dir(), query, LIMIT)
}

fn scan(home: &Path, query: Query, limit: usize) -> Result<String, String> {
    let start = Instant::now();
    if !home.is_absolute() {
        return Err(UNAVAILABLE.into());
    }
    let flags = OFlag::O_DIRECTORY | OFlag::O_NOFOLLOW | OFlag::O_CLOEXEC;
    let parent = Dir::open(home, flags, Mode::empty()).map_err(|_| UNAVAILABLE)?;
    let mut dir = Dir::openat(Some(parent.as_raw_fd()), "Downloads", flags, Mode::empty())
        .map_err(|_| UNAVAILABLE)?;
    let fd = Some(dir.as_raw_fd());
    let (kind, extensions) = query.category();
    let mut count = 0;
    let mut total = 0u64;
    let mut top = Vec::with_capacity(4);
    for (i, entry) in dir.iter().enumerate() {
        if i >= limit || start.elapsed() > BUDGET {
            return Err("Downloads is too large or slow for a quick count.".into());
        }
        let entry = entry.map_err(|_| UNAVAILABLE)?;
        let name = entry.file_name().to_bytes();
        if name.starts_with(b".") {
            continue;
        }
        let mut ty = entry.file_type();
        let mut bytes = 0;
        let mut modified = (0, 0);
        if ty.is_none()
            || matches!(
                query,
                Query::Size | Query::Largest(_) | Query::Recent(_) | Query::Large
            )
        {
            // Hold the folder descriptor throughout enumeration. Even if a
            // file is replaced during a scan, the lookup never follows links.
            let s = match fstatat(fd, entry.file_name(), AtFlags::AT_SYMLINK_NOFOLLOW) {
                Ok(s) => s,
                Err(Errno::ENOENT) => continue,
                Err(_) => return Err(UNAVAILABLE.into()),
            };
            let mode = SFlag::from_bits_truncate(s.st_mode) & SFlag::S_IFMT;
            ty = match mode {
                SFlag::S_IFDIR => Some(Type::Directory),
                SFlag::S_IFREG => Some(Type::File),
                _ => continue,
            };
            bytes = u64::try_from(s.st_size).map_err(|_| UNAVAILABLE)?;
            modified = (s.st_mtime, s.st_mtime_nsec);
        }
        if matches!(query, Query::Folders) {
            count += usize::from(ty == Some(Type::Directory));
            continue;
        }
        if ty != Some(Type::File) {
            continue;
        }
        if !extensions.is_empty() {
            let Some(dot) = name.iter().rposition(|b| *b == b'.') else {
                continue;
            };
            let suffix = &name[dot + 1..];
            if !extensions
                .iter()
                .any(|ext| suffix.eq_ignore_ascii_case(ext.as_bytes()))
            {
                continue;
            }
        }
        if matches!(query, Query::Large) && bytes <= 1_000_000_000 {
            continue;
        }
        count += 1;
        if matches!(query, Query::Size) {
            total = total.checked_add(bytes).ok_or(UNAVAILABLE)?;
        }
        if let Query::Largest(n) | Query::Recent(n) = query {
            let rank = if matches!(query, Query::Recent(_)) {
                modified
            } else {
                (bytes as i64, 0)
            };
            let pos = top.partition_point(|(r, _, _)| *r >= rank);
            if pos < n {
                top.insert(pos, (rank, name.to_owned(), bytes));
                top.truncate(n);
            }
        }
    }
    match query {
        Query::Largest(_) | Query::Recent(_) if top.is_empty() => {
            Ok("I found no files directly in Downloads.".into())
        }
        Query::Largest(_) | Query::Recent(_) => {
            let prefix = if matches!(query, Query::Recent(_)) {
                "Last modified"
            } else {
                "Largest"
            };
            let names = top
                .iter()
                .map(|(_, name, bytes)| format!("{}, {}", speakable(name), size(*bytes)))
                .collect::<Vec<_>>()
                .join(". ");
            Ok(format!("{prefix} in Downloads. {names}."))
        }
        Query::Size => Ok(format!(
            "Top-level files in Downloads total {}.",
            size(total)
        )),
        _ => {
            let plural = if count == 1 { "" } else { "s" };
            let filter = if matches!(query, Query::Large) {
                " over one gigabyte"
            } else {
                ""
            };
            Ok(format!(
                "{count} {kind}{plural}{filter} directly in Downloads."
            ))
        }
    }
}

fn speakable(bytes: &[u8]) -> String {
    let name: String = String::from_utf8_lossy(bytes)
        .chars()
        .take(48)
        .map(|c| {
            if c.is_alphanumeric() || matches!(c, '.' | '-' | '_') {
                c
            } else {
                ' '
            }
        })
        .collect();
    let name = name.split_whitespace().collect::<Vec<_>>().join(" ");
    if name.is_empty() {
        "Unnamed file".into()
    } else {
        name
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::os::unix::fs::symlink;

    #[test]
    fn shallow_counts_skip_links_hidden_and_nested_files_and_bound_work() {
        let home = tempfile::tempdir().unwrap();
        let dir = home.path().join("Downloads");
        fs::create_dir_all(dir.join("nested")).unwrap();
        for (name, n) in [
            ("visible.PDF", 5),
            ("audio.Wav", 3),
            (".hidden", 40),
            ("nested/file", 60),
            ("pdf", 1),
        ] {
            fs::write(dir.join(name), vec![0u8; n]).unwrap();
        }
        symlink(dir.join("nested/file"), dir.join("shortcut.pdf")).unwrap();
        let ask = |query| scan(home.path(), query, LIMIT).unwrap();
        assert_eq!(ask(Query::Count), "3 files directly in Downloads.");
        assert!(ask(Query::Pdf).starts_with("1 PDF "));
        assert!(ask(Query::Audio).starts_with("1 audio file "));
        assert!(ask(Query::Folders).starts_with("1 folder "));
        assert!(ask(Query::Size).contains("9 bytes"));
        assert_eq!(
            ask(Query::Largest(1)),
            "Largest in Downloads. visible.PDF, 5 bytes."
        );
        assert_eq!(
            ask(Query::Largest(3)),
            "Largest in Downloads. visible.PDF, 5 bytes. audio.Wav, 3 bytes. pdf, 1 byte."
        );
        assert!(scan(home.path(), Query::Count, 2).is_err());
    }

    #[test]
    fn latest_uses_mtime_and_never_returns_terminal_controls() {
        let home = tempfile::tempdir().unwrap();
        let dir = home.path().join("Downloads");
        fs::create_dir(&dir).unwrap();
        assert!(scan(home.path(), Query::Largest(1), LIMIT)
            .unwrap()
            .contains("no files"));
        let older = fs::File::create(dir.join("old")).unwrap();
        older
            .set_modified(std::time::UNIX_EPOCH + Duration::from_secs(1_000_000_000))
            .unwrap();
        fs::write(dir.join("report\n\x1b[2J.pdf"), b"ok").unwrap();
        let latest = scan(home.path(), Query::Recent(1), LIMIT).unwrap();
        assert!(!latest.contains("old") && latest.contains("report"));
        assert!(!latest.chars().any(char::is_control));
        assert!(speakable(&[b'1'; 200]).len() <= 48);
    }

    #[test]
    fn never_follows_a_replaced_downloads_folder() {
        let home = tempfile::tempdir().unwrap();
        symlink(home.path(), home.path().join("Downloads")).unwrap();
        assert!(scan(home.path(), Query::Count, LIMIT).is_err());
    }
}
