//! Fixed, read-only actions. The caller dispatches only IDs on a worker.
//! Neither file names nor command arguments come from a transcript.
use super::Spec;
use chrono::{Local, Utc};

mod downloads;
mod system;

/// A close ASR reading needs independent agreement on the sound. Keep
/// names, custom actions, network access and audit writes out of this path.
pub(super) fn safe_on_agreement(id: &str) -> bool {
    matches!(
        id,
        "downloads.count"
            | "downloads.folders"
            | "downloads.size"
            | "downloads.large"
            | "downloads.audio"
            | "downloads.video"
            | "downloads.images"
            | "downloads.pdf"
            | "downloads.archives"
            | "storage.free"
            | "storage.playground"
            | "storage.mounted"
            | "system.cores"
            | "system.memory"
            | "system.chip"
            | "system.version"
            | "system.load"
            | "system.uptime"
            | "system.boot"
            | "system.displays"
            | "power.battery"
            | "power.source"
            | "clock.local"
            | "clock.date"
            | "clock.utc"
            | "clock.offset"
    )
}

// Define each route and its examples together, so an added command cannot
// appear in the tutor without also having an implementation.
macro_rules! commands {
    ($($id:literal => $handler:expr, [$name:literal $(, $alias:literal)* $(,)?];)*) => {
        pub(super) const SPECS: &[Spec] = &[
            $(Spec { id: $id, label: $name, phrases: &[$($alias),*] },)*
        ];
        pub(super) fn answer(id: &str) -> Result<String,String> {
            match id {
                $($id => $handler,)*
                _ => Err("Unknown local command.".into()),
            }
        }
    };
}

use downloads::Query;
use system::Volume;

// JSR sometimes splits compound words, especially "down loads". Register
// complete Downloads-specific alternatives without changing other utterances.
commands! {
    "downloads.count" => downloads::answer(Query::Count), [
        "How many files are in Downloads", "how many files in downloads",
        "how many files are in my downloads", "how many files are in my downloads folder",
        "how many files do i have in downloads", "how many files are in the downloads folder",
        "count files in downloads", "count my downloads", "number of files in downloads",
        "downloads file count", "count the files in my downloads folder",
        "how many files are in down loads", "how many files in down loads",
        "how many files are in my down loads", "count files in down loads",
        "how many files are in my down loads folder", "how many files are there in downloads",
        "how many files are in downloads/", "number of files in downloads/",
        "how many files in downloads/", "how many files are in the download folder",
        "how many files are in my download folder", "how many files do i have in my downloads folder",
        "count the files in downloads", "how many downloads do i have",
        "how many files are in dun loads", "how many files are in dunloads",
        "how many files in dun loads", "count files in dun loads",
    ];
    "downloads.folders" => downloads::answer(Query::Folders), [
        "How many folders are in Downloads", "count folders in downloads",
        "how many directories in downloads", "how many folders are in my downloads folder",
        "how many folders are in down loads", "count folders in down loads",
        "how many folders are in dun loads", "how many folders are in dunloads",
    ];
    "downloads.size" => downloads::answer(Query::Size), [
        "How big is my Downloads folder", "how big is downloads", "downloads size",
        "how much space do my downloads take up", "how much space is downloads using",
        "how much storage does my downloads folder use", "size of downloads",
        "how big is my down loads folder", "how big is my download folder",
        "downloads folder size", "how much space is my downloads folder using",
        "how big is my dun loads folder", "how big is my dunloads folder",
    ];
    "downloads.biggest" => downloads::answer(Query::Largest(1)), [
        "What is the largest file in Downloads", "biggest file in downloads",
        "whats the biggest file in my downloads", "largest file in downloads",
        "what is my largest download", "show the largest file in downloads",
        "what is the largest file in down loads", "largest file in down loads",
        "what is the largest file in my downloads folder", "what is the biggest file in downloads",
        "what is the largest file in dun loads", "what is the largest file in dunloads",
    ];
    "downloads.largest" => downloads::answer(Query::Largest(3)), [
        "What are the largest files in Downloads", "largest files in downloads",
        "what are the biggest files in my downloads", "show largest files in downloads",
        "show the largest files in downloads", "list my biggest downloads",
        "three largest files in downloads", "top three largest files in downloads",
        "top 3 largest files in downloads", "what are the three biggest files in downloads",
        "list the largest files in my downloads folder", "biggest files in downloads",
        "what are the largest files in down loads", "largest files in down loads",
        "what are the largest files in my downloads folder", "largest files in my downloads folder",
        "what are the biggest files in downloads", "largest files in downloads/",
        "show me the largest files in downloads", "list the largest files in downloads",
        "what are the top three largest files in downloads",
        "what are the largest files in dun loads", "what are the largest files in dunloads",
        "largest files in dun loads", "largest files in dunloads",
    ];
    "downloads.latest" => downloads::answer(Query::Recent(1)), [
        "What is the newest file in Downloads", "latest download", "most recent download",
        "whats my latest download", "what did i download last", "last file in downloads",
        "which download changed last",
        "what is the newest file in down loads", "latest down load",
        "what is the newest file in dun loads", "what is the newest file in dunloads",
    ];
    "downloads.recent" => downloads::answer(Query::Recent(3)), [
        "What are my latest downloads", "recent downloads", "list recent downloads",
        "show my last three downloads", "show my last 3 downloads", "newest files in downloads",
        "what are my latest down loads", "recent down loads",
        "list recent down loads",
        "what are my latest dun loads", "what are my latest dunloads",
    ];
    "downloads.large" => downloads::answer(Query::Large), [
        "How many downloads are over a gigabyte", "count downloads over one gigabyte",
        "how many files in downloads are over 1 gigabyte", "downloads over a gigabyte",
        "how many down loads are over a gigabyte", "how many down loads are over a gigabite",
        "how many dun loads are over a gigabyte", "how many dunloads are over a gigabyte",
    ];
    "downloads.audio" => downloads::answer(Query::Audio), [
        "How many audio files are in Downloads", "count audio files in downloads",
        "how many sound files in downloads", "audio file count in downloads",
        "how many audio files are in down loads", "count audio files in down loads",
        "how many audio files are in dun loads", "how many audio files are in dunloads",
    ];
    "downloads.video" => downloads::answer(Query::Video), [
        "How many videos are in Downloads", "count videos in downloads",
        "how many video files in downloads", "how many videos are in my downloads folder",
        "how many videos are in down loads", "count videos in down loads",
        "how many videos are in dun loads", "how many videos are in dunloads",
    ];
    "downloads.images" => downloads::answer(Query::Images), [
        "How many images are in Downloads", "count images in downloads",
        "how many photos in downloads", "count pictures in downloads",
        "how many images are in down loads", "count images in down loads",
        "how many images are in dun loads", "how many images are in dunloads",
        "count pictures in down loads", "count pictures in dun loads",
    ];
    "downloads.pdf" => downloads::answer(Query::Pdf), [
        "How many PDFs are in Downloads", "count pdfs in downloads",
        "how many p d f files in downloads", "count pdf files in downloads",
        "how many pdfs are in down loads", "how many p d fs are in down loads",
        "how many pdf files are in downloads", "how many p d f files are in down loads",
    ];
    "downloads.archives" => downloads::answer(Query::Archives), [
        "How many archives are in Downloads", "count compressed files in downloads",
        "how many compressed files in downloads", "count archives in downloads",
        "how many archives are in down loads", "count archives in down loads",
        "how many archives are in dun loads", "how many archives are in dunloads",
    ];
    "storage.free" => system::storage(Volume::Home), [
        "How much disk space is free", "how much storage do i have left",
        "how much storage is available", "how much free space do i have",
        "how much free space is on my mac", "how much disk space do i have left",
        "how much storage is left on my mac", "how much storage do i have",
        "how much storage is left", "how much disk space is available",
        "storage", "disk space", "free disk space", "storage status", "mac storage",
        "how much disk space do i have", "whats my storage",
        "how much storage is free", "how full is my hard drive",
        "how much space is left on my mac", "how much disk space is left",
        "how much space is left on my hard drive", "how much space do i have left",
    ];
    "storage.playground" => system::storage(Volume::Playground), [
        "How much space is left on playground", "playground storage",
        "how much free space is on playground", "how much storage is left on playground",
        "check playground storage", "playground disk space",
        "how much space is left on the playground drive", "how full is playground",
        "how much space is left on play ground", "play ground storage",
        "how much free space is on play ground", "storage on playground",
    ];
    "storage.mounted" => system::playground_status(), [
        "Is playground mounted", "is the playground drive connected",
        "check the playground mount", "is playground connected", "is playground available",
        "is play ground mounted", "is the playground mounted",
        "playground mounted", "playground mount status",
    ];
    "system.cores" => system::cores(), [
        "How many CPU cores do I have", "how many cores does this mac have",
        "how many cores do i have", "cpu core count", "how many processor cores",
        "how many c p u cores do i have", "how many cpu cores are there",
    ];
    "system.memory" => system::memory(), [
        "How much RAM do I have", "how much memory does my mac have",
        "how much memory is installed", "how much ram is installed", "total system memory",
    ];
    "system.chip" => system::chip(), [
        "What chip does my Mac have", "what cpu do i have",
        "what processor do i have", "what chip is in this mac", "which apple chip do i have",
    ];
    "system.version" => system::version(), [
        "What version of macOS am I running", "what version of mac os am i running",
        "mac os version", "macos version", "what is my operating system",
        "what operating system am i running", "what is my mac os version",
        "what version of mac o s am i running", "mac o s version",
        "what version of mac os do i have",
    ];
    "system.load" => system::load(), [
        "What is the system load", "load average", "what is the load average",
        "what is the one minute load average", "system load", "how busy is my mac",
        "the system load",
    ];
    "system.uptime" => system::uptime(false), [
        "How long has my Mac been running", "how long has the system been up",
        "computer uptime", "system uptime", "what is my uptime", "uptime",
    ];
    "system.boot" => system::uptime(true), [
        "When did my Mac last restart", "when did i last reboot",
        "when did this mac last boot", "last boot time", "when was my last restart",
        "when did my mac last re start", "when did my mac last reboot",
    ];
    "system.displays" => system::displays(), [
        "How many displays are connected to my Mac", "how many screens are on my mac",
        "how many monitors are connected to this computer", "mac display count",
        "how many screens does this mac have",
        "how many screens are on my mack",
    ];
    "power.battery" => system::battery(false), [
        "What is my battery level", "battery status", "battery percentage",
        "whats my battery percentage", "how much battery do i have left",
        "how much battery is left", "what is the battery percentage",
        "battery level", "what is my battery percentage",
        "my battery level",
    ];
    "power.source" => system::battery(true), [
        "Is my Mac plugged in", "am i running on battery", "am i plugged in",
        "power source", "is my laptop plugged in", "what is my power source",
        "is the mac plugged in", "am i on battery power",
        "my mac plugged in",
    ];
    "clock.local" => Ok(Local::now().format("It's %-I:%M %p here.").to_string()), [
        "What is the local time", "tell me the time", "local time", "what time is it here",
        "the local time",
    ];
    "clock.date" => Ok(Local::now().format("Today is %A, %B %-d, %Y.").to_string()), [
        "What is today's date", "todays date", "what day is it today", "tell me the date",
        "what is the date today", "what is the day of the week",
        "what is to days date", "to days date",
    ];
    "clock.utc" => Ok(Utc::now().format("It's %H:%M UTC on %A, %B %-d.").to_string()), [
        "What time is it in UTC", "what time is it in u t c", "utc time",
        "what is the current utc time", "what time is it in greenwich mean time",
        "what time is it in you tee see", "what time is it in you t c",
        "what time is it in greenwich meantime", "greenwich mean time",
    ];
    "clock.offset" => Ok(Local::now().format("The local offset is UTC %:z.").to_string()), [
        "What is my UTC offset", "local time offset", "what is the local time zone offset",
        "how far am i from utc",
        "what is my u t c offset",
    ];
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aliases_are_unique_and_preserve_existing_reflexes() {
        let mut keys = std::collections::HashSet::new();
        for command in super::super::specs() {
            assert!(keys.insert(command.id.to_owned()));
            for phrase in std::iter::once(command.label).chain(command.phrases.iter().copied()) {
                let key = super::super::normalize(phrase);
                assert!(isr_tools::match_reflex(&key).is_none(), "{phrase}");
                assert!(keys.insert(key), "{phrase}");
            }
        }
        assert!(answer("downloads.../anything").is_err());
        assert!(answer("clock.date").is_ok());
    }

    #[test]
    #[ignore = "Queries real local metadata. See docs/local-commands.md."]
    fn measure_local_reads() {
        'actions: for spec in SPECS {
            let mut samples = [0; 31];
            for elapsed in &mut samples {
                let start = std::time::Instant::now();
                let result = answer(spec.id);
                *elapsed = start.elapsed().as_nanos();
                if result.is_err() {
                    println!("{} unavailable", spec.id);
                    continue 'actions;
                }
            }
            let first = samples[0];
            samples.sort_unstable();
            println!(
                "{} first={first} median={} p95={} ns",
                spec.id, samples[15], samples[29]
            );
        }
    }
}
