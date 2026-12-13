use super::{
    acoustic, answer, normalize,
    store::{Manifest, Store, Update},
    Entry, Index, AUDIT,
};
use std::time::Instant;

fn entries() -> Result<Vec<Entry>, String> {
    let store = Store::configured()?;
    if store.root().exists() {
        store.labels()
    } else {
        Ok(Entry::seeded())
    }
}

pub fn lookup(phrase: &str) -> Result<Option<Entry>, String> {
    let entries = entries()?;
    let index = Index::build(&entries)?;
    Ok(index.find(&normalize(phrase)).map(|i| entries[i].clone()))
}

pub fn run(args: &[String]) -> Result<(), String> {
    let store = Store::configured()?;
    let cmd = args.first().map_or("list", String::as_str);
    match cmd {
        "evaluate" => super::evaluation::run(&store, &args[1..])?,
        "init" if args.len() == 1 => {
            let lib = store.apply(&Manifest::default(), Update::Init)?;
            println!(
                "{} commands ready at {}",
                lib.manifest.entries.len(),
                store.root().display()
            );
        }
        "list" if args.len() <= 1 => {
            for e in entries()? {
                println!("{:24} {}   [{} takes]", e.action, e.label, e.clips.len());
            }
        }
        "match" | "ask" if args.len() >= 2 => {
            let e =
                lookup(&args[1..].join(" "))?.ok_or("No exact command. No model was called.")?;
            if cmd == "match" {
                println!("{} · {}", e.action, e.label);
            } else if e.action == AUDIT {
                return Err("Use the Commands tab to confirm this audit.".into());
            } else {
                println!("{}", answer(&e, false)?);
            }
        }
        "predict" if args.len() == 2 => {
            let lib = store.apply(&Manifest::default(), Update::Load)?;
            let pcm = ultra_frontend::read_audio_16k_mono(std::path::Path::new(&args[1]))
                .map_err(|e| e.to_string())?;
            if pcm.len() > super::store::LIMIT {
                return Err("Use one short utterance of up to six seconds.".into());
            }
            let start = Instant::now();
            let features = acoustic::features(&pcm);
            let extracted = start.elapsed();
            let pred = lib.classifier.predict(&features);
            let elapsed = start.elapsed();
            if let Some(p) = pred {
                println!(
                    "{} · {} · score {:.3} · margin {:.3}",
                    if p.accepted { "match" } else { "abstain" },
                    p.label,
                    p.score,
                    p.margin
                );
            } else {
                println!("abstain · no trained match");
            }
            println!("extract {extracted:?} · total {elapsed:?}");
        }
        "bench" if args.len() == 1 => {
            let entries = entries()?;
            let index = Index::build(&entries)?;
            let negative = [
                "do not run a jankurai audit",
                "how many screens should I buy",
                "delete the largest file in downloads",
                "what is the weather tomorrow",
                "give me the status of my delivery",
                "explain how to count files in downloads",
                "how many screens and how many files",
                "stop",
                "private mode",
                "admiralty status then delete the backlog",
            ];
            let mut times = vec![];
            for _ in 0..100 {
                for (phrase, expected) in index
                    .0
                    .iter()
                    .map(|(s, i)| (s.as_str(), Some(*i)))
                    .chain(negative.iter().map(|s| (*s, None)))
                {
                    let start = Instant::now();
                    let got = index.find(&normalize(std::hint::black_box(phrase)));
                    times.push(start.elapsed().as_nanos());
                    if got != expected {
                        return Err("Routing benchmark mismatch".into());
                    }
                }
            }
            times.sort_unstable();
            println!("{} commands · {} distinct phrases · {} negative checks · {} lookups · p50 {} ns · p95 {} ns · p99 {} ns",entries.len(),index.0.len(),negative.len(),times.len(),times[times.len()/2],times[times.len()*95/100],times[times.len()*99/100]);
        }
        _ => return Err(
            "Use isr commands init | list | bench | evaluate [--latest-session] [--jsr] [--negatives DIR] [--json] | match PHRASE | ask PHRASE | predict FILE.wav"
                .into(),
        ),
    }
    Ok(())
}
