//! Cross-platform 16 kHz mono PCM16 audio capture (macOS CoreAudio `cpal`, Linux `pw-cat` /
//! `parec` / `arecord` pipe, WAV file replay, or headless silent source).

use std::collections::VecDeque;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crossbeam_channel::{bounded, Receiver, TryRecvError};
use ultra_frontend::read_audio_16k_mono;

use crate::{measure_pcm_levels, SAMPLE_RATE};

#[cfg(target_os = "macos")]
mod voice;

/// 20 ms at 16 kHz mono PCM16.
pub const PACKET_SAMPLES: usize = 320;

#[derive(Debug, Clone)]
pub struct CaptureFormat {
    pub label: String,
    pub sample_rate: u32,
    pub channels: u16,
    pub is_microphone: bool,
}

#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub id: String,
    pub name: String,
    pub is_default: bool,
}

#[derive(Debug, Clone)]
pub struct AudioPacket {
    pub pcm: Vec<i16>,
    pub rms: f32,
    pub peak: f32,
    /// Monotonic 16 kHz capture sample offset of the first sample in `pcm`.
    pub sample_offset: u64,
    /// Speech generation throughout this voice-processed packet, if any.
    pub voice_render: Option<u64>,
}

pub enum CapturePoll {
    Packet(AudioPacket),
    Wait(Duration),
    Eof,
}

enum SourceBackend {
    #[cfg(target_os = "macos")]
    Voice(Box<voice::Input>),
    Wav {
        samples: Vec<i16>,
        cursor: usize,
        paced: bool,
        next_due: Instant,
    },
    Silent,
    Stream {
        rx: Receiver<Result<Vec<i16>, String>>,
        stop: Arc<AtomicBool>,
        paused: Arc<AtomicBool>,
        dropped_chunks: Arc<AtomicU64>,
        reader: Option<JoinHandle<()>>,
        #[cfg(target_os = "macos")]
        _macos_stream: Option<cpal::Stream>,
    },
}

pub struct AudioCapture {
    backend: SourceBackend,
    pub format: CaptureFormat,
    pending: VecDeque<i16>,
    muted: bool,
    sample_cursor: u64,
}

impl AudioCapture {
    /// Open live microphone, WAV file replay, or silent headless source.
    pub fn open(
        wav_file: Option<&Path>,
        device: Option<&str>,
        no_audio: bool,
        paced_wav: bool,
    ) -> Result<Self, String> {
        if let Some(path) = wav_file {
            let pcm = read_audio_16k_mono(path)
                .map_err(|e| format!("failed to read WAV {}: {e}", path.display()))?;
            let label = format!(
                "WAV ({})",
                path.file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("audio.wav")
            );
            return Ok(Self {
                backend: SourceBackend::Wav {
                    samples: pcm,
                    cursor: 0,
                    paced: paced_wav,
                    next_due: Instant::now(),
                },
                format: CaptureFormat {
                    label,
                    sample_rate: SAMPLE_RATE,
                    channels: 1,
                    is_microphone: false,
                },
                pending: VecDeque::new(),
                muted: false,
                sample_cursor: 0,
            });
        }

        if no_audio {
            return Ok(Self {
                backend: SourceBackend::Silent,
                format: CaptureFormat {
                    label: "Headless (keyboard input only)".into(),
                    sample_rate: SAMPLE_RATE,
                    channels: 1,
                    is_microphone: false,
                },
                pending: VecDeque::new(),
                muted: false,
                sample_cursor: 0,
            });
        }

        #[cfg(target_os = "macos")]
        {
            open_macos_mic(device)
        }

        #[cfg(not(target_os = "macos"))]
        {
            open_linux_mic(device)
        }
    }

    pub fn set_muted(&mut self, muted: bool) {
        #[cfg(target_os = "macos")]
        if let SourceBackend::Voice(input) = &mut self.backend {
            if self.muted != muted {
                input.toggle_mute();
            }
        }
        self.muted = muted;
        if let SourceBackend::Stream { paused, .. } = &self.backend {
            paused.store(muted, Ordering::Release);
        }
    }

    pub fn is_muted(&self) -> bool {
        self.muted
    }

    /// Number of raw capture chunks dropped due to downstream backpressure (D2 / `mic.gap`).
    pub fn dropped_chunks(&self) -> u64 {
        match &self.backend {
            #[cfg(target_os = "macos")]
            SourceBackend::Voice(input) => input.dropped(),
            SourceBackend::Stream { dropped_chunks, .. } => dropped_chunks.load(Ordering::Relaxed),
            _ => 0,
        }
    }

    /// Current monotonic 16 kHz capture sample counter.
    pub fn sample_cursor(&self) -> u64 {
        self.sample_cursor
    }

    pub fn poll(&mut self) -> Result<CapturePoll, String> {
        match &mut self.backend {
            #[cfg(target_os = "macos")]
            SourceBackend::Voice(input) => Ok(input.poll(&mut self.sample_cursor)),
            SourceBackend::Silent => Ok(CapturePoll::Wait(Duration::from_millis(20))),
            SourceBackend::Wav {
                samples,
                cursor,
                paced,
                next_due,
            } => {
                if *cursor >= samples.len() {
                    return Ok(CapturePoll::Eof);
                }
                if *paced {
                    let now = Instant::now();
                    if now < *next_due {
                        return Ok(CapturePoll::Wait(*next_due - now));
                    }
                    *next_due = now + Duration::from_millis(20);
                }
                let end = (*cursor + PACKET_SAMPLES).min(samples.len());
                let mut pcm = samples[*cursor..end].to_vec();
                *cursor = end;
                if self.muted {
                    pcm.fill(0);
                }
                let sample_offset = self.sample_cursor;
                self.sample_cursor += pcm.len() as u64;
                let (rms, peak) = measure_pcm_levels(&pcm);
                Ok(CapturePoll::Packet(AudioPacket {
                    pcm,
                    rms,
                    peak,
                    sample_offset,
                    voice_render: None,
                }))
            }
            SourceBackend::Stream { rx, .. } => {
                let mut disconnected = false;
                while self.pending.len() < PACKET_SAMPLES {
                    match rx.try_recv() {
                        Ok(Ok(chunk)) => self.pending.extend(chunk),
                        Ok(Err(e)) => return Err(e),
                        Err(TryRecvError::Empty) => break,
                        Err(TryRecvError::Disconnected) => {
                            disconnected = true;
                            break;
                        }
                    }
                }
                if self.pending.len() >= PACKET_SAMPLES {
                    let mut pcm: Vec<i16> = self.pending.drain(..PACKET_SAMPLES).collect();
                    if self.muted {
                        pcm.fill(0);
                    }
                    let sample_offset = self.sample_cursor;
                    self.sample_cursor += pcm.len() as u64;
                    let (rms, peak) = measure_pcm_levels(&pcm);
                    Ok(CapturePoll::Packet(AudioPacket {
                        pcm,
                        rms,
                        peak,
                        sample_offset,
                        voice_render: None,
                    }))
                } else if disconnected {
                    if self.pending.is_empty() {
                        Ok(CapturePoll::Eof)
                    } else {
                        // Flush final 1..319 sample tail cleanly on EOF (F22 / A04).
                        let mut pcm: Vec<i16> = self.pending.drain(..).collect();
                        if self.muted {
                            pcm.fill(0);
                        }
                        let sample_offset = self.sample_cursor;
                        self.sample_cursor += pcm.len() as u64;
                        let (rms, peak) = measure_pcm_levels(&pcm);
                        Ok(CapturePoll::Packet(AudioPacket {
                            pcm,
                            rms,
                            peak,
                            sample_offset,
                            voice_render: None,
                        }))
                    }
                } else {
                    Ok(CapturePoll::Wait(Duration::from_millis(10)))
                }
            }
        }
    }
}

impl Drop for AudioCapture {
    fn drop(&mut self) {
        if let SourceBackend::Stream { stop, reader, .. } = &mut self.backend {
            stop.store(true, Ordering::Release);
            if let Some(h) = reader.take() {
                let _ = h.join();
            }
        }
    }
}

pub fn list_input_devices() -> Vec<DeviceInfo> {
    #[cfg(target_os = "macos")]
    {
        use cpal::traits::{DeviceTrait, HostTrait};
        let host = cpal::default_host();
        let default = host.default_input_device();
        host.input_devices()
            .ok()
            .into_iter()
            .flatten()
            .filter_map(|dev| {
                let id = dev.id().ok()?.to_string();
                let name = dev.description().ok()?.name().to_owned();
                let is_default = default.as_ref().is_some_and(|d| d == &dev);
                Some(DeviceInfo {
                    id,
                    name,
                    is_default,
                })
            })
            .collect()
    }
    #[cfg(not(target_os = "macos"))]
    {
        let mut out = Vec::new();
        for tool in ["pw-cat", "parec", "arecord"] {
            if std::process::Command::new("which")
                .arg(tool)
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .status()
                .is_ok_and(|s| s.success())
            {
                out.push(DeviceInfo {
                    id: tool.to_owned(),
                    name: format!("Linux audio pipe ({tool})"),
                    is_default: out.is_empty(),
                });
            }
        }
        out
    }
}

#[cfg(not(target_os = "macos"))]
fn open_linux_mic(device: Option<&str>) -> Result<AudioCapture, String> {
    use std::io::Read;
    use std::process::{Command, Stdio};

    let candidates: [(&str, Vec<String>); 3] = [
        (
            "pw-cat",
            vec![
                "--record".into(),
                "--raw".into(),
                "--rate".into(),
                "16000".into(),
                "--channels".into(),
                "1".into(),
                "--format".into(),
                "s16".into(),
                "-".into(),
            ],
        ),
        (
            "parec",
            vec![
                "--raw".into(),
                "--rate=16000".into(),
                "--channels=1".into(),
                "--format=s16le".into(),
            ],
        ),
        (
            "arecord",
            vec![
                "-q".into(),
                "-t".into(),
                "raw".into(),
                "-f".into(),
                "S16_LE".into(),
                "-r".into(),
                "16000".into(),
                "-c".into(),
                "1".into(),
            ],
        ),
    ];

    let found = candidates.into_iter().find(|(bin, _)| {
        Command::new("which")
            .arg(bin)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
    });

    let Some((bin, mut args)) = found else {
        // Headless fallback if no mic utility is installed on server.
        return Ok(AudioCapture {
            backend: SourceBackend::Silent,
            format: CaptureFormat {
                label: "Headless (no Linux mic utility; press 'i' to type)".into(),
                sample_rate: SAMPLE_RATE,
                channels: 1,
                is_microphone: false,
            },
            pending: VecDeque::new(),
            muted: false,
            sample_cursor: 0,
        });
    };

    if let Some(dev) = device {
        match bin {
            "pw-cat" => {
                args.insert(1, "--target".into());
                args.insert(2, dev.to_owned());
            }
            "parec" => args.push(format!("--device={dev}")),
            "arecord" => {
                args.push("-D".into());
                args.push(dev.to_owned());
            }
            _ => {}
        }
    }

    let mut child = Command::new(bin)
        .args(&args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("failed to launch '{bin}': {e}"))?;

    let mut stdout = child
        .stdout
        .take()
        .ok_or_else(|| format!("'{bin}' stdout unavailable"))?;

    let (tx, rx) = bounded::<Result<Vec<i16>, String>>(256);
    let stop = Arc::new(AtomicBool::new(false));
    let paused = Arc::new(AtomicBool::new(false));
    let dropped_chunks = Arc::new(AtomicU64::new(0));
    let stop_r = Arc::clone(&stop);
    let paused_r = Arc::clone(&paused);
    let dropped_r = Arc::clone(&dropped_chunks);

    let reader = thread::spawn(move || {
        let mut raw = [0u8; PACKET_SAMPLES * 2];
        while !stop_r.load(Ordering::Acquire) {
            let mut read = 0usize;
            while read < raw.len() {
                match stdout.read(&mut raw[read..]) {
                    Ok(0) => {
                        let _ = child.kill();
                        let _ = child.wait();
                        return;
                    }
                    Ok(n) => read += n,
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(e) => {
                        let _ = tx.try_send(Err(format!("mic read error: {e}")));
                        let _ = child.kill();
                        let _ = child.wait();
                        return;
                    }
                }
            }
            if paused_r.load(Ordering::Acquire) {
                continue;
            }
            let mut pcm = Vec::with_capacity(PACKET_SAMPLES);
            for i in 0..(raw.len() / 2) {
                pcm.push(i16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]));
            }
            if tx.try_send(Ok(pcm)).is_err() {
                dropped_r.fetch_add(1, Ordering::Relaxed);
                continue;
            }
        }
        let _ = child.kill();
        let _ = child.wait();
    });

    Ok(AudioCapture {
        backend: SourceBackend::Stream {
            rx,
            stop,
            paused,
            dropped_chunks,
            reader: Some(reader),
        },
        format: CaptureFormat {
            label: format!("Linux mic ({bin})"),
            sample_rate: SAMPLE_RATE,
            channels: 1,
            is_microphone: true,
        },
        pending: VecDeque::new(),
        muted: false,
        sample_cursor: 0,
    })
}

#[cfg(target_os = "macos")]
fn open_macos_mic(device_id: Option<&str>) -> Result<AudioCapture, String> {
    use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
    use ultra_frontend::Resampler16k;

    let host = cpal::default_host();
    let device = if let Some(id) = device_id {
        let parsed = id
            .parse::<cpal::DeviceId>()
            .map_err(|e| format!("invalid device ID '{id}': {e}"))?;
        host.device_by_id(&parsed)
            .ok_or_else(|| format!("input device '{id}' unavailable"))?
    } else {
        host.default_input_device()
            .ok_or_else(|| "no default CoreAudio microphone found".to_owned())?
    };

    let config = device
        .default_input_config()
        .map_err(|e| format!("CoreAudio input config error: {e}"))?;
    let in_rate = config.sample_rate();
    let channels = config.channels() as usize;
    let sample_fmt = config.sample_format();
    let dev_name = device
        .description()
        .map(|d| d.name().to_owned())
        .unwrap_or_else(|_| "CoreAudio Mic".into());

    let (mut prod, mut cons) = rtrb::RingBuffer::<i16>::new((in_rate as usize).max(16_000) * 2);
    let stop = Arc::new(AtomicBool::new(false));
    let paused = Arc::new(AtomicBool::new(false));
    let paused_cb = Arc::clone(&paused);

    let err_fn = |err: cpal::Error| {
        let _ = err;
    };

    let stream = match sample_fmt {
        cpal::SampleFormat::F32 => device
            .build_input_stream(
                config.into(),
                move |data: &[f32], _| {
                    if paused_cb.load(Ordering::Relaxed) {
                        return;
                    }
                    for frame in data.chunks(channels.max(1)) {
                        let sum: f32 = frame.iter().copied().sum();
                        let mono = (sum / frame.len().max(1) as f32).clamp(-1.0, 1.0);
                        let s = (mono * 32767.0) as i16;
                        let _ = prod.push(s);
                    }
                },
                err_fn,
                None,
            )
            .map_err(|e| format!("CoreAudio build_input_stream failed: {e}"))?,
        cpal::SampleFormat::I16 => device
            .build_input_stream(
                config.into(),
                move |data: &[i16], _| {
                    if paused_cb.load(Ordering::Relaxed) {
                        return;
                    }
                    for frame in data.chunks(channels.max(1)) {
                        let sum: i32 = frame.iter().map(|&s| i32::from(s)).sum();
                        let mono = (sum / frame.len().max(1) as i32) as i16;
                        let _ = prod.push(mono);
                    }
                },
                err_fn,
                None,
            )
            .map_err(|e| format!("CoreAudio build_input_stream failed: {e}"))?,
        other => {
            return Err(format!(
                "unsupported CoreAudio input sample format: {other:?}"
            ));
        }
    };
    stream
        .play()
        .map_err(|e| format!("CoreAudio mic start failed: {e}"))?;

    let (tx, rx) = bounded::<Result<Vec<i16>, String>>(256);
    let dropped_chunks = Arc::new(AtomicU64::new(0));
    let stop_r = Arc::clone(&stop);
    let dropped_r = Arc::clone(&dropped_chunks);
    let reader = thread::spawn(move || {
        let mut resampler = Resampler16k::new(in_rate).ok();
        let mut native_buf = Vec::with_capacity(1024);
        while !stop_r.load(Ordering::Acquire) {
            native_buf.clear();
            while native_buf.len() < 960 {
                match cons.pop() {
                    Ok(s) => native_buf.push(s),
                    Err(_) => break,
                }
            }
            if native_buf.is_empty() {
                thread::sleep(Duration::from_millis(4));
                continue;
            }
            let out_16k = if in_rate == SAMPLE_RATE {
                native_buf.clone()
            } else if let Some(rs) = resampler.as_mut() {
                rs.push(&native_buf)
            } else {
                Vec::new()
            };
            if !out_16k.is_empty() && tx.try_send(Ok(out_16k)).is_err() {
                dropped_r.fetch_add(1, Ordering::Relaxed);
            }
        }
    });

    Ok(AudioCapture {
        backend: SourceBackend::Stream {
            rx,
            stop,
            paused,
            dropped_chunks,
            reader: Some(reader),
            _macos_stream: Some(stream),
        },
        format: CaptureFormat {
            label: format!("CoreAudio ({dev_name} @ {in_rate}Hz)"),
            sample_rate: in_rate,
            channels: channels as u16,
            is_microphone: true,
        },
        pending: VecDeque::new(),
        muted: false,
        sample_cursor: 0,
    })
}
