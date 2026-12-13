//! One VoiceProcessingIO unit owns both sides of the default Mac route.
//! Supplying the actual speaker mix on bus 0 gives the voice processor its
//! echo reference. Only its processed microphone output on bus 1 reaches ISR.

use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use coreaudio::audio_unit::audio_format::LinearPcmFlags;
use coreaudio::audio_unit::render_callback::{data::NonInterleaved, Args};
use coreaudio::audio_unit::{AudioUnit, Element, IOType, SampleFormat, Scope, StreamFormat};
use objc2_audio_toolbox as au;
use objc2_core_audio_types::{AudioBuffer, AudioBufferList, AudioTimeStamp};

pub(crate) struct VoiceProcessing {
    // Field order matters. AudioUnit::drop stops, uninitializes and disposes
    // the unit before its input callback context can be released.
    unit: AudioUnit,
    mic: Arc<Microphone>,
}

struct Microphone {
    dropped: Arc<AtomicU64>,
    input: Mutex<Input>,
}

type Capture = dyn FnMut(&[f32]) + Send;

struct Input {
    unit: au::AudioUnit,
    scratch: Box<[f32]>,
    filter: Decimator,
    capture: Box<Capture>,
}

// SAFETY: The handle borrows the Send AudioUnit in VoiceProcessing. It is
// dereferenced only by the unit's input callback, under exclusive access.
// The owning unit is disposed before the callback context is released.
unsafe impl Send for Input {}

/// Render mono 48 kHz samples and consume mono 16 kHz samples. Both closures
/// run on audio threads and must keep their work bounded and nonblocking.
pub(crate) fn start(
    mut render: impl FnMut(&mut [f32]) + Send + 'static,
    capture: impl FnMut(&[f32]) + Send + 'static,
    dropped: Arc<AtomicU64>,
) -> Result<VoiceProcessing, String> {
    let error =
        |stage: &'static str| move |e: coreaudio::Error| format!("VoiceProcessingIO {stage}: {e}");
    let mut unit =
        AudioUnit::new_uninitialized(IOType::VoiceProcessingIO).map_err(error("create"))?;
    unit.set_property(
        au::kAudioOutputUnitProperty_EnableIO,
        Scope::Input,
        Element::Input,
        Some(&1_u32),
    )
    .map_err(error("enable microphone"))?;
    let format = StreamFormat {
        sample_rate: 48_000.0,
        sample_format: SampleFormat::F32,
        flags: LinearPcmFlags::IS_FLOAT
            | LinearPcmFlags::IS_PACKED
            | LinearPcmFlags::IS_NON_INTERLEAVED,
        channels: 1,
    };
    unit.set_stream_format(format, Scope::Input, Element::Output)
        .map_err(error("speaker format"))?;
    unit.set_stream_format(format, Scope::Output, Element::Input)
        .map_err(error("microphone format"))?;
    let controls = [
        (
            au::kAUVoiceIOProperty_BypassVoiceProcessing,
            0_u32,
            "bypass",
        ),
        (
            au::kAUVoiceIOProperty_VoiceProcessingEnableAGC,
            1,
            "automatic gain",
        ),
    ];
    for (id, value, name) in controls {
        unit.set_property(id, Scope::Global, Element::Input, Some(&value))
            .map_err(error(name))?;
    }
    unit.set_render_callback(move |mut args: Args<NonInterleaved<f32>>| {
        let output = args.data.channels_mut().next().ok_or(())?;
        render(output);
        Ok(())
    })
    .map_err(error("speaker callback"))?;

    // coreaudio-rs's generic input callback can resize on the audio thread
    // when the device changes its frame count. Provide fixed storage instead.
    let mic = Arc::new(Microphone {
        dropped,
        input: Mutex::new(Input {
            unit: *unit.as_ref(),
            scratch: vec![0.0; 8192].into_boxed_slice(),
            filter: Decimator::new(),
            capture: Box::new(capture),
        }),
    });
    let mut stream = VoiceProcessing { unit, mic };
    let callback = au::AURenderCallbackStruct {
        inputProc: Some(microphone_callback),
        inputProcRefCon: Arc::as_ptr(&stream.mic).cast_mut().cast(),
    };
    let unit = &mut stream.unit;
    unit.set_property(
        au::kAudioOutputUnitProperty_SetInputCallback,
        Scope::Global,
        Element::Output,
        Some(&callback),
    )
    .map_err(error("microphone callback"))?;
    unit.initialize().map_err(error("initialize"))?;
    for (id, expected, name) in
        controls
            .into_iter()
            .chain([(au::kAUVoiceIOProperty_MuteOutput, 0, "microphone mute")])
    {
        let actual: u32 = unit
            .get_property(id, Scope::Global, Element::Input)
            .map_err(error(name))?;
        if actual != expected {
            return Err(format!(
                "VoiceProcessingIO {name} is {actual}, expected {expected}"
            ));
        }
    }
    for active in [unit.input_stream_format(), unit.output_stream_format()] {
        let actual = active.map_err(error("read stream format"))?;
        if actual.sample_rate != format.sample_rate
            || actual.channels != 1
            || actual.sample_format != SampleFormat::F32
        {
            return Err(format!(
                "VoiceProcessingIO unexpected stream format {actual:?}"
            ));
        }
    }
    unit.start().map_err(error("start"))?;
    Ok(stream)
}

unsafe extern "C-unwind" fn microphone_callback(
    context: NonNull<c_void>,
    flags: NonNull<au::AudioUnitRenderActionFlags>,
    timestamp: NonNull<AudioTimeStamp>,
    bus: u32,
    frames: u32,
    _: *mut AudioBufferList,
) -> i32 {
    // SAFETY: start() registers the stable Arc allocation. VoiceProcessing's
    // field drop order keeps it alive through the final callback.
    let mic = unsafe { context.cast::<Microphone>().as_ref() };
    // Fail on re-entry without waiting for another callback.
    let status = match mic.input.try_lock() {
        Ok(mut input) => input.pull(flags, timestamp, bus, frames),
        Err(_) => au::kAudioUnitErr_CannotDoInCurrentContext,
    };
    if status != 0 {
        mic.dropped.fetch_add(1, Ordering::Relaxed);
    }
    status
}

impl Input {
    fn pull(
        &mut self,
        flags: NonNull<au::AudioUnitRenderActionFlags>,
        timestamp: NonNull<AudioTimeStamp>,
        bus: u32,
        frames: u32,
    ) -> i32 {
        if frames == 0 {
            return 0;
        }
        let Some(samples) = self.scratch.get_mut(..frames as usize) else {
            return au::kAudioUnitErr_TooManyFramesToProcess;
        };
        let bytes = std::mem::size_of_val(samples) as u32;
        let data = samples.as_mut_ptr().cast();
        let mut list = AudioBufferList {
            mNumberBuffers: 1,
            mBuffers: [AudioBuffer {
                mNumberChannels: 1,
                mDataByteSize: bytes,
                mData: data,
            }],
        };
        // SAFETY: The current VPIO callback supplies the flags, timestamp and
        // bus. The mono f32 storage belongs to this callback for the whole call.
        let status = unsafe {
            au::AudioUnitRender(
                self.unit,
                flags.as_ptr(),
                timestamp,
                bus,
                frames,
                NonNull::from(&mut list),
            )
        };
        if status != 0 {
            return status;
        }
        if list.mNumberBuffers != 1
            || list.mBuffers[0].mData != data
            || list.mBuffers[0].mDataByteSize != bytes
        {
            return au::kAudioUnitErr_InvalidParameter;
        }
        let filtered = self.filter.decimate(samples);
        if !filtered.is_empty() {
            (self.capture)(filtered);
        }
        0
    }
}

/// Same 7 kHz Hamming-windowed low-pass and three-sample phase as the
/// physical Swift trials. Keep history across arbitrary callback boundaries.
struct Decimator {
    taps: [f32; 63],
    history: [f32; 63],
    cursor: usize,
    phase: usize,
}

impl Decimator {
    fn new() -> Self {
        use std::f64::consts::PI;
        let cutoff = 7000.0 / 48_000.0;
        let taps: [f64; 63] = std::array::from_fn(|index| {
            let d = index as f64 - 31.0;
            let sinc = if index == 31 {
                2.0 * cutoff
            } else {
                (2.0 * PI * cutoff * d).sin() / (PI * d)
            };
            sinc * (0.54 - 0.46 * (2.0 * PI * index as f64 / 62.0).cos())
        });
        let scale = taps.iter().sum::<f64>();
        Self {
            taps: taps.map(|tap| (tap / scale) as f32),
            history: [0.0; 63],
            cursor: 0,
            phase: 0,
        }
    }

    fn decimate<'a>(&mut self, samples: &'a mut [f32]) -> &'a [f32] {
        let mut written = 0;
        for i in 0..samples.len() {
            self.history[self.cursor] = samples[i];
            self.cursor = (self.cursor + 1) % self.history.len();
            self.phase += 1;
            if self.phase == 3 {
                self.phase = 0;
                let (older, newer) = self.history.split_at(self.cursor);
                samples[written] = newer
                    .iter()
                    .chain(older)
                    .zip(&self.taps)
                    .map(|(sample, tap)| sample * tap)
                    .sum();
                written += 1;
            }
        }
        &samples[..written]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decimation_survives_uneven_device_buffers_and_rejects_aliases() {
        let mut samples: Vec<_> = (0..4800)
            .map(|i| 0.25 + (i as f32 * std::f32::consts::FRAC_PI_2).sin() * 0.5)
            .collect();
        let mut filter = Decimator::new();
        let mut split = Vec::new();
        for block in samples.clone().chunks_mut(257) {
            split.extend_from_slice(filter.decimate(block));
        }
        assert_eq!(split.len(), 1600);
        assert_eq!(split, Decimator::new().decimate(&mut samples));
        // After the filter has filled, only the DC component should remain.
        assert!(split[21..].iter().all(|y| (y - 0.25).abs() < 0.002));
    }
}
