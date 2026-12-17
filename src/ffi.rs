//! Analysis ABI. The caller owns buffer lifetimes and must obey include/metil.h.
use crate::{Analyzer, EVENT_CAPACITY, Error, Onset, Reader};
use std::panic::{AssertUnwindSafe, catch_unwind};

const ABI: u32 = 1;
const ARGUMENT: i32 = 1;
const LAYOUT: i32 = 7;
const PANIC: i32 = 8;

pub struct Metil {
    writer: Analyzer,
    reader: Reader,
    channels: usize,
    limit: u32,
}

#[repr(C)]
pub struct Output {
    generation: u64,
    end_frame: u64,
    beat_count: u64,
    last_beat_frame: u64,
    dropped_onsets: u64,
    flags: u32,
    event_count: u32,
    peak: f32,
    rms: f32,
    energy: f32,
    bass: f32,
    mid: f32,
    high: f32,
    attack: f32,
    bpm: f32,
    phase: f32,
    confidence: f32,
    brightness: f32,
    intensity: f32,
    spectrum: [f32; 32],
}

#[repr(C)]
pub struct Event {
    generation: u64,
    frame: u64,
    strength: f32,
    reserved: u32,
}

const _: () = {
    assert!(size_of::<Output>() == 224 && std::mem::offset_of!(Output, spectrum) == 96);
    assert!(size_of::<Event>() == 24);
};

fn code(error: Error) -> i32 {
    match error {
        Error::InvalidConfig => 2,
        Error::InvalidBlock => 3,
        Error::NonFinite => 4,
        Error::Discontinuity => 5,
        Error::FrameOverflow => 6,
    }
}

fn guard(f: impl FnOnce() -> Result<(), i32>) -> i32 {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => 0,
        Ok(Err(status)) => status,
        Err(payload) => {
            std::mem::forget(payload);
            PANIC
        }
    }
}

fn valid<T>(p: *const T) -> bool {
    !p.is_null() && p.is_aligned()
}

#[unsafe(no_mangle)]
pub extern "C" fn metil_abi() -> u32 {
    ABI
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn metil_create(
    abi: u32,
    rate: u32,
    channels: u32,
    limit: u32,
    out: *mut *mut Metil,
) -> i32 {
    guard(|| {
        if !valid(out) {
            return Err(ARGUMENT);
        }
        unsafe { out.write(std::ptr::null_mut()) };
        if abi != ABI {
            return Err(LAYOUT);
        }
        let channels = channels as usize;
        let (writer, reader) = Analyzer::new(rate, channels, limit as usize).map_err(code)?;
        let handle = Box::new(Metil {
            writer,
            reader,
            channels,
            limit,
        });
        unsafe { out.write(Box::into_raw(handle)) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn metil_process(
    h: *mut Metil,
    pcm: *const f32,
    samples: u32,
    frames: u32,
    first: u64,
) -> i32 {
    guard(|| {
        if !valid(h) || !valid(pcm) {
            return Err(ARGUMENT);
        }
        // Only borrow the writer field. A concurrent read owns the reader field.
        let (channels, limit) = unsafe { ((*h).channels, (*h).limit) };
        let n = frames as u64 * channels as u64;
        if frames == 0 || frames > limit || n > samples as u64 || n > isize::MAX as u64 / 4 {
            return Err(3);
        }
        let input = unsafe { std::slice::from_raw_parts(pcm, n as usize) };
        unsafe { (*h).writer.process(input, first) }.map_err(code)?;
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn metil_reset(h: *mut Metil) -> i32 {
    guard(|| {
        if !valid(h) {
            return Err(ARGUMENT);
        }
        unsafe { (*h).writer.reset() };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn metil_read(
    h: *mut Metil,
    out: *mut Output,
    bytes: u32,
    events: *mut Event,
    capacity: u32,
    stride: u32,
) -> i32 {
    guard(|| {
        if !valid(h) || !valid(out) || (capacity > 0 && !valid(events)) {
            return Err(ARGUMENT);
        }
        if bytes as usize != size_of::<Output>() || stride as usize != size_of::<Event>() {
            return Err(LAYOUT);
        }
        let mut temp = [Onset::default(); EVENT_CAPACITY];
        let (s, n) = unsafe {
            (*h).reader
                .read(&mut temp[..EVENT_CAPACITY.min(capacity as usize)])
        };
        for (i, e) in temp[..n].iter().enumerate() {
            unsafe {
                events.add(i).write(Event {
                    generation: e.generation,
                    frame: e.frame,
                    strength: e.strength,
                    reserved: 0,
                })
            };
        }
        let flags = u32::from(s.end_frame.is_some())
            | (u32::from(s.last_beat_frame.is_some()) << 1)
            | (u32::from(s.rhythm.is_some()) << 2)
            | (u32::from(s.mood.is_some()) << 3);
        let o = Output {
            generation: s.generation,
            end_frame: s.end_frame.unwrap_or_default(),
            beat_count: s.beat_count,
            last_beat_frame: s.last_beat_frame.unwrap_or_default(),
            dropped_onsets: s.dropped_onsets,
            flags,
            event_count: n as u32,
            peak: s.peak,
            rms: s.rms,
            energy: s.energy,
            bass: s.bass,
            mid: s.mid,
            high: s.high,
            attack: s.attack,
            bpm: s.rhythm.map_or(0., |r| r.bpm),
            phase: s.rhythm.map_or(0., |r| r.phase),
            confidence: s.rhythm.map_or(0., |r| r.confidence),
            brightness: s.mood.map_or(0., |m| m.brightness),
            intensity: s.mood.map_or(0., |m| m.intensity),
            spectrum: s.spectrum,
        };
        unsafe { out.write(o) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn metil_destroy(h: *mut Metil) -> i32 {
    guard(|| {
        if !valid(h) {
            return Err(ARGUMENT);
        }
        unsafe { drop(Box::from_raw(h)) };
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{mem::MaybeUninit, ptr::null_mut};

    #[test]
    fn abi_checks_layout_and_preserves_stream_on_error() {
        let mut h = null_mut();
        let pcm = [0.5f32; 512];
        let mut result = MaybeUninit::<Output>::uninit();
        let out = result.as_mut_ptr();
        unsafe {
            assert_eq!(metil_create(0, 48000, 2, 256, &mut h), LAYOUT);
            assert!(h.is_null());
            assert_eq!(metil_create(metil_abi(), 48000, 2, 256, &mut h), 0);
            let input = pcm.as_ptr();
            assert_eq!(metil_process(h, input.byte_add(1), 512, 256, 0), ARGUMENT);
            assert_eq!(metil_process(h, input, 511, 256, 0), 3);
            assert_eq!(metil_process(h, input, 512, 256, 0), 0);
            assert_eq!(metil_process(h, input, 512, 256, 255), 5);
            assert_eq!(metil_process(h, input, 512, 256, 256), 0);
            assert_eq!(metil_read(h, out, 223, null_mut(), 0, 24), LAYOUT);
            assert_eq!(metil_read(h, out, 224, null_mut(), 0, 23), LAYOUT);
            assert_eq!(metil_read(h, out, 224, null_mut(), 1, 24), ARGUMENT);
            assert_eq!(metil_read(h, out, 224, null_mut(), 0, 24), 0);
            assert_eq!((*out).end_frame, 512);
            assert_eq!((*out).rms, 0.5);
            assert_eq!(metil_reset(h), 0);
            assert_eq!(metil_read(h, out, 224, null_mut(), 0, 24), 0);
            assert_eq!((*out).flags, 0);
            assert_eq!((*out).generation, 1);
            assert_eq!(metil_destroy(h), 0);
            assert_eq!(metil_destroy(null_mut()), ARGUMENT);
        }
    }
}
