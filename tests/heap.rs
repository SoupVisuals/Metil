use metil::{Analyzer, Onset};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

// Keep this test in its own executable so parallel tests cannot affect the count.
struct Counting;
static OPERATIONS: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static ALLOCATOR: Counting = Counting;

// SAFETY: all requests are forwarded unchanged to the same system allocator.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        OPERATIONS.fetch_add(1, Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        OPERATIONS.fetch_add(1, Relaxed);
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[test]
fn warmed_stream_does_not_touch_heap() {
    let (mut audio, mut reader) = Analyzer::new(48000, 2, 512).unwrap();
    let mut pcm = [0.; 1024];
    pcm[0] = 1.;
    let mut events = [Onset::default(); 8];
    audio.process(&pcm, 0).unwrap();
    reader.read(&mut events);
    let before = OPERATIONS.load(Relaxed);
    for _ in 0..10 {
        audio.reset();
        for i in 0..32 {
            audio.process(&pcm, i * 512).unwrap();
            std::hint::black_box(reader.read(&mut events));
        }
    }
    assert_eq!(OPERATIONS.load(Relaxed), before);
}
