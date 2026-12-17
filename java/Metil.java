package me.padej.metil;

import java.lang.foreign.*;
import java.lang.invoke.MethodHandle;
import java.nio.file.Path;
import java.util.concurrent.atomic.AtomicInteger;
import static java.lang.foreign.ValueLayout.*;

/**
 * One process/reset thread and one read thread. Read fields and events on the
 * reader before its next read. Join both threads before calling close().
 */
public final class Metil implements AutoCloseable {
    private static final int ABI = 1, SNAPSHOT = 224, EVENT = 24;
    private static final int WRITING = 1, READING = 2, CLOSED = 4;
    private static final Linker LINKER = Linker.nativeLinker();
    private static final SymbolLookup LIB = SymbolLookup.libraryLookup(
        Path.of(System.getProperty("metil.library", "target/release/" + System.mapLibraryName("metil")))
            .toAbsolutePath(), Arena.global());

    private static MethodHandle bind(String name, MemoryLayout... args) {
        return LINKER.downcallHandle(LIB.find("metil_" + name).orElseThrow(),
            FunctionDescriptor.of(JAVA_INT, args));
    }
    static {
        try {
            int abi = (int) bind("abi").invokeExact();
            if (abi != ABI || ADDRESS.byteSize() != 8)
                throw new LinkageError("Expected Metil ABI 1 on a 64-bit host");
        } catch (Throwable t) { throw failure(t); }
    }
    private static final MethodHandle CREATE = bind("create", JAVA_INT, JAVA_INT, JAVA_INT, JAVA_INT, ADDRESS);
    private static final MethodHandle PROCESS = bind("process", ADDRESS, ADDRESS, JAVA_INT, JAVA_INT, JAVA_LONG);
    private static final MethodHandle RESET = bind("reset", ADDRESS);
    private static final MethodHandle READ = bind("read", ADDRESS, ADDRESS, JAVA_INT, ADDRESS, JAVA_INT, JAVA_INT);
    private static final MethodHandle DESTROY = bind("destroy", ADDRESS);
    private final Arena arena = Arena.ofShared();
    private final AtomicInteger state = new AtomicInteger();
    private final MemorySegment handle, input, snapshot, events;
    private final int channels, limit, capacity;

    public Metil(int rate, int channels, int maxFrames, int eventCapacity) {
        try {
            if ((rate != 44100 && rate != 48000) || (channels != 1 && channels != 2)
                || maxFrames <= 0 || maxFrames > Integer.MAX_VALUE / channels
                || eventCapacity < 0 || eventCapacity > 256) throw new IllegalArgumentException("Invalid stream configuration");
            this.channels = channels;
            limit = maxFrames;
            capacity = eventCapacity;
            input = arena.allocate(4L * channels * limit, 4);
            snapshot = arena.allocate(SNAPSHOT, 8);
            events = arena.allocate((long) EVENT * capacity, 8);
            MemorySegment slot = arena.allocate(ADDRESS);
            check((int) CREATE.invokeExact(ABI, rate, channels, limit, slot));
            handle = slot.get(ADDRESS, 0);
        } catch (Throwable t) {
            arena.close();
            throw failure(t);
        }
    }

    private static RuntimeException failure(Throwable t) {
        if (t instanceof Error e) throw e;
        if (t instanceof RuntimeException r) return r;
        return new IllegalStateException(t);
    }
    private static void check(int status) {
        if (status == 0) return;
        if (status >= 1 && status <= 6) throw new IllegalArgumentException("Metil input error " + status);
        throw new IllegalStateException("Metil ABI error " + status);
    }

    // Independent lanes permit process and read in parallel, but never two
    // writers, two readers or destruction while a native call is in flight.
    private void enter(int lane) {
        int old;
        do {
            old = state.get();
            if ((old & (CLOSED | lane)) != 0) throw new IllegalStateException("Closed or concurrent access");
        } while (!state.compareAndSet(old, old | lane));
    }

    public void process(float[] pcm, int frames, long firstFrame) {
        enter(WRITING);
        try {
            int samples = samples(frames, firstFrame);
            MemorySegment.copy(pcm, 0, input, JAVA_FLOAT, 0, samples);
            submit(input, samples, frames, firstFrame);
        } finally { state.addAndGet(-WRITING); }
    }

    /** Caller owns the native interleaved f32 buffer for the duration of this call. */
    public void process(MemorySegment pcm, int frames, long firstFrame) {
        enter(WRITING);
        try {
            int samples = samples(frames, firstFrame);
            if (!pcm.isNative() || pcm.byteSize() < 4L * samples || (pcm.address() & 3) != 0)
                throw new IllegalArgumentException("Expected aligned native f32 input");
            submit(pcm, samples, frames, firstFrame);
        } finally { state.addAndGet(-WRITING); }
    }

    private int samples(int frames, long first) {
        if (frames <= 0 || frames > limit || first < 0 || first > Long.MAX_VALUE - frames)
            throw new IllegalArgumentException("Invalid frame range");
        return frames * channels;
    }
    private void submit(MemorySegment pcm, int samples, int frames, long first) {
        try { check((int) PROCESS.invokeExact(handle, pcm, samples, frames, first)); }
        catch (Throwable t) { throw failure(t); }
    }
    public void reset() {
        enter(WRITING);
        try { check((int) RESET.invokeExact(handle)); }
        catch (Throwable t) { throw failure(t); }
        finally { state.addAndGet(-WRITING); }
    }
    public int read() {
        enter(READING);
        try {
            check((int) READ.invokeExact(handle, snapshot, SNAPSHOT, events, capacity, EVENT));
            return eventCount();
        } catch (Throwable t) { throw failure(t); }
        finally { state.addAndGet(-READING); }
    }

    public long generation() { return snapshot.get(JAVA_LONG, 0); }
    public long endFrame() { return snapshot.get(JAVA_LONG, 8); }
    public long beatCount() { return snapshot.get(JAVA_LONG, 16); }
    public long lastBeatFrame() { return snapshot.get(JAVA_LONG, 24); }
    public long droppedOnsets() { return snapshot.get(JAVA_LONG, 32); }
    private boolean has(int flag) { return (snapshot.get(JAVA_INT, 40) & flag) != 0; }
    public boolean hasAudio() { return has(1); }
    public boolean hasBeat() { return has(2); }
    public boolean hasRhythm() { return has(4); }
    public boolean hasMood() { return has(8); }
    public int eventCount() { return snapshot.get(JAVA_INT, 44); }
    public float peak() { return snapshot.get(JAVA_FLOAT, 48); }
    public float rms() { return snapshot.get(JAVA_FLOAT, 52); }
    public float energy() { return snapshot.get(JAVA_FLOAT, 56); }
    public float bass() { return snapshot.get(JAVA_FLOAT, 60); }
    public float mid() { return snapshot.get(JAVA_FLOAT, 64); }
    public float high() { return snapshot.get(JAVA_FLOAT, 68); }
    public float attack() { return snapshot.get(JAVA_FLOAT, 72); }
    public float bpm() { return snapshot.get(JAVA_FLOAT, 76); }
    public float phase() { return snapshot.get(JAVA_FLOAT, 80); }
    public float confidence() { return snapshot.get(JAVA_FLOAT, 84); }
    public float brightness() { return snapshot.get(JAVA_FLOAT, 88); }
    public float intensity() { return snapshot.get(JAVA_FLOAT, 92); }
    public float band(int i) { return snapshot.get(JAVA_FLOAT, 96L + 4L * java.util.Objects.checkIndex(i, 32)); }
    private long offset(int i) { return (long) EVENT * java.util.Objects.checkIndex(i, eventCount()); }
    public long eventGeneration(int i) { return events.get(JAVA_LONG, offset(i)); }
    public long eventFrame(int i) { return events.get(JAVA_LONG, offset(i) + 8); }
    public float eventStrength(int i) { return events.get(JAVA_FLOAT, offset(i) + 16); }

    @Override public void close() {
        if (!state.compareAndSet(0, CLOSED)) {
            if (state.get() == CLOSED) return;
            throw new IllegalStateException("Stop audio and reader before close");
        }
        try { check((int) DESTROY.invokeExact(handle)); }
        catch (Throwable t) { throw failure(t); }
        finally { arena.close(); }
    }
}
