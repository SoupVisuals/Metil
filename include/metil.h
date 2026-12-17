#ifndef METIL_H
#define METIL_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

#define METIL_ABI 1u
typedef struct Metil Metil;
enum { METIL_OK=0, METIL_ARGUMENT=1, METIL_CONFIG=2, METIL_BLOCK=3,
       METIL_NONFINITE=4, METIL_DISCONTINUITY=5, METIL_OVERFLOW=6,
       METIL_LAYOUT=7, METIL_PANIC=8 };
enum { METIL_HAS_END=1, METIL_HAS_BEAT=2, METIL_HAS_RHYTHM=4, METIL_HAS_MOOD=8 };

typedef struct {
    uint64_t generation, end_frame, beat_count, last_beat_frame, dropped_onsets;
    uint32_t flags, event_count;
    float peak, rms, energy, bass, mid, high, attack;
    float bpm, phase, confidence, brightness, intensity;
    float spectrum[32];
} MetilSnapshot;

typedef struct {
    uint64_t generation, frame;
    float strength;
    uint32_t reserved;
} MetilOnset;

/* All buffers must be aligned, live, disjoint and large enough for their stated
   sizes. One writer (process/reset) and one reader may run concurrently.
   After METIL_PANIC stop both and destroy. No callbacks or retained PCM. */
uint32_t metil_abi(void);
int32_t metil_create(uint32_t abi, uint32_t rate, uint32_t channels,
                     uint32_t max_frames, Metil **out);
/* samples is the number of accessible floats, not bytes. */
int32_t metil_process(Metil *, const float *pcm, uint32_t samples,
                      uint32_t frames, uint64_t first_frame);
int32_t metil_reset(Metil *);
/* Pass sizeof(MetilSnapshot) and sizeof(MetilOnset). Unread events stay queued.
   events may be NULL for capacity 0. The snapshot holds the returned count. */
int32_t metil_read(Metil *, MetilSnapshot *, uint32_t snapshot_bytes,
                   MetilOnset *events, uint32_t capacity, uint32_t event_bytes);
/* Destroy exactly once after all calls have stopped. */
int32_t metil_destroy(Metil *);
#ifdef __cplusplus
}
#endif
#endif
