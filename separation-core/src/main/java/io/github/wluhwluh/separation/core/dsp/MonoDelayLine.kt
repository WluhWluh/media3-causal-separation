package io.github.wluhwluh.separation.core.dsp

import io.github.wluhwluh.separation.core.model.BsLocoRgModelContract

/**
 * Sample-accurate FIFO ring buffer delaying a single mono channel by [delaySamples] samples.
 *
 * Used for `0 / 1 / 2` low-frequency bypass channels (`LFE`, `LFE2`) on the native `44.1 kHz`
 * direct path so bass stays phase-locked with separated main channels.
 */
class MonoDelayLine(
    val delaySamples: Int = BsLocoRgModelContract.WOLA_DELAY_SAMPLES,
) {
    init {
        require(delaySamples >= 0) { "delaySamples must be >= 0, got $delaySamples" }
    }

    private val buf = FloatArray(if (delaySamples > 0) delaySamples else 1)
    private var pos = 0

    fun reset() {
        buf.fill(0.0f)
        pos = 0
    }

    /** Pushes [count] samples into the ring without emitting output (`primeHistory`). */
    fun prime(input: FloatArray, count: Int) {
        require(count >= 0 && input.size >= count) { "input buffer too short" }
        val d = delaySamples
        if (d == 0 || count == 0) return
        if (count >= d) {
            System.arraycopy(input, count - d, buf, 0, d)
            pos = 0
        } else {
            val first = minOf(count, d - pos)
            System.arraycopy(input, 0, buf, pos, first)
            val remaining = count - first
            if (remaining > 0) {
                System.arraycopy(input, first, buf, 0, remaining)
                pos = remaining
            } else {
                pos = (pos + first) % d
            }
        }
    }

    /** Pushes [count] mono samples and writes the [count] samples delayed by [delaySamples] into [out]. */
    fun pushAndPop(input: FloatArray, count: Int, out: FloatArray) {
        require(input !== out) { "In-place pushAndPop is not supported" }
        require(count >= 0 && input.size >= count && out.size >= count) { "buffer too short" }
        if (count == 0) return
        val d = delaySamples
        if (d == 0) {
            System.arraycopy(input, 0, out, 0, count)
            return
        }
        if (count >= d) {
            val tail = d - pos
            System.arraycopy(buf, pos, out, 0, tail)
            if (pos > 0) System.arraycopy(buf, 0, out, tail, pos)
            System.arraycopy(input, 0, out, d, count - d)
            System.arraycopy(input, count - d, buf, 0, d)
            pos = 0
        } else {
            val first = minOf(count, d - pos)
            System.arraycopy(buf, pos, out, 0, first)
            System.arraycopy(input, 0, buf, pos, first)
            val remaining = count - first
            if (remaining > 0) {
                System.arraycopy(buf, 0, out, first, remaining)
                System.arraycopy(input, first, buf, 0, remaining)
                pos = remaining
            } else {
                pos = (pos + first) % d
            }
        }
    }
}
