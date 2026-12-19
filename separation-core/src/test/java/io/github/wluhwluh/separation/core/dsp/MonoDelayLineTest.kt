package io.github.wluhwluh.separation.core.dsp

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Test

class MonoDelayLineTest {

    @Test
    fun `pushAndPop delays by exact sample count and preserves continuity across chunks`() {
        val delay = 1_536
        val line = MonoDelayLine(delay)
        val total = 4_096 + 1_200
        val input = FloatArray(total) { i -> (i + 1) * 0.001f }
        val output = FloatArray(total)

        val chunk1 = 1_000
        val chunk2 = 2_000
        val chunk3 = total - chunk1 - chunk2
        val tmp1 = FloatArray(chunk1)
        val tmp2 = FloatArray(chunk2)
        val tmp3 = FloatArray(chunk3)

        line.pushAndPop(input.copyOfRange(0, chunk1), chunk1, tmp1)
        line.pushAndPop(input.copyOfRange(chunk1, chunk1 + chunk2), chunk2, tmp2)
        line.pushAndPop(input.copyOfRange(chunk1 + chunk2, total), chunk3, tmp3)

        System.arraycopy(tmp1, 0, output, 0, chunk1)
        System.arraycopy(tmp2, 0, output, chunk1, chunk2)
        System.arraycopy(tmp3, 0, output, chunk1 + chunk2, chunk3)

        for (i in 0 until delay) {
            assertEquals("Initial delay zero at $i", 0.0f, output[i], 0.0f)
        }
        for (i in delay until total) {
            assertEquals("Delayed sample mismatch at $i", input[i - delay], output[i], 0.0f)
        }
    }

    @Test
    fun `prime populates tail without emitting and reset restores clean zero state`() {
        val delay = 16
        val line = MonoDelayLine(delay)

        // Prime in two partial chunks totaling > delay: only the last 16 samples survive.
        val histA = FloatArray(10) { i -> (i + 1).toFloat() }
        val histB = FloatArray(12) { i -> (i + 101).toFloat() }
        line.prime(histA, histA.size)
        line.prime(histB, histB.size)

        val block = FloatArray(20) { i -> (i + 200).toFloat() }
        val out = FloatArray(20)
        line.pushAndPop(block, block.size, out)

        val expectedPrefix = floatArrayOf(
            7f, 8f, 9f, 10f,
            101f, 102f, 103f, 104f, 105f, 106f, 107f, 108f, 109f, 110f, 111f, 112f,
            200f, 201f, 202f, 203f,
        )
        assertArrayEquals(expectedPrefix, out, 0.0f)

        // Reset clears history completely.
        line.reset()
        val afterReset = FloatArray(20)
        line.pushAndPop(block, block.size, afterReset)
        for (i in 0 until delay) {
            assertEquals(0.0f, afterReset[i], 0.0f)
        }
        for (i in delay until 20) {
            assertEquals(block[i - delay], afterReset[i], 0.0f)
        }
    }
}
