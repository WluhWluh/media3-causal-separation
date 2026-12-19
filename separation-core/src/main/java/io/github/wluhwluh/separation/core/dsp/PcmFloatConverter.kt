package io.github.wluhwluh.separation.core.dsp

import io.github.wluhwluh.separation.core.model.PcmEncoding
import io.github.wluhwluh.separation.core.model.SeparationAudioFormat
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.roundToInt
import kotlin.math.roundToLong

/**
 * Lossless-symmetric, zero-allocation interleaved PCM <-> normalized Float32 converter for all 9
 * linear PCM encodings supported by Media3.
 *
 * Uses symmetric scaling (`32768f` for 16-bit, `8388608f` for 24-bit, `2147483648.0` for 32-bit)
 * with rounding and hard clamping to avoid attenuation bias and wrap-around pops.
 * Non-finite float inputs/outputs (`NaN`, `±Infinity`) are sanitized to `0f`.
 *
 * Uses absolute offset indexing with saved/restored [ByteOrder] so hot audio-thread calls perform
 * zero `ByteBuffer.duplicate()` object allocations.
 */
object PcmFloatConverter {

    private const val SCALE_8 = 128.0f
    private const val INV_SCALE_8 = 1.0f / 128.0f
    private const val SCALE_16 = 32_768.0f
    private const val INV_SCALE_16 = 1.0f / 32_768.0f
    private const val SCALE_24 = 8_388_608.0f
    private const val INV_SCALE_24 = 1.0f / 8_388_608.0f
    private const val SCALE_32 = 2_147_483_648.0
    private const val INV_SCALE_32 = 1.0 / 2_147_483_648.0

    private const val INT24_MIN = -8_388_608
    private const val INT24_MAX = 8_388_607

    fun availableFrames(buffer: ByteBuffer, format: SeparationAudioFormat): Int {
        val frameBytes = format.frameSizeBytes
        if (frameBytes <= 0) return 0
        return buffer.remaining() / frameBytes
    }

    /**
     * Reads [frameCount] interleaved frames from [source] (advancing its position while preserving
     * its [ByteOrder]) into [dest] starting at [destOffset].
     *
     * @return Number of non-finite (`NaN`/`Infinity`) samples sanitized to `0f` during conversion.
     */
    fun pcmToFloat(
        source: ByteBuffer,
        dest: FloatArray,
        destOffset: Int,
        frameCount: Int,
        channelCount: Int,
        encoding: PcmEncoding,
    ): Int {
        if (frameCount <= 0) return 0
        require(channelCount > 0) { "channelCount must be > 0, got $channelCount" }
        val totalSamples = frameCount * channelCount
        val totalBytes = totalSamples * encoding.bytesPerSample
        require(source.remaining() >= totalBytes) {
            "Insufficient source bytes: remaining=${source.remaining()}, required=$totalBytes"
        }
        require(destOffset >= 0 && destOffset + totalSamples <= dest.size) {
            "dest bounds exceeded: offset=$destOffset, samples=$totalSamples, size=${dest.size}"
        }

        val startPos = source.position()
        var pos = startPos
        var outIdx = destOffset
        var nonFiniteCount = 0

        when (encoding) {
            PcmEncoding.PCM_8BIT -> {
                // Android/WAV 8-bit PCM is unsigned [0, 255] centered at 128.
                for (i in 0 until totalSamples) {
                    val unsigned = source.get(pos++).toInt() and 0xFF
                    dest[outIdx++] = (unsigned - 128) * INV_SCALE_8
                }
            }

            PcmEncoding.PCM_16BIT -> {
                withByteOrder(source, ByteOrder.LITTLE_ENDIAN) {
                    for (i in 0 until totalSamples) {
                        dest[outIdx++] = source.getShort(pos) * INV_SCALE_16
                        pos += 2
                    }
                }
            }

            PcmEncoding.PCM_16BIT_BE -> {
                withByteOrder(source, ByteOrder.BIG_ENDIAN) {
                    for (i in 0 until totalSamples) {
                        dest[outIdx++] = source.getShort(pos) * INV_SCALE_16
                        pos += 2
                    }
                }
            }

            PcmEncoding.PCM_24BIT -> {
                for (i in 0 until totalSamples) {
                    val b0 = source.get(pos).toInt() and 0xFF
                    val b1 = source.get(pos + 1).toInt() and 0xFF
                    val b2 = source.get(pos + 2).toInt() // sign-extended MSB
                    pos += 3
                    val sample24 = (b2 shl 16) or (b1 shl 8) or b0
                    dest[outIdx++] = sample24 * INV_SCALE_24
                }
            }

            PcmEncoding.PCM_24BIT_BE -> {
                for (i in 0 until totalSamples) {
                    val b0 = source.get(pos).toInt() // sign-extended MSB
                    val b1 = source.get(pos + 1).toInt() and 0xFF
                    val b2 = source.get(pos + 2).toInt() and 0xFF
                    pos += 3
                    val sample24 = (b0 shl 16) or (b1 shl 8) or b2
                    dest[outIdx++] = sample24 * INV_SCALE_24
                }
            }

            PcmEncoding.PCM_32BIT -> {
                withByteOrder(source, ByteOrder.LITTLE_ENDIAN) {
                    for (i in 0 until totalSamples) {
                        dest[outIdx++] = (source.getInt(pos).toDouble() * INV_SCALE_32).toFloat()
                        pos += 4
                    }
                }
            }

            PcmEncoding.PCM_32BIT_BE -> {
                withByteOrder(source, ByteOrder.BIG_ENDIAN) {
                    for (i in 0 until totalSamples) {
                        dest[outIdx++] = (source.getInt(pos).toDouble() * INV_SCALE_32).toFloat()
                        pos += 4
                    }
                }
            }

            PcmEncoding.PCM_FLOAT -> {
                withByteOrder(source, ByteOrder.LITTLE_ENDIAN) {
                    for (i in 0 until totalSamples) {
                        val v = source.getFloat(pos)
                        pos += 4
                        if (v.isFinite()) {
                            dest[outIdx++] = v
                        } else {
                            nonFiniteCount++
                            dest[outIdx++] = 0f
                        }
                    }
                }
            }

            PcmEncoding.PCM_64BIT_FLOAT -> {
                withByteOrder(source, ByteOrder.LITTLE_ENDIAN) {
                    for (i in 0 until totalSamples) {
                        val v = source.getDouble(pos).toFloat()
                        pos += 8
                        if (v.isFinite()) {
                            dest[outIdx++] = v
                        } else {
                            nonFiniteCount++
                            dest[outIdx++] = 0f
                        }
                    }
                }
            }
        }

        source.position(startPos + totalBytes)
        return nonFiniteCount
    }

    /**
     * Writes [frameCount] interleaved frames from [source] starting at [sourceOffset] into
     * [dest] (advancing its position while preserving its [ByteOrder]). Non-finite samples are
     * safely written as `0`.
     */
    fun floatToPcm(
        source: FloatArray,
        sourceOffset: Int,
        dest: ByteBuffer,
        frameCount: Int,
        channelCount: Int,
        encoding: PcmEncoding,
    ) {
        if (frameCount <= 0) return
        require(channelCount > 0) { "channelCount must be > 0, got $channelCount" }
        val totalSamples = frameCount * channelCount
        val totalBytes = totalSamples * encoding.bytesPerSample
        require(sourceOffset >= 0 && sourceOffset + totalSamples <= source.size) {
            "source bounds exceeded: offset=$sourceOffset, samples=$totalSamples, size=${source.size}"
        }
        require(dest.remaining() >= totalBytes) {
            "Insufficient dest bytes: remaining=${dest.remaining()}, required=$totalBytes"
        }

        val startPos = dest.position()
        var pos = startPos
        var inIdx = sourceOffset

        when (encoding) {
            PcmEncoding.PCM_8BIT -> {
                for (i in 0 until totalSamples) {
                    val s = sanitize(source[inIdx++])
                    val q = (s * SCALE_8).roundToInt().coerceIn(-128, 127) + 128
                    dest.put(pos++, q.toByte())
                }
            }

            PcmEncoding.PCM_16BIT -> {
                withByteOrder(dest, ByteOrder.LITTLE_ENDIAN) {
                    for (i in 0 until totalSamples) {
                        val s = sanitize(source[inIdx++])
                        val q = (s * SCALE_16).roundToInt().coerceIn(Short.MIN_VALUE.toInt(), Short.MAX_VALUE.toInt())
                        dest.putShort(pos, q.toShort())
                        pos += 2
                    }
                }
            }

            PcmEncoding.PCM_16BIT_BE -> {
                withByteOrder(dest, ByteOrder.BIG_ENDIAN) {
                    for (i in 0 until totalSamples) {
                        val s = sanitize(source[inIdx++])
                        val q = (s * SCALE_16).roundToInt().coerceIn(Short.MIN_VALUE.toInt(), Short.MAX_VALUE.toInt())
                        dest.putShort(pos, q.toShort())
                        pos += 2
                    }
                }
            }

            PcmEncoding.PCM_24BIT -> {
                for (i in 0 until totalSamples) {
                    val s = sanitize(source[inIdx++])
                    val q = (s * SCALE_24).roundToInt().coerceIn(INT24_MIN, INT24_MAX)
                    dest.put(pos, (q and 0xFF).toByte())
                    dest.put(pos + 1, ((q ushr 8) and 0xFF).toByte())
                    dest.put(pos + 2, ((q ushr 16) and 0xFF).toByte())
                    pos += 3
                }
            }

            PcmEncoding.PCM_24BIT_BE -> {
                for (i in 0 until totalSamples) {
                    val s = sanitize(source[inIdx++])
                    val q = (s * SCALE_24).roundToInt().coerceIn(INT24_MIN, INT24_MAX)
                    dest.put(pos, ((q ushr 16) and 0xFF).toByte())
                    dest.put(pos + 1, ((q ushr 8) and 0xFF).toByte())
                    dest.put(pos + 2, (q and 0xFF).toByte())
                    pos += 3
                }
            }

            PcmEncoding.PCM_32BIT -> {
                withByteOrder(dest, ByteOrder.LITTLE_ENDIAN) {
                    for (i in 0 until totalSamples) {
                        val s = sanitize(source[inIdx++])
                        val q = (s.toDouble() * SCALE_32)
                            .roundToLong()
                            .coerceIn(Int.MIN_VALUE.toLong(), Int.MAX_VALUE.toLong())
                            .toInt()
                        dest.putInt(pos, q)
                        pos += 4
                    }
                }
            }

            PcmEncoding.PCM_32BIT_BE -> {
                withByteOrder(dest, ByteOrder.BIG_ENDIAN) {
                    for (i in 0 until totalSamples) {
                        val s = sanitize(source[inIdx++])
                        val q = (s.toDouble() * SCALE_32)
                            .roundToLong()
                            .coerceIn(Int.MIN_VALUE.toLong(), Int.MAX_VALUE.toLong())
                            .toInt()
                        dest.putInt(pos, q)
                        pos += 4
                    }
                }
            }

            PcmEncoding.PCM_FLOAT -> {
                withByteOrder(dest, ByteOrder.LITTLE_ENDIAN) {
                    for (i in 0 until totalSamples) {
                        dest.putFloat(pos, sanitize(source[inIdx++]))
                        pos += 4
                    }
                }
            }

            PcmEncoding.PCM_64BIT_FLOAT -> {
                withByteOrder(dest, ByteOrder.LITTLE_ENDIAN) {
                    for (i in 0 until totalSamples) {
                        dest.putDouble(pos, sanitize(source[inIdx++]).toDouble())
                        pos += 8
                    }
                }
            }
        }

        dest.position(startPos + totalBytes)
    }

    private inline fun withByteOrder(
        buffer: ByteBuffer,
        requiredOrder: ByteOrder,
        block: () -> Unit,
    ) {
        val originalOrder = buffer.order()
        if (originalOrder === requiredOrder) {
            block()
            return
        }
        buffer.order(requiredOrder)
        try {
            block()
        } finally {
            buffer.order(originalOrder)
        }
    }

    private fun sanitize(value: Float): Float = if (value.isFinite()) value else 0f
}
