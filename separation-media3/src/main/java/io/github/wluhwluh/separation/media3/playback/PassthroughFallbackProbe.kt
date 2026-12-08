package io.github.wluhwluh.separation.media3.playback

import androidx.annotation.OptIn
import androidx.media3.common.MimeTypes
import androidx.media3.common.util.UnstableApi
import androidx.media3.exoplayer.mediacodec.MediaCodecSelector
import java.lang.reflect.Method
import java.util.Locale
import java.util.concurrent.ConcurrentHashMap

/**
 * Host-extensible callback indicating whether [sampleMimeType] can be decoded locally into PCM on
 * this device (for example via a custom software extension renderer).
 */
fun interface LocalPcmDecoderProbe {
    fun supportsMimeType(sampleMimeType: String): Boolean
}

/**
 * Probes whether a compressed audio MIME type has a local PCM decoder fallback (via Media3
 * extension decoders such as FFmpeg or a non-passthrough `MediaCodec` decoder) so
 * `SourceSeparationAudioSink` never breaks passthrough-only playback on Android TV / HDMI receivers.
 */
interface PassthroughFallbackProbe {
    /**
     * Returns `true` if [sampleMimeType] is already linear PCM (`audio/raw`) or can be decoded to
     * local PCM on this device, and `false` if blocking passthrough would make the track unplayable.
     */
    fun hasLocalPcmDecoder(sampleMimeType: String?): Boolean
}

/**
 * Reflectively queries `androidx.media3.decoder.ffmpeg.FfmpegLibrary` when present on the host's
 * classpath so `:separation-media3` stays compatible with FFmpeg-enabled hosts (including Jellyfin
 * FFmpeg AARs) without forcing a compile-time dependency on any specific decoder extension.
 */
internal class ReflectiveFfmpegDecoderProbe(
    private val className: String = DEFAULT_FFMPEG_LIBRARY_CLASS,
) : LocalPcmDecoderProbe {

    private data class Methods(
        val isAvailable: Method,
        val supportsFormat: Method,
    )

    @Volatile
    private var resolved: Boolean = false

    @Volatile
    private var methods: Methods? = null

    override fun supportsMimeType(sampleMimeType: String): Boolean {
        val target = resolveMethods() ?: return false
        return try {
            val available = target.isAvailable.invoke(null) as? Boolean ?: false
            if (!available) return false
            target.supportsFormat.invoke(null, sampleMimeType) as? Boolean ?: false
        } catch (_: Throwable) {
            false
        }
    }

    private fun resolveMethods(): Methods? {
        if (resolved) return methods
        synchronized(this) {
            if (resolved) return methods
            methods = try {
                val clazz = Class.forName(className)
                val isAvail = clazz.getMethod("isAvailable")
                val supports = clazz.getMethod("supportsFormat", String::class.java)
                Methods(isAvailable = isAvail, supportsFormat = supports)
            } catch (_: Throwable) {
                null
            }
            resolved = true
            return methods
        }
    }

    companion object {
        const val DEFAULT_FFMPEG_LIBRARY_CLASS: String =
            "androidx.media3.decoder.ffmpeg.FfmpegLibrary"
    }
}

/**
 * Default cached [PassthroughFallbackProbe] combining an optional host [LocalPcmDecoderProbe],
 * safe optional reflective `FfmpegLibrary` probing, and standard Media3 [MediaCodecSelector].
 */
@OptIn(UnstableApi::class)
class DefaultPassthroughFallbackProbe internal constructor(
    private val ffmpegSupports: (String) -> Boolean,
    private val mediaCodecHasPcmDecoder: (String) -> Boolean,
    private val extraProbe: LocalPcmDecoderProbe? = null,
) : PassthroughFallbackProbe {

    @JvmOverloads
    constructor(
        extraProbe: LocalPcmDecoderProbe? = null,
        useReflectiveFfmpegFallback: Boolean = true,
    ) : this(
        ffmpegSupports = if (useReflectiveFfmpegFallback) {
            val reflective = ReflectiveFfmpegDecoderProbe()
            reflective::supportsMimeType
        } else {
            { false }
        },
        mediaCodecHasPcmDecoder = ::defaultMediaCodecHasPcmDecoder,
        extraProbe = extraProbe,
    )

    private val cache = ConcurrentHashMap<String, Boolean>()

    override fun hasLocalPcmDecoder(sampleMimeType: String?): Boolean {
        if (sampleMimeType.isNullOrBlank()) return false
        if (MimeTypes.AUDIO_RAW.equals(sampleMimeType, ignoreCase = true)) return true

        val normalized = sampleMimeType.lowercase(Locale.ROOT)
        return cache.computeIfAbsent(normalized) { mime ->
            probeMimeWithFallbacks(mime)
        }
    }

    private fun probeMimeWithFallbacks(mime: String): Boolean {
        if (hasDecoderForExactMime(mime)) return true
        // Dolby Atmos E-AC-3 JOC decodes via base E-AC-3 core when a JOC-specific decoder is absent.
        if (mime == MimeTypes.AUDIO_E_AC3_JOC) {
            return hasDecoderForExactMime(MimeTypes.AUDIO_E_AC3)
        }
        return false
    }

    private fun hasDecoderForExactMime(mime: String): Boolean {
        val extraOk = try {
            extraProbe?.supportsMimeType(mime) == true
        } catch (_: Throwable) {
            false
        }
        if (extraOk) return true
        val ffmpegOk = try {
            ffmpegSupports(mime)
        } catch (_: Throwable) {
            false
        }
        if (ffmpegOk) return true
        return try {
            mediaCodecHasPcmDecoder(mime)
        } catch (_: Throwable) {
            false
        }
    }

    companion object {
        private fun defaultMediaCodecHasPcmDecoder(mime: String): Boolean {
            val infos = MediaCodecSelector.DEFAULT.getDecoderInfos(
                mime,
                /* requiresSecureDecoder = */ false,
                /* requiresTunnelingDecoder = */ false,
            )
            return infos.any { info ->
                !info.name.contains("passthrough", ignoreCase = true)
            }
        }
    }
}
