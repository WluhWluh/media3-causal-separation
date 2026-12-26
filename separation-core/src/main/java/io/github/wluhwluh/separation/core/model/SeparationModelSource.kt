package io.github.wluhwluh.separation.core.model

import android.content.Context
import kotlinx.coroutines.CancellationException
import java.io.File
import java.io.FileNotFoundException

/**
 * Resolved `.tflite` model payload ready for native CPU session creation.
 */
sealed interface ResolvedModelPayload {
    /** On-disk `.tflite` model loaded via native `VerifyAndBuildFromFile`. */
    data class FilePath(val file: File) : ResolvedModelPayload

    /** In-memory `.tflite` FlatBuffer bytes loaded via native `VerifyAndBuildFromBuffer`. */
    class InMemoryBytes(val bytes: ByteArray) : ResolvedModelPayload
}

/**
 * Read-only source of a `causal-bs-locorg-v2` `.tflite` model consumed by
 * [io.github.wluhwluh.separation.core.runtime.SourceSeparationRuntimeProvider].
 */
fun interface SeparationModelSource {
    /**
     * Resolves the model payload off the main thread.
     *
     * Implementations should throw [SessionCreationException] with
     * [SessionCreationFailureReason.MODEL_FILE_MISSING] when no model is currently available.
     */
    suspend fun resolve(): ResolvedModelPayload

    companion object {
        /**
         * Loads a compressed or uncompressed `.tflite` asset bundled inside the APK (`assets/`)
         * directly into memory without extracting a duplicate copy to internal storage.
         */
        @JvmStatic
        fun fromAsset(context: Context, assetPath: String): SeparationModelSource {
            val appContext = context.applicationContext
            val normalized = assetPath.trimStart('/')
            require(normalized.isNotEmpty()) { "assetPath must not be blank" }
            return SeparationModelSource {
                try {
                    val bytes = appContext.assets.open(normalized).use { it.readBytes() }
                    if (bytes.isEmpty()) {
                        throw SessionCreationException(
                            reason = SessionCreationFailureReason.INVALID_TFLITE_FORMAT,
                            message = "Bundled model asset is empty: $normalized",
                        )
                    }
                    ResolvedModelPayload.InMemoryBytes(bytes)
                } catch (e: CancellationException) {
                    throw e
                } catch (e: SessionCreationException) {
                    throw e
                } catch (e: FileNotFoundException) {
                    throw SessionCreationException(
                        reason = SessionCreationFailureReason.MODEL_FILE_MISSING,
                        message = "Bundled model asset not found: $normalized",
                        cause = e,
                    )
                } catch (e: Throwable) {
                    throw SessionCreationException(
                        reason = SessionCreationFailureReason.MODEL_FILE_MISSING,
                        message = "Failed to open bundled model asset '$normalized': " +
                            (e.message ?: e.javaClass.simpleName),
                        cause = e,
                    )
                }
            }
        }

        /** Loads a `.tflite` model directly from an on-disk [File]. */
        @JvmStatic
        fun fromFile(file: File): SeparationModelSource = SeparationModelSource {
            if (!file.exists()) {
                throw SessionCreationException(
                    reason = SessionCreationFailureReason.MODEL_FILE_MISSING,
                    message = "Model file does not exist: ${file.path}",
                )
            }
            ResolvedModelPayload.FilePath(file)
        }

        /** Loads a `.tflite` model from caller-provided bytes. */
        @JvmStatic
        fun fromBytes(bytesProvider: suspend () -> ByteArray): SeparationModelSource =
            SeparationModelSource {
                val bytes = bytesProvider()
                if (bytes.isEmpty()) {
                    throw SessionCreationException(
                        reason = SessionCreationFailureReason.INVALID_TFLITE_FORMAT,
                        message = "In-memory model payload is empty",
                    )
                }
                ResolvedModelPayload.InMemoryBytes(bytes)
            }
    }
}
