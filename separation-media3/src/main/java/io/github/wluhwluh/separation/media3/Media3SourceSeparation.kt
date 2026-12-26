package io.github.wluhwluh.separation.media3

import android.content.Context
import androidx.annotation.OptIn
import androidx.media3.common.util.UnstableApi
import io.github.wluhwluh.separation.core.model.SeparationModelSource
import io.github.wluhwluh.separation.core.runtime.NativeCpuRuntimeProvider
import io.github.wluhwluh.separation.core.runtime.SourceSeparationRuntimeProvider
import io.github.wluhwluh.separation.media3.playback.DefaultPassthroughFallbackProbe
import io.github.wluhwluh.separation.media3.playback.LocalPcmDecoderProbe
import io.github.wluhwluh.separation.media3.playback.PassthroughFallbackProbe
import io.github.wluhwluh.separation.media3.playback.PlaybackSeparationCoordinator
import io.github.wluhwluh.separation.media3.playback.RealSourceSeparationController
import io.github.wluhwluh.separation.media3.playback.SourceSeparationController
import io.github.wluhwluh.separation.media3.playback.SourceSeparationPlaybackHooks
import io.github.wluhwluh.separation.media3.preferences.DataStoreSourceSeparationPreferencesStore
import io.github.wluhwluh.separation.media3.preferences.SourceSeparationPreferencesStore

/**
 * Configuration for [Media3SourceSeparation.create].
 *
 * Hosts supply a read-only [SeparationModelSource] — typically
 * [SeparationModelSource.fromAsset] for bundled APK weights (loaded directly into memory without
 * extracting a duplicate copy to flash) or `RepositoryModelSource` from the optional
 * `:separation-model-download` module for downloadable / SAF-imported weights.
 */
data class Media3SourceSeparationConfig(
    val modelSource: SeparationModelSource,
    val numCpuThreads: Int? = null,
    val localPcmDecoderProbe: LocalPcmDecoderProbe? = null,
    val useReflectiveFfmpegFallback: Boolean = true,
    val autoMonitorAudioRouteChanges: Boolean = true,
    val preferencesStore: SourceSeparationPreferencesStore? = null,
    val passthroughFallbackProbe: PassthroughFallbackProbe? = null,
)

/**
 * DI-free public facade bundling the Media3 playback hooks, headless controller, and core
 * model/runtime dependencies for straightforward integration into any Media3 (`ExoPlayer`) app.
 */
@OptIn(UnstableApi::class)
class Media3SourceSeparation internal constructor(
    val runtimeProvider: SourceSeparationRuntimeProvider,
    val modelSource: SeparationModelSource,
    val preferencesStore: SourceSeparationPreferencesStore,
    val coordinator: PlaybackSeparationCoordinator,
    val controller: SourceSeparationController,
) : AutoCloseable {

    val playbackHooks: SourceSeparationPlaybackHooks
        get() = coordinator

    override fun close() {
        controller.close()
        coordinator.release()
        runtimeProvider.release()
    }

    companion object {
        /**
         * Creates a [Media3SourceSeparation] instance backed by a `.tflite` model bundled inside
         * the host APK's `assets/` directory (loaded directly into memory with zero duplicate disk
         * copies).
         */
        @JvmStatic
        fun createFromAsset(
            context: Context,
            assetPath: String,
        ): Media3SourceSeparation = create(
            context = context,
            modelSource = SeparationModelSource.fromAsset(context, assetPath),
        )

        @JvmStatic
        fun create(
            context: Context,
            modelSource: SeparationModelSource,
        ): Media3SourceSeparation = create(
            context = context,
            config = Media3SourceSeparationConfig(modelSource = modelSource),
        )

        @JvmStatic
        fun create(
            context: Context,
            config: Media3SourceSeparationConfig,
        ): Media3SourceSeparation {
            val appContext = context.applicationContext
            val runtimeProvider = NativeCpuRuntimeProvider()
            val preferencesStore = config.preferencesStore
                ?: DataStoreSourceSeparationPreferencesStore(appContext)
            val probe = config.passthroughFallbackProbe ?: DefaultPassthroughFallbackProbe(
                extraProbe = config.localPcmDecoderProbe,
                useReflectiveFfmpegFallback = config.useReflectiveFfmpegFallback,
            )
            val coordinator = PlaybackSeparationCoordinator(
                context = appContext,
                runtimeProvider = runtimeProvider,
                modelSource = config.modelSource,
                passthroughProbe = probe,
                numCpuThreads = config.numCpuThreads,
                autoMonitorAudioRouteChanges = config.autoMonitorAudioRouteChanges,
            )
            val controller = RealSourceSeparationController(
                coordinator = coordinator,
                preferencesStore = preferencesStore,
            )
            return Media3SourceSeparation(
                runtimeProvider = runtimeProvider,
                modelSource = config.modelSource,
                preferencesStore = preferencesStore,
                coordinator = coordinator,
                controller = controller,
            )
        }
    }
}
