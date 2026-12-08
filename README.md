# media3-causal-separation

Headless, UI-agnostic, real-time causal vocal/accompaniment source separation library for Android and Jetpack Media3 (`ExoPlayer`).

## Modules

- `:separation-core`: Pure Kotlin causal streaming DSP (`1..24` channels, Kaiser-windowed polyphase Sinc resampler, causal AGC, `0`-offset WOLA), TFLite FlatBuffer I/O contract preflight, model downloader/repository, and self-contained 4-ABI CPU native inference runtime (`bs-tfc-tdf-cpu-runtime`, Apache-2.0). Zero Media3, zero UI, and zero Google Play Services dependencies.
- `:separation-media3`: Drop-in Media3 real-time `ForwardingAudioSink` + `TrackSelector` integration preserving downstream `AudioProcessor`s (`ReplayGain`, `Balance`, `SkipSilence`, `Sonic`), `AudioEffect`/EQ sessions, `audioFloatOutput`, gapless transitions, paused zero-offset refill, and calibrated low-latency live blend mixing, plus a DI-free headless controller. Zero UI and zero localized string resources.

## Model Source Policy (Host-Specified)

This library freezes the **model I/O & DSP contract** (`causal-bs-tfc-tdf-v7`), **without hardcoding any default model download URL or SHA-256**. Host applications must explicitly supply a `PinnedReleaseModelSpec` (or pass `null` when supporting only custom URL / local file import).

Recommended compatible model releases are published at **`https://github.com/WluhWluh/causal-bs-tfc-tdf`**, for example:

```kotlin
val modelSpec = PinnedReleaseModelSpec(
    modelId = "pool539-200k-fp16",
    contractId = CausalBand5ModelContract.CONTRACT_ID,
    releaseTag = "v1.0.0",
    assetFileName = "pool539-200k-fp16.tflite",
    primaryUrl = "https://github.com/WluhWluh/causal-bs-tfc-tdf/releases/download/v1.0.0/pool539-200k-fp16.tflite",
    expectedByteSize = 2_608_148L,
    expectedSha256 = "8ee06e8d67d803c30f4068b4267abfc7517fee0b1ece410e10da95f8b247ecd2",
)
```

## Quick Start (Media3 / ExoPlayer)

```kotlin
val separation = Media3SourceSeparation.create(
    context = applicationContext,
    config = Media3SourceSeparationConfig(
        pinnedModelSpec = modelSpec, // or null for custom URL / local import only
    ),
)
val hooks = separation.playbackHooks

val renderersFactory = object : DefaultRenderersFactory(context) {
    override fun buildAudioSink(
        context: Context,
        enableFloatOutput: Boolean,
        enableAudioOutputPlaybackParams: Boolean,
    ): AudioSink {
        val baseSink = DefaultAudioSink.Builder(context)
            .setAudioProcessors(arrayOf(/* your AudioProcessors */))
            .setEnableFloatOutput(enableFloatOutput)
            .setEnableAudioOutputPlaybackParameters(enableAudioOutputPlaybackParams)
            .build()
        return hooks.wrapAudioSink(baseSink)
    }
}

val player = ExoPlayer.Builder(context, renderersFactory)
    .setTrackSelector(hooks.createTrackSelector(context))
    .build()
hooks.attachPlayer(player)
```

### Integration Notes

- **Audio Offload**: Combine user offload preference with `hooks.isAudioOffloadBlocked` via `effectiveAudioOffloadFlow(...)`.
- **Audio Route Changes**: By default (`autoMonitorAudioRouteChanges = true`), `attachPlayer(player)` registers an `AudioManager.AudioDeviceCallback` and unregisters it on `release()`. Hosts with custom active-route observers can additionally call `hooks.onAudioRouteChanged()`.
- **Custom `DefaultTrackSelector` Subclasses**: Compose `SeparationTrackSelectorHelper` in your own `DefaultTrackSelector` subclass and register it with `hooks.attachTrackBridge(helper)`.
- **Custom Software PCM Decoders**: Supply `localPcmDecoderProbe = LocalPcmDecoderProbe { mime -> ... }` in `Media3SourceSeparationConfig`. Optional Media3/Jellyfin FFmpeg decoder libraries are detected safely via reflection by default (`useReflectiveFfmpegFallback = true`).
- **User Notifications & Localization**: Collect `hooks.playbackEvents` and map each `SeparationPlaybackEvent` to localized UI feedback in the host app.
- **Lifecycle**: Call `hooks.release()` when tearing down the player service, and `separation.close()` when disposing the facade.

## Building from Source (Composite Build / F-Droid)

In your app's `settings.gradle.kts`, include this repository (e.g. via Git Submodule) using Gradle Composite Build:

```kotlin
includeBuild("third_party/media3-causal-separation") {
    dependencySubstitution {
        substitute(module("io.github.wluhwluh:separation-core")).using(project(":separation-core"))
        substitute(module("io.github.wluhwluh:separation-media3")).using(project(":separation-media3"))
    }
}
```

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
