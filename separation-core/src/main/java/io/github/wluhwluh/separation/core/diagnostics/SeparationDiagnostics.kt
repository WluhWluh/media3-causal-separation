package io.github.wluhwluh.separation.core.diagnostics

import android.util.Log
import java.util.Locale
import java.util.concurrent.atomic.AtomicLong

/**
 * Debug-only lightweight timestamp/event sink for investigating post-seek latency and wet/dry
 * startup behavior across Rhythm and the separation pipeline.
 *
 * Disabled by default so release playback only pays a single volatile read at each call site.
 * Hosts enable it explicitly in diagnostic builds; all events go to logcat under [TAG] and carry
 * a nanosecond timestamp plus the elapsed time since the most recent [noteSeek] trigger.
 */
object SeparationDiagnostics {
    const val TAG = "RhythmSepDiag"

    @Volatile
    var enabled: Boolean = false

    private val seekOriginNs = AtomicLong(0L)

    fun noteSeek(source: String, detail: String) {
        if (!enabled) return
        val nowNs = System.nanoTime()
        seekOriginNs.set(nowNs)
        Log.i(TAG, format(nowNs, "SEEK", "$source $detail"))
    }

    fun event(stage: String, message: String) {
        if (!enabled) return
        Log.i(TAG, format(System.nanoTime(), stage, message))
    }

    private fun format(nowNs: Long, stage: String, message: String): String {
        val origin = seekOriginNs.get()
        val sinceSeek = if (origin > 0L) {
            String.format(Locale.US, "+%.2fms", (nowNs - origin) / 1_000_000.0)
        } else {
            "preSeek"
        }
        return "ns=$nowNs $sinceSeek [$stage] $message"
    }
}
