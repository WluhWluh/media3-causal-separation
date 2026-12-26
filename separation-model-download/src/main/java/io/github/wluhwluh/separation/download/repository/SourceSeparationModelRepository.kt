package io.github.wluhwluh.separation.download.repository

import android.net.Uri
import io.github.wluhwluh.separation.download.model.LocalModelState
import io.github.wluhwluh.separation.download.model.ModelTransferState
import io.github.wluhwluh.separation.download.model.PinnedReleaseModelSpec
import kotlinx.coroutines.flow.StateFlow

interface SourceSeparationModelRepository {
    /** Host-supplied release descriptor for official download and hash matching, or `null` when unpinned. */
    val pinnedSpec: PinnedReleaseModelSpec?
    val transferState: StateFlow<ModelTransferState>

    /** Reads the current model slot from disk. */
    suspend fun inspectLocalModel(): LocalModelState

    suspend fun downloadOfficialModel(): Result<LocalModelState.Present>
    suspend fun downloadModelFromUrl(url: String): Result<LocalModelState.Present>
    suspend fun importLocalModel(uri: Uri): Result<LocalModelState.Present>

    fun cancelTransfer()

    suspend fun deleteLocalModel()
}
