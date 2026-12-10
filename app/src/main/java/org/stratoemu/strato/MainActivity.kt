/*
 * SPDX-License-Identifier: MPL-2.0
 * Copyright © 2020 Skyline Team and Contributors (https://github.com/skyline-emu/)
 */

package org.stratoemu.strato

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.graphics.Color
import android.net.Uri
import android.os.Bundle
import android.provider.DocumentsContract
import android.view.View
import android.view.inputmethod.InputMethodManager
import androidx.activity.OnBackPressedCallback
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.appcompat.app.AppCompatActivity
import androidx.appcompat.app.AppCompatDelegate
import androidx.core.content.res.use
import androidx.core.view.WindowCompat
import androidx.core.view.isInvisible
import androidx.core.view.isVisible
import androidx.documentfile.provider.DocumentFile
import androidx.preference.PreferenceManager
import androidx.recyclerview.widget.GridLayoutManager
import androidx.recyclerview.widget.RecyclerView
import com.google.android.material.dialog.MaterialAlertDialogBuilder
import com.google.android.material.snackbar.Snackbar
import dagger.hilt.android.AndroidEntryPoint
import org.stratoemu.strato.adapter.*
import org.stratoemu.strato.data.AppItem
import org.stratoemu.strato.data.AppItemTag
import org.stratoemu.strato.databinding.MainActivityBinding
import org.stratoemu.strato.loader.AppEntry
import org.stratoemu.strato.loader.LoaderResult
import org.stratoemu.strato.provider.DocumentsProvider
import org.stratoemu.strato.settings.AppSettings
import org.stratoemu.strato.settings.EmulationSettings
import org.stratoemu.strato.settings.SettingsActivity
import org.stratoemu.strato.utils.GpuDriverHelper
import org.stratoemu.strato.utils.WindowInsetsHelper
import java.io.IOException
import javax.inject.Inject
import kotlin.math.ceil
import com.google.android.material.R as MaterialR

@AndroidEntryPoint
class MainActivity : AppCompatActivity() {

    private val binding by lazy { MainActivityBinding.inflate(layoutInflater) }

    @Inject
    lateinit var appSettings : AppSettings

    private val adapter = GenericAdapter()

    private val layoutType get() = LayoutType.values()[appSettings.layoutType]

    private val viewModel by viewModels<MainViewModel>()

    private var appEntries : List<AppEntry>? = null

    enum class SortingOrder {
        AlphabeticalAsc,
        AlphabeticalDesc
    }

    private var refreshIconVisible = false
        set(visible) {
            field = visible
            binding.refreshIcon.apply {
                if (visible != isVisible) {
                    binding.refreshIcon.alpha = if (visible) 0f else 1f
                    animate().alpha(if (visible) 1f else 0f).withStartAction { isVisible = true }.withEndAction { isInvisible = !visible }.apply { duration = 500 }.start()
                }
            }
        }

    private val documentPicker = registerForActivityResult(ActivityResultContracts.OpenDocumentTree()) {
        it?.let { uri ->
            contentResolver.takePersistableUriPermission(uri, Intent.FLAG_GRANT_READ_URI_PERMISSION)
            appSettings.searchLocation = uri.toString()

            loadRoms(false)
        }
    }

    private val settingsCallback = registerForActivityResult(ActivityResultContracts.StartActivityForResult()) {
        if (appSettings.refreshRequired) loadRoms(false)
    }

    private fun AppItem.toViewItem() = AppViewItem(layoutType, this, ::selectStartGame, ::selectShowGameDialog)

    override fun onCreate(savedInstanceState : Bundle?) {
        // Need to create new instance of settings, dependency injection happens
        AppCompatDelegate.setDefaultNightMode(
            when ((AppSettings(this).appTheme)) {
                0 -> AppCompatDelegate.MODE_NIGHT_NO
                1 -> AppCompatDelegate.MODE_NIGHT_YES
                2 -> AppCompatDelegate.MODE_NIGHT_FOLLOW_SYSTEM
                else -> AppCompatDelegate.MODE_NIGHT_UNSPECIFIED
            }
        )
        super.onCreate(savedInstanceState)

        setContentView(binding.root)
        WindowCompat.setDecorFitsSystemWindows(window, false)
        WindowInsetsHelper.applyToActivity(binding.root, binding.appList)

        PreferenceManager.setDefaultValues(this, R.xml.app_preferences, false)
        PreferenceManager.setDefaultValues(this, R.xml.emulation_preferences, false)

        binding.subText.text = BuildConfig.VERSION_NAME
        // The first click event is consumed by the focus acquisition
        // Subsequent clicks should be interpreted as a request to clear focus
        binding.subText.setOnClickListener { if (it.isFocused) binding.subText.clearFocus() }

        binding.appList.setHasFixedSize(true)

        setupAppList()

        binding.swipeRefreshLayout.apply {
            setProgressBackgroundColorSchemeColor(
                obtainStyledAttributes(intArrayOf(MaterialR.attr.colorSurfaceVariant)).use { it.getColor(0, Color.BLACK) })
            setColorSchemeColors(obtainStyledAttributes(intArrayOf(MaterialR.attr.colorPrimary)).use { it.getColor(0, Color.WHITE) })
            post { setDistanceToTriggerSync(binding.swipeRefreshLayout.height / 3) }
            setOnRefreshListener { loadRoms(false) }
        }

        viewModel.stateData.observe(this, ::handleState)
        loadRoms(!appSettings.refreshRequired)

        binding.searchBar.apply {
            binding.logIcon.setOnClickListener {
                val file = DocumentFile.fromSingleUri(this@MainActivity, DocumentsContract.buildDocumentUri(DocumentsProvider.AUTHORITY, "${DocumentsProvider.ROOT_ID}/logs/emulation.log"))!!
                if (file.exists() && file.length() != 0L) {
                    MaterialAlertDialogBuilder(this@MainActivity)
                        .setTitle("Diagnostic logs")
                        .setItems(arrayOf("Copy GPU diagnostic report", "Share full log")) { _, which ->
                            if (which == 0) copyGpuDiagnosticReport(file.uri) else shareFullLog(file.uri)
                        }
                        .show()
                } else {
                    Snackbar.make(this@MainActivity.findViewById(android.R.id.content), getString(R.string.logs_not_found), Snackbar.LENGTH_SHORT).show()
                }
            }
            binding.settingsIcon.setOnClickListener { settingsCallback.launch(Intent(context, SettingsActivity::class.java)) }
            binding.refreshIcon.setOnClickListener { loadRoms(false) }
            addTextChangedListener(afterTextChanged = { editable ->
                editable?.let { text -> adapter.filter.filter(text.toString()) }
            })
        }

        window.decorView.findViewById<View>(android.R.id.content).viewTreeObserver.addOnTouchModeChangeListener { isInTouchMode ->
            refreshIconVisible = !isInTouchMode
        }
    }

    /**
     * Copies a compact, GPU-focused report so users do not need to manually search
     * or paste the complete emulator log.
     */
    private fun copyGpuDiagnosticReport(uri: Uri) {
        try {
            val lines = contentResolver.openInputStream(uri)?.bufferedReader()?.use { it.readLines() }
                ?: throw IOException("Unable to open emulator log")

            // Separate subsystem caps prevent repetitive GPFIFO output hiding other stages.
            val categories = listOf(
                "Startup / game loading" to Regex("(?i)(Starting .+|LoadExeFs|LoadNso|Loader|ROM|game mode|Docked|HOS-|service|fatal|exception|crash)"),
                "GPU / Vulkan initialization" to Regex("(?i)(Vulkan|GPU trace:.*(init|device|driver)|LoadVulkanDriver|ApplyDriverPatches|Physical device|logical device)"),
                "GPFIFO / command processing" to Regex("(?i)(GPFIFO|pushbuffer|MacroState|MacroInterpreter|command batch|command executor)"),
                "Maxwell3D / draw decisions" to Regex("(?i)(Maxwell3D|deferred draw|render decision|draw active|Draw(Indexed)?(Instanced|Indirect)|CheckRenderEnable|draw call)"),
                "Render targets / resources" to Regex("(?i)(render target|framebuffer|texture view|descriptor|constant buffer|vertex buffer|index buffer|surface)"),
                "Shader translation" to Regex("(?i)(graphics shader translation|compute shader translation|shader hash|shader stage|TranslateProgram)"),
                "SPIR-V / shader modules" to Regex("(?i)(SPIR-V|shader module|EmitSPIRV|spirv)"),
                "Graphics pipeline" to Regex("(?i)(graphics pipeline|pipeline creation|pipeline queued|pipeline compile|FindOrCreate|pipeline cache)"),
                "Vulkan execution / synchronization" to Regex("(?i)(vkQueueSubmit|QueueSubmit|queue submit|Vulkan executor|fence|semaphore|command buffer|device lost|VK_ERROR)"),
                "Swapchain / Android presentation" to Regex("(?i)(swapchain|Present|present|GraphicBufferProducer|DequeueBuffer|QueueBuffer|frame queued|Surface|BufferQueue|ANativeWindow)"),
                "Errors / warnings / failures" to Regex("(?i)(\\b(error|warning|fatal|exception|crash|failed|failure|assert|timeout|device lost)\\b|SIGSEGV|SIGABRT)")
            )

            val selectedIndexes = sortedSetOf<Int>()
            val categoryCounts = mutableListOf<Pair<String, Int>>()
            categories.forEach { (label, regex) ->
                val indexes = lines.indices.filter { regex.containsMatchIn(lines[it]) }
                categoryCounts += label to indexes.size
                indexes.takeLast(90).forEach { selectedIndexes.add(it) }
            }

            // Keep the final activity and latest failures even when wording is unfamiliar.
            (lines.size - 100).coerceAtLeast(0).until(lines.size).forEach { selectedIndexes.add(it) }
            val errorRegex = categories.last().second
            val errorIndexes = lines.indices.filter { errorRegex.containsMatchIn(lines[it]) }
            errorIndexes.takeLast(100).forEach { selectedIndexes.add(it) }

            val report = buildString {
                appendLine("STRATO CONSOLIDATED GPU DIAGNOSTIC REPORT")
                appendLine("Total log lines: \${lines.size}")
                appendLine("Selected unique lines: \${selectedIndexes.size}")
                appendLine("Per subsystem: up to 90 recent lines; final 100 log lines; latest 100 error lines")
                appendLine()
                categoryCounts.forEach { (label, count) ->
                    val status = if (count > 0) "FOUND" else "NOT FOUND"
                    appendLine("[\$status] \$label: \$count matching lines")
                }
                appendLine()
                appendLine("---- RECENT ERROR CONTEXT ----")
                if (errorIndexes.isEmpty()) appendLine("No matching error/failure lines found.")
                else errorIndexes.takeLast(100).forEach { appendLine("[\${it + 1}] \${lines[it]}") }
                appendLine()
                appendLine("---- SUBSYSTEM TRACE (chronological; source line numbers included) ----")
                selectedIndexes.forEach { index -> appendLine("[\${index + 1}] \${lines[index]}") }
                appendLine()
                appendLine("Full original log remains available through Strato's Share full log option.")
            }

            val clipboard = getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
            clipboard.setPrimaryClip(ClipData.newPlainText("Strato consolidated GPU diagnostic report", report))
            Snackbar.make(findViewById(android.R.id.content), "Consolidated GPU report copied (\${selectedIndexes.size} lines)", Snackbar.LENGTH_LONG).show()
        } catch (exception: Exception) {
            Snackbar.make(findViewById(android.R.id.content), "Could not generate GPU report: \${exception.message}", Snackbar.LENGTH_LONG).show()
        }
    }

    private fun shareFullLog(uri: Uri) {
        val intent = Intent(Intent.ACTION_SEND)
            .setDataAndType(uri, "text/plain")
            .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            .putExtra(Intent.EXTRA_STREAM, uri)
        startActivity(Intent.createChooser(intent, getString(R.string.log_share_prompt)))
    }

    private fun setAppListDecoration() {
        binding.appList.apply {
            while (itemDecorationCount > 0) removeItemDecorationAt(0)
            when (layoutType) {
                LayoutType.List -> Unit

                LayoutType.Grid, LayoutType.GridCompact -> addItemDecoration(GridSpacingItemDecoration(resources.getDimensionPixelSize(R.dimen.grid_padding)))
            }
        }
    }

    /**
     * This layout manager handles situations where [onFocusSearchFailed] gets called, when possible we always want to focus on the item with the same span index
     */
    private inner class CustomLayoutManager(gridSpan : Int) : GridLayoutManager(this, gridSpan) {
        init {
            spanSizeLookup = object : SpanSizeLookup() {
                override fun getSpanSize(position : Int) = if (layoutType == LayoutType.List || adapter.currentItems[position].fullSpan) gridSpan else 1
            }
        }

        override fun onRequestChildFocus(parent : RecyclerView, state : RecyclerView.State, child : View, focused : View?) : Boolean {
            binding.appBarLayout.setExpanded(false)
            return super.onRequestChildFocus(parent, state, child, focused)
        }

        override fun onFocusSearchFailed(focused : View, focusDirection : Int, recycler : RecyclerView.Recycler, state : RecyclerView.State) : View? {
            val nextFocus = super.onFocusSearchFailed(focused, focusDirection, recycler, state)
            when (focusDirection) {
                View.FOCUS_DOWN -> {
                    return null
                }

                View.FOCUS_UP -> {
                    if (nextFocus?.isFocusable != true) {
                        binding.searchBar.requestFocus()
                        binding.appBarLayout.setExpanded(true)
                        binding.appList.smoothScrollToPosition(0)
                        return null
                    }
                }
            }
            return nextFocus
        }
    }

    private fun setupAppList() {
        binding.appList.adapter = adapter

        val itemWidth = 225
        val metrics = resources.displayMetrics
        val gridSpan = ceil((metrics.widthPixels / metrics.density) / itemWidth).toInt()

        binding.appList.layoutManager = CustomLayoutManager(gridSpan)
        setAppListDecoration()

        if (appSettings.searchLocation.isEmpty()) documentPicker.launch(null)
    }

    private fun getAppItems() = mutableListOf<AppViewItem>().apply {
        appEntries?.let { entries ->
            sortGameList(entries.toList()).forEach { entry ->
                add(AppItem(entry).toViewItem())
            }
        }
    }

    private fun sortGameList(gameList : List<AppEntry>) : List<AppEntry> {
        val sortedApps : MutableList<AppEntry> = mutableListOf()
        gameList.forEach { entry ->
            if (!appSettings.filterInvalidFiles || entry.loaderResult != LoaderResult.ParsingError)
                sortedApps.add(entry)
        }
        when (appSettings.sortAppsBy) {
            SortingOrder.AlphabeticalAsc.ordinal -> sortedApps.sortBy { it.name }
            SortingOrder.AlphabeticalDesc.ordinal -> sortedApps.sortByDescending { it.name }
        }
        return sortedApps
    }

    private fun handleState(state : MainState) = when (state) {
        MainState.Loading -> {
            binding.refreshIcon.apply { animate().rotation(rotation - 180f) }
            binding.swipeRefreshLayout.isRefreshing = true
        }

        is MainState.Loaded -> {
            binding.swipeRefreshLayout.isRefreshing = false

            appEntries = state.items
            populateAdapter()
        }

        is MainState.Error -> Snackbar.make(findViewById(android.R.id.content), getString(R.string.error) + ": ${state.ex.localizedMessage}", Snackbar.LENGTH_SHORT).show()
    }

    private fun selectStartGame(appItem : AppItem) {
        if (binding.swipeRefreshLayout.isRefreshing) return

        if (appSettings.selectAction) {
            AppDialog.newInstance(appItem).show(supportFragmentManager, "game")
        } else if (appItem.loaderResult == LoaderResult.Success) {
            startActivity(Intent(this, EmulationActivity::class.java).apply {
                putExtra(AppItemTag, appItem)
                putExtra(EmulationActivity.ReturnToMainTag, true)
            })
        }
    }

    private fun selectShowGameDialog(appItem : AppItem) {
        if (binding.swipeRefreshLayout.isRefreshing) return

        AppDialog.newInstance(appItem).show(supportFragmentManager, "game")
    }

    private fun loadRoms(loadFromFile : Boolean) {
        if (!loadFromFile) {
            binding.romPlaceholder.isVisible = true
            binding.romPlaceholder.text = getString(R.string.searching_roms)
        }
        viewModel.loadRoms(this, loadFromFile, Uri.parse(appSettings.searchLocation), EmulationSettings.global.systemLanguage)
        appSettings.refreshRequired = false
    }

    private fun populateAdapter() {
        val items = getAppItems()
        if (items.isEmpty())
            binding.romPlaceholder.text = getString(R.string.no_rom)
        else
            binding.romPlaceholder.isVisible = false
        adapter.setItems(items)
    }

    private val onBackPressedCallback = object : OnBackPressedCallback(true) {
        override fun handleOnBackPressed() {
            binding.searchBar.apply {
                val inputMethodManager = context.getSystemService(INPUT_METHOD_SERVICE) as InputMethodManager
                if (!inputMethodManager.hideSoftInputFromWindow(windowToken, 0)) {
                    text = ""
                    clearFocus()
                }
            }
            isEnabled = binding.searchBar.hasFocus() || binding.searchBar.text.isNotEmpty()
        }
    }

    override fun onStart() {
        super.onStart()

        binding.searchBar.addTextChangedListener { text ->
            if (!onBackPressedCallback.isEnabled && !text.isNullOrEmpty()) {
                onBackPressedCallback.isEnabled = true
            }
        }

        onBackPressedDispatcher.addCallback(this, onBackPressedCallback)
        onBackPressedCallback.isEnabled = binding.searchBar.hasFocus() || binding.searchBar.text.isNotEmpty()
    }

    override fun onResume() {
        super.onResume()

        // Try to return to normal GPU clocks upon resuming back to main activity, to avoid GPU being stuck at max clocks after a crash
        GpuDriverHelper.forceMaxGpuClocks(false)

        var layoutTypeChanged = false
        for (appViewItem in adapter.allItems.filterIsInstance(AppViewItem::class.java)) {
            if (layoutType != appViewItem.layoutType) {
                appViewItem.layoutType = layoutType
                layoutTypeChanged = true
            } else {
                break
            }
        }

        if (layoutTypeChanged) {
            setAppListDecoration()
            adapter.notifyItemRangeChanged(0, adapter.currentItems.size)
        }

        viewModel.checkRomHash(Uri.parse(appSettings.searchLocation), EmulationSettings.global.systemLanguage)
    }
}
