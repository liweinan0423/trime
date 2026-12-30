/*
 * SPDX-FileCopyrightText: 2026 Weinan
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

package com.osfans.trime.ime.lm

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import com.osfans.trime.util.appContext
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import org.json.JSONArray
import timber.log.Timber
import java.nio.LongBuffer
import kotlin.math.exp
import kotlin.math.ln

/**
 * Candidate reranking with a small self-trained character-level LM
 * (29.4M params, weight-grouped int8 ONNX, vocab 8192).
 *
 * The model is loaded lazily on a background dispatcher; until it is ready
 * (or if anything fails) [rerank] returns null and callers keep the
 * original librime order.
 */
object LmReranker {
    /** Master switch for LM reranking. */
    const val ENABLED = true

    /** Only the first this many candidates are reranked. */
    const val MAX_CANDIDATES = 9

    private const val MODEL_ASSET = "ime-lm/ime-lm-w8.onnx"
    private const val VOCAB_ASSET = "ime-lm/vocab.json"
    private const val MAX_CONTEXT_CHARS = 64
    private const val UNK_ID = 3L
    private const val PAD_ID = 0L

    @Volatile
    private var session: OrtSession? = null

    @Volatile
    private var vocab: Map<String, Long>? = null

    @Volatile
    private var loadFailed = false

    @Volatile
    private var loading = false

    val isReady: Boolean get() = session != null && vocab != null

    /** Kicks off model loading once; safe to call repeatedly. */
    fun ensureLoaded(scope: CoroutineScope) {
        if (!ENABLED || isReady || loadFailed || loading) return
        loading = true
        scope.launch(Dispatchers.IO) {
            try {
                val assets = appContext.assets
                val vocabJson = assets.open(VOCAB_ASSET).bufferedReader().use { it.readText() }
                val array = JSONArray(vocabJson)
                val map = HashMap<String, Long>(array.length() * 2)
                for (i in 0 until array.length()) {
                    map[array.getString(i)] = i.toLong()
                }
                val modelBytes = assets.open(MODEL_ASSET).use { it.readBytes() }
                val options = OrtSession.SessionOptions().apply {
                    setIntraOpNumThreads(4)
                    setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                }
                val created = OrtEnvironment.getEnvironment().createSession(modelBytes, options)
                vocab = map
                session = created
                Timber.i("LmReranker ready, vocab=${map.size}, model=${modelBytes.size / 1024}KB")
            } catch (e: Throwable) {
                loadFailed = true
                Timber.w(e, "LmReranker failed to load, reranking disabled")
            } finally {
                loading = false
            }
        }
    }

    private fun encode(text: String, map: Map<String, Long>): LongArray =
        LongArray(text.length) { map[text[it].toString()] ?: UNK_ID }

    /**
     * Scores [candidates] by mean log-probability of the candidate characters
     * given [context], and returns display indices into the original list
     * (best first), or null when reranking is unavailable / not applicable.
     *
     * All candidates share one batch; sequences are right-padded to the same
     * length. Padding sits after the candidate characters, so causal
     * attention never sees it and RoPE positions of real tokens are exact.
     */
    fun rerank(context: String, candidates: List<String>): IntArray? {
        if (!ENABLED) return null
        val sess = session ?: return null
        val map = vocab ?: return null
        val n = minOf(candidates.size, MAX_CANDIDATES)
        if (n <= 1 || context.isEmpty()) return null
        return try {
            val ctx = encode(context.takeLast(MAX_CONTEXT_CHARS), map)
            val candIds = (0 until n).map { encode(candidates[it], map) }
            if (candIds.any { it.isEmpty() }) return null
            val seqLen = ctx.size + candIds.maxOf { it.size }
            val ids = LongArray(n * seqLen) { PAD_ID }
            for (row in 0 until n) {
                ctx.copyInto(ids, row * seqLen)
                candIds[row].copyInto(ids, row * seqLen + ctx.size)
            }
            val env = OrtEnvironment.getEnvironment()
            val tensor = OnnxTensor.createTensor(
                env,
                LongBuffer.wrap(ids),
                longArrayOf(n.toLong(), seqLen.toLong()),
            )
            val scores = DoubleArray(n)
            tensor.use {
                sess.run(mapOf("ids" to tensor)).use { result ->
                    @Suppress("UNCHECKED_CAST")
                    val logits = result.iterator().next().value.value as Array<Array<FloatArray>>
                    for (row in 0 until n) {
                        var sum = 0.0
                        val cand = candIds[row]
                        for (i in cand.indices) {
                            // logits at position p predict token p + 1
                            val pos = ctx.size + i - 1
                            sum += logProb(logits[row][pos], cand[i].toInt())
                        }
                        scores[row] = sum / cand.size
                    }
                }
            }
            (0 until n).sortedByDescending { scores[it] }.toIntArray()
        } catch (e: Throwable) {
            Timber.w(e, "LmReranker inference failed, keeping original order")
            null
        }
    }

    private fun logProb(logits: FloatArray, tokenId: Int): Double {
        var max = Float.NEGATIVE_INFINITY
        for (v in logits) if (v > max) max = v
        var sumExp = 0.0
        for (v in logits) sumExp += exp((v - max).toDouble())
        return (logits[tokenId] - max).toDouble() - ln(sumExp)
    }
}
