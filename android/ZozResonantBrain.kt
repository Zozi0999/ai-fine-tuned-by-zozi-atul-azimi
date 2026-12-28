package com.zoz.z21router.stt

import android.content.Context
import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.exp
import kotlin.math.sqrt

class ZozResonantBrain(
    private val audioDim: Int,
    private val keyDim: Int,
    private val vocabSize: Int,
    private val minSim: Float,
    private val temp: Float,
    private val gateScale: Float,
    private val audioProjWeight: FloatArray,
    private val audioProjBias: FloatArray,
    private val stepProjWeight: ShortArray,
    private val userFile: File
) {
    private val mKeys = ArrayList<FloatArray>()
    private val mTargets = ArrayList<Int>()

    companion object {
        private fun halfToFloat(hbits: Short): Float {
            val h = hbits.toInt() and 0xFFFF
            var mant = h and 0x03FF
            var exp = h and 0x7C00
            if (exp == 0x7C00) exp = 0x3FC00
            else if (exp != 0) {
                exp += 0x1C000
                if (mant == 0 && exp > 0x1C400) return java.lang.Float.intBitsToFloat((h and 0x8000) shl 16 or (exp shl 13) or 0x3FF)
            } else if (mant != 0) {
                exp = 0x1C400
                do {
                    mant = mant shl 1
                    exp -= 0x400
                } while ((mant and 0x400) == 0)
                mant = mant and 0x3FF
            }
            return java.lang.Float.intBitsToFloat((h and 0x8000) shl 16 or ((exp or mant) shl 13))
        }

        fun load(context: Context, assetPath: String = "models/zoz_whisper_pro_id_en_int8/resonant_brain_v2.bin"): ZozResonantBrain {
            val bytes = context.assets.open(assetPath).use { it.readBytes() }
            val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
            val magic = ByteArray(4).also { bb.get(it) }
            require(String(magic) == "ZRBN") { "Format resonant_brain_v2.bin tidak valid" }

            val version = bb.int
            val audioDim = bb.int
            val keyDim = bb.int
            val vocabSize = bb.int
            val minSim = bb.float
            val temp = bb.float
            val gateScale = bb.float
            val nFrag = bb.int

            val aWeight = FloatArray(keyDim * audioDim) { halfToFloat(bb.short) }
            val aBias = FloatArray(keyDim) { bb.float }
            val sWeight = ShortArray(vocabSize * keyDim) { bb.short }

            val userFile = File(context.filesDir, "user_resonant_fragments.bin")
            val brain = ZozResonantBrain(audioDim, keyDim, vocabSize, minSim, temp, gateScale, aWeight, aBias, sWeight, userFile)

            for (i in 0 until nFrag) {
                val k = FloatArray(keyDim) { halfToFloat(bb.short) }
                val tgt = bb.int
                brain.mKeys.add(k)
                brain.mTargets.add(tgt)
            }
            brain.loadUserFragments()
            return brain
        }
    }

    fun computeAudioSig(encHidden: FloatArray, activeFrames: Int): FloatArray {
        val sig = FloatArray(audioDim)
        val frames = activeFrames.coerceIn(1, 1500)
        for (f in 0 until frames) {
            val off = f * audioDim
            for (d in 0 until audioDim) sig[d] += encHidden[off + d]
        }
        var norm = 1e-8f
        for (d in 0 until audioDim) {
            sig[d] /= frames
            norm += sig[d] * sig[d]
        }
        val inv = 1f / sqrt(norm)
        for (d in 0 until audioDim) sig[d] *= inv
        return sig
    }

    fun makeQuery(audioSig: FloatArray, prevToken: Int): FloatArray {
        val q = FloatArray(keyDim)
        val tok = prevToken.coerceIn(0, vocabSize - 1)
        val tokOff = tok * keyDim
        var norm = 1e-8f
        for (i in 0 until keyDim) {
            var acc = audioProjBias[i] + halfToFloat(stepProjWeight[tokOff + i])
            val rowOff = i * audioDim
            for (j in 0 until audioDim) acc += audioProjWeight[rowOff + j] * audioSig[j]
            q[i] = acc
            norm += acc * acc
        }
        val inv = 1f / sqrt(norm)
        for (i in 0 until keyDim) q[i] *= inv
        return q
    }

    fun applyResonantBoost(logits: FloatArray, audioSig: FloatArray, prevToken: Int): FloatArray {
        if (mKeys.isEmpty()) return makeQuery(audioSig, prevToken)
        val q = makeQuery(audioSig, prevToken)
        val n = mKeys.size
        val sims = FloatArray(n)
        var maxSim = Float.NEGATIVE_INFINITY
        var anyMatch = false

        for (i in 0 until n) {
            val k = mKeys[i]
            var dot = 0f
            for (d in 0 until keyDim) dot += k[d] * q[d]
            sims[i] = dot
            if (dot >= minSim) anyMatch = true
            if (dot > maxSim) maxSim = dot
        }

        val weights = FloatArray(n)
        var wSum = 1e-8f
        for (i in 0 until n) {
            if (anyMatch && sims[i] < minSim) {
                weights[i] = 0f
            } else {
                val w = exp(((sims[i] - maxSim) / temp).toDouble()).toFloat()
                weights[i] = w
                wSum += w
            }
        }

        for (i in 0 until n) {
            if (weights[i] > 0f) {
                val tgt = mTargets[i]
                if (tgt in logits.indices) logits[tgt] += (weights[i] / wSum) * gateScale
            }
        }
        return q
    }

    @Synchronized
    fun learnFromSurprise(audioSig: FloatArray, tokenSequence: IntArray) {
        if (tokenSequence.size < 2) return
        val newEntries = ArrayList<Pair<FloatArray, Int>>()
        for (t in 0 until tokenSequence.size - 1) {
            val q = makeQuery(audioSig, tokenSequence[t])
            val tgt = tokenSequence[t + 1]
            mKeys.add(q)
            mTargets.add(tgt)
            newEntries.add(q to tgt)
        }
        appendUserFragments(newEntries)
    }

    private fun appendUserFragments(items: List<Pair<FloatArray, Int>>) {
        DataOutputStream(FileOutputStream(userFile, true)).use { out ->
            for ((k, tgt) in items) {
                for (v in k) out.writeFloat(v)
                out.writeInt(tgt)
            }
        }
    }

    private fun loadUserFragments() {
        if (!userFile.exists()) return
        val recBytes = keyDim * 4 + 4
        val count = (userFile.length() / recBytes).toInt()
        DataInputStream(userFile.inputStream().buffered()).use { inp ->
            repeat(count) {
                val k = FloatArray(keyDim) { inp.readFloat() }
                val tgt = inp.readInt()
                mKeys.add(k)
                mTargets.add(tgt)
            }
        }
    }
}
