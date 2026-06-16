import kotlin.math.sqrt
import kotlin.random.Random

fun euclideanSelected(a: DoubleArray, b: DoubleArray, selected: List<Int>): Double {
    var sum = 0.0
    for (i in selected) {
        val diff = a[i] - b[i]
        sum += diff * diff
    }
    return sqrt(sum)
}

fun predictKNNSelected(
    sample: Sample,
    train: List<Sample>,
    selected: List<Int>,
    k: Int = 3
): Int {
    val heap = java.util.PriorityQueue<Pair<Double, Int>>(k + 1,
        compareByDescending { it.first }
    )

    for (neighbor in train) {
        val dist = euclideanSelected(neighbor.features, sample.features, selected)
        heap.add(Pair(dist, neighbor.label))
        if (heap.size > k) heap.poll()
    }

    val ones  = heap.count { it.second == 1 }
    val zeros = heap.size - ones
    return if (ones > zeros) 1 else 0
}


data class FoldSplit(
    val trainIndices: List<Int>,
    val testIndices: List<Int>
)

fun buildFolds(dataset: List<Sample>, folds: Int = 10): List<FoldSplit> {
    val indices = dataset.indices.shuffled()
    val foldBuckets = MutableList(folds) { mutableListOf<Int>() }
    indices.forEachIndexed { i, idx -> foldBuckets[i % folds].add(idx) }

    // ✅ Precompute train/test index lists for all 10 folds
    return List(folds) { k ->
        FoldSplit(
            trainIndices = foldBuckets.filterIndexed { idx, _ -> idx != k }.flatten(),
            testIndices  = foldBuckets[k]
        )
    }
}

/*fun fitnessFunctionCV(
    dataset: List<Sample>,
    folds: List<FoldSplit>
): (DoubleArray) -> Double {

    return { position ->
        val selected = decodePosition(position)
        if (selected.isEmpty()) {
            Double.MAX_VALUE
        } else {
            var totalCorrect = 0
            var totalSamples = 0

            for (fold in folds) {
                // ✅ No array allocation — uses original features directly
                val trainSamples = fold.trainIndices.map { dataset[it] }
                val testSamples  = fold.testIndices.map  { dataset[it] }

                for (t in testSamples) {
                    if (predictKNNSelected(t, trainSamples, selected) == t.label)
                        totalCorrect++
                    totalSamples++
                }
            }

            1.0 - totalCorrect.toDouble() / totalSamples
        }
    }
}*/

fun fitnessFunctionCV(
    dataset: List<Sample>,
    folds: List<FoldSplit>
): (DoubleArray) -> Double {

    return { position ->
        val selected = decodePosition(position)
        if (selected.isEmpty()) {
            Double.MAX_VALUE
        } else {
            var totalCorrect = 0
            var totalSamples = 0

            for (fold in folds) {
                val trainSamples = fold.trainIndices.map { dataset[it] }
                val testSamples  = fold.testIndices.map  { dataset[it] }

                for (t in testSamples) {
                    if (predictKNNSelected(t, trainSamples, selected) == t.label)
                        totalCorrect++
                    totalSamples++
                }
            }

            val errorRate     = 1.0 - totalCorrect.toDouble() / totalSamples
            val featureRatio  = selected.size.toDouble() / 30.0
            0.99 * errorRate + 0.01 * featureRatio
        }
    }
}

fun evaluateSolutionCV(
    selectedFeatures: List<Int>,
    dataset: List<Sample>,
    folds: List<FoldSplit>
): Metrics {

    var tp = 0; var tn = 0; var fp = 0; var fn = 0

    for (fold in folds) {
        val trainSamples = fold.trainIndices.map { dataset[it] }
        val testSamples  = fold.testIndices.map  { dataset[it] }

        for (sample in testSamples) {
            val prediction = predictKNNSelected(sample, trainSamples, selectedFeatures)
            when {
                prediction == 1 && sample.label == 1 -> tp++
                prediction == 0 && sample.label == 0 -> tn++
                prediction == 1 && sample.label == 0 -> fp++
                prediction == 0 && sample.label == 1 -> fn++
            }
        }
    }

    val accuracy  = (tp + tn).toDouble() / (tp + tn + fp + fn)
    val precision = if (tp + fp == 0) 0.0 else tp.toDouble() / (tp + fp)
    val recall    = if (tp + fn == 0) 0.0 else tp.toDouble() / (tp + fn)

    return Metrics(accuracy, precision, recall, selectedFeatures.size)
}