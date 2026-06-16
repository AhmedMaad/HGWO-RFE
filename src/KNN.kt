import kotlin.math.sqrt

fun euclidean(a: DoubleArray, b: DoubleArray): Double {
    var sum = 0.0
    for (i in a.indices) {
        sum += (a[i] - b[i]) * (a[i] - b[i])
    }
    return sqrt(sum)
}

fun predictKNN(sample: Sample, train: List<Sample>, k: Int = 3): Int {

    val sorted = train.sortedBy {
        euclidean(it.features, sample.features)
    }

    val neighbors = sorted.take(k)

    val ones = neighbors.count { it.label == 1 }
    val zeros = k - ones

    return if (ones > zeros) 1 else 0
}

fun fitnessFunction(train: List<Sample>, test: List<Sample>): (DoubleArray) -> Double {
    return { position ->
        val selected = decodePosition(position)
        if (selected.isEmpty())
            Double.MAX_VALUE
        else {
            val reducedTrain = train.map { s ->
                Sample(selected.map { i -> s.features[i] }.toDoubleArray(), s.label)
            }
            val reducedTest = test.map { s ->
                Sample(selected.map { i -> s.features[i] }.toDoubleArray(), s.label)
            }
            var correct = 0
            for (t in reducedTest) {
                if (predictKNN(t, reducedTrain) == t.label) correct++
            }
            1.0 - correct.toDouble() / reducedTest.size
        }
    }
}