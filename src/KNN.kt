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

fun evaluateSolution(
    selectedFeatures: List<Int>,
    train: List<Sample>,
    test: List<Sample>
): Metrics {

    val reducedTrain = train.map { sample ->
        Sample(
            features = selectedFeatures.map {
                sample.features[it]
            }.toDoubleArray(),
            label = sample.label
        )
    }

    val reducedTest = test.map { sample ->
        Sample(
            features = selectedFeatures.map {
                sample.features[it]
            }.toDoubleArray(),
            label = sample.label
        )
    }

    var tp = 0
    var tn = 0
    var fp = 0
    var fn = 0

    for (sample in reducedTest) {

        val prediction =
            predictKNN(sample, reducedTrain)

        when {
            prediction == 1 && sample.label == 1 -> tp++
            prediction == 0 && sample.label == 0 -> tn++
            prediction == 1 && sample.label == 0 -> fp++
            prediction == 0 && sample.label == 1 -> fn++
        }
    }

    val accuracy =
        (tp + tn).toDouble() /
                (tp + tn + fp + fn)

    val precision =
        if (tp + fp == 0)
            0.0
        else
            tp.toDouble() / (tp + fp)

    val recall =
        if (tp + fn == 0)
            0.0
        else
            tp.toDouble() / (tp + fn)

    return Metrics(
        accuracy = accuracy,
        precision = precision,
        recall = recall,
        featureCount = selectedFeatures.size
    )
}